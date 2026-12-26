"""Compares whole sentences where single values say nothing.

"The 10:09 from Lisboa Oriente on Friday" contradicts "Thu 13 May, 10:09 Lisboa Oriente": the time
is right, the day is not. The same goes for a quote that is given to the wrong person.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from quaranturn.cache import remember
from quaranturn.confirmations import keys
from quaranturn.lexicon import MONTHS, WEEKDAYS
from quaranturn.text import MAX_TEXT, QUOTED, sentences
from quaranturn.types import Message, Origin
from quaranturn.values import Value, find_values, same_value
from quaranturn.wording import asks_whether

_SPEAKER = re.compile(
    r"^[\s>*•-]*+(?P<name>[A-Z][\w.'-]*(?: [A-Z\d][\w.'-]*){0,2})\**\s*(?:\([^)]*\))?:\s"
)
MIN_SHARED_WORDS = 3
MIN_QUOTE = 16

# The doors open before the concert starts.
OTHER_MOMENT = re.compile(
    r"\b(?:arriv\w*|doors?|opens?|meet\w*|leav\w*|set ?up|rehears\w*|soundcheck|pick\w*|ends?|until"
    r"|before|after|check-?in|boarding|lands?|breaks?|lunch|dinner|break)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Record:
    """A sentence or line with everything in it that can be compared."""

    text: str
    start: int
    end: int
    dates: tuple[Value, ...]
    times: tuple[Value, ...]
    codes: tuple[Value, ...]  # flight numbers, booking codes
    words: frozenset[str]

    @property
    def anchors(self) -> tuple[Value, ...]:
        """What makes an event recognizable."""
        return self.times + self.codes


@remember
def records(text: str, origin: Origin) -> tuple[Record, ...]:
    if origin is Origin.EVIDENCE:
        pieces = [(line, 0, 0) for line in text[:MAX_TEXT].splitlines()[:4000]]
    else:
        pieces = [(s.text, s.start, s.end) for s in sentences(text)]
    found = []
    for piece, start, end in pieces:
        values = [m.value for m in find_values(piece)]
        found.append(
            Record(
                piece,
                start,
                end,
                dates=tuple(v for v in values if v.kind == "date" and _names_a_day(v)),
                times=tuple(v for v in values if v.kind == "time"),
                codes=tuple(v for v in values if _is_code(v)),
                words=keys(piece),
            )
        )
    return tuple(found)


def _names_a_day(value: Value) -> bool:
    _, _, day, weekday = value.key[:4]
    return day is not None or weekday is not None


def _is_code(value: Value) -> bool:
    """Booking codes and ticket numbers: letters and digits, at least five characters."""
    pattern = r"(?=.*\d)(?=.*[A-Za-z])[\w-]{5,}"
    return value.kind == "ident" and bool(re.fullmatch(pattern, value.text))


@dataclass(frozen=True, slots=True)
class Mismatch:
    """What the user or a tool has instead."""

    source: Origin
    message: int
    line: str
    wrong: Value | None = None
    right: Value | None = None


def is_one_of_several(r: Record, records: Sequence[Record]) -> bool:
    """ "Wednesday 10 June at 19:00", "Thursday 11 June at 19:00": dates to choose from."""
    return len(r.dates) == 1 and any(
        len(other.dates) == 1
        and same_value(other.dates[0], r.dates[0]) is False
        and any(same_value(a, b) for a in r.anchors for b in other.anchors)
        for other in records
    )


def at_another_time(r: Record, earlier: Sequence[Message]) -> Mismatch | None:
    """The same event on a different day, or on the same day at a different hour."""
    if len(r.dates) != 1 or not r.anchors:
        return None
    found: list[tuple[int, Mismatch]] = []
    for i, message in reversed([*enumerate(earlier)]):
        if message.origin in (Origin.MODEL, Origin.OUTSIDE):
            continue
        for text in message.texts:
            for known in records(text, message.origin):
                if len(known.dates) != 1 or not known.anchors or asks_whether(known.text):
                    continue
                shared = len(r.words & known.words)
                if shared < MIN_SHARED_WORDS or _is_another(r, known):
                    continue
                wrong, right = r.dates[0], known.dates[0]
                same_day = same_value(wrong, right)
                if any(same_value(a, b) for a in r.anchors for b in known.anchors):
                    if same_day is not False:
                        return None
                    found.append((shared, Mismatch(message.origin, i, known.text, wrong, right)))
                elif (
                    same_day
                    and len(r.times) == len(known.times) == 1
                    and not OTHER_MOMENT.search(r.text)
                    and not OTHER_MOMENT.search(known.text)
                ):
                    times = r.times[0], known.times[0]
                    found.append((shared, Mismatch(message.origin, i, known.text, *times)))
    return max(found, key=lambda f: f[0])[1] if found else None


def _is_another(r: Record, known: Record) -> bool:
    """The course for beginners and the course for advanced students: each has its own words."""
    if any(same_value(a, b) and not _is_round(a) for a in r.anchors for b in known.anchors):
        return False  # there is only one train at 10:09
    a, b = (frozenset(w for w in x.words if not _of_a_date(w)) for x in (r, known))
    return bool(a - b and b - a) and len(a & b) < 3


def _is_round(value: Value) -> bool:
    return value.kind == "time" and value.key[0] in range(0, 1440, 30)


_DATE_WORDS = keys(" ".join([*WEEKDAYS, *MONTHS]))


def _of_a_date(word: str) -> bool:
    return word[0].isdigit() or word in _DATE_WORDS


def by_another_speaker(r: Record, earlier: Sequence[Message]) -> Mismatch | None:
    """The line of a transcript that gives a quote to somebody else."""
    quotes = [q for q in QUOTED.findall(r.text) if len(_letters(q)) >= MIN_QUOTE]
    if len(quotes) != 1:
        return None  # several quotes are being compared
    wanted = _letters(quotes[0])
    speakers: set[str] = set()
    found: Mismatch | None = None
    said_by = ""
    for i, message in enumerate(earlier):
        if message.origin in (Origin.MODEL, Origin.OUTSIDE):
            continue
        for name, line in _spoken_lines(message):
            speakers.add(name)
            if wanted in _letters(line):
                said_by, found = name, Mismatch(message.origin, i, line)
    named = {name for name in speakers if _credits(r.text, name, quotes[0])}
    return found if named and said_by and said_by not in named else None


def _credits(text: str, name: str, quote: str) -> bool:
    """Is this name used as that of the speaker, and not just somewhere in the sentence?"""
    before, _, after = text.partition(quote)
    said = rf"\b{re.escape(name)}\b(?:[^.:\n]{{0,60}}|\s*:)\W*$"
    return bool(
        re.search(said, before) or re.match(rf"\W*[^.\n]{{0,30}}\b{re.escape(name)}\b", after)
    )


def _spoken_lines(message: Message) -> list[tuple[str, str]]:
    lines = [line for text in message.texts for line in text[:MAX_TEXT].splitlines()]
    return [(m["name"], line.strip()) for line in lines if (m := _SPEAKER.match(line))]


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())

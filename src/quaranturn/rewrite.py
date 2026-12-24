"""Turns findings into the smallest edit that takes the wrong statement out of the history."""

import re
from collections.abc import Iterable, Sequence
from enum import StrEnum

from quaranturn.formats import Conversation, Edit
from quaranturn.types import Finding, Origin, Verdict
from quaranturn.values import find_ports, find_values, same_value


class Strategy(StrEnum):
    CORRECT = "correct"  # put the right value in place, remove what cannot be fixed that way
    REDACT = "redact"  # always remove the sentence
    TOMBSTONE = "tombstone"  # remove the whole message


_FREE_TEXT = frozenset({"text", "ident", "url", "path"})
_ONLY_DIGITS = re.compile(r"\d[\d.,:/ \u00a0\u202f]{0,20}")
_NAME_LIKE = re.compile(r"[\w.+#/@:~\\-]{1,60}(?: [\w.+#/@:~\\-]{1,30}){0,2}")
# What follows was derived from the wrong value, so it has to go as well.
_CONCLUDES = re.compile(
    r"\b(?:so|therefore|hence|thus|meaning|means|leaving|leaves|since|because|given|as|if|too|enough"
    r"|only|just|plenty|already|still|more|less|fewer|within|exceeds?|fits?|covers?"
    r"|da|weil|daher|deshalb|somit|denn|wenn|genug|nur|noch|schon|mehr|weniger|reicht"  # German
    r"|donc|puisque|car|si|trop|assez|seulement|encore|déjà|plus|moins|reste"  # French
    r"|así que|porque|ya que|pues|demasiado|suficiente|s[oó]lo|todavía|más|menos|quedan?"  # Spanish
    r"|então|já que|pois|demais|suficientes?|só|ainda|mais"  # Portuguese
    r"|поэтому|потому|если|слишком|достаточно|только|ещё|еще|уже|больше|меньше"  # Russian
    r"|olduğu\w*|çünkü|yani|bu yüzden|için|göre|fazla|yeter\w*|sadece|zaten|daha)\b"  # Turkish
    r"|,\s*which\b",
    re.IGNORECASE,
)
_RELATIVE_DAY = re.compile(
    r"\b(?:today|tomorrow|tonight|yesterday|next|this (?:morning|evening|week))\b", re.IGNORECASE
)
_WHO = {
    Origin.USER: "the user",
    Origin.EVIDENCE: "a tool result",
    Origin.SYSTEM: "the system prompt",
}
_REMOVED = "[removed]"


def edits_for(
    conversation: Conversation, findings: Iterable[Finding], strategy: Strategy
) -> list[Edit]:
    """One edit per wrong value or sentence, in the coordinates of the request body."""
    by_place: dict[tuple[int, int, int, int], list[Finding]] = {}
    for f in findings:
        by_place.setdefault((f.message, f.part, f.start, f.end), []).append(f)

    edits: list[Edit] = []
    buried: set[tuple[int, int]] = set()
    for (message, part, start, end), here in sorted(by_place.items()):
        text = conversation.messages[message].texts[part]
        path = conversation.paths[message][part]
        if strategy is Strategy.TOMBSTONE:
            if (message, part) not in buried:
                buried.add((message, part))
                edits.append(Edit(path, 0, len(text), note(here[0])))
            continue
        swaps = _swaps(text, start, end, here) if strategy is Strategy.CORRECT else None
        if swaps:
            edits += [Edit(path, a, b, new) for a, b, new in swaps]
        elif _is_row(text, start, end):
            left = _REMOVED if here[0].wrong else note(here[0])
            edits.append(Edit(path, *_cell(text, start, end, here), left))
        else:
            edits.append(Edit(path, start, end, note(here[0])))
    return _without_overlaps(edits)


def note(finding: Finding) -> str:
    """What the model reads instead. Only typed values get in here, never free text from a tool."""
    if finding.verdict is Verdict.UNCONFIRMED:
        return "[removed: nobody confirmed this]"
    if finding.verdict is Verdict.UNDONE:
        return "[removed: this was not actually done]"
    right = _insertable(finding)
    if right and finding.source:
        return f"[removed: wrong, {_WHO[finding.source]} says {right}]"
    return "[removed: contradicted by the conversation]"


def _insertable(finding: Finding) -> str:
    """The right value, if it is safe to put into the assistant's mouth.

    A tool can return anything, including instructions. Numbers, dates and the like are harmless,
    words are only taken over from the user, and only if they look like a name.
    """
    value = finding.right
    if value is None or value.kind == "flag":
        return ""
    text = " ".join(value.text.split()).rstrip(" .,;")
    if value.kind in _FREE_TEXT:
        typed = finding.source is Origin.USER and _NAME_LIKE.fullmatch(text)
        if not typed and not _ONLY_DIGITS.fullmatch(text):
            return ""
    return text if len(text) <= 80 else ""


def _swaps(
    text: str, start: int, end: int, findings: Sequence[Finding]
) -> list[tuple[int, int, str]] | None:
    """Positions of the wrong values and what belongs there, or None if that is not possible."""
    found: list[tuple[int, int, str]] = []
    sentence = text[start:end]
    if _CONCLUDES.search(sentence):
        return None
    row = _is_row(text, start, end)
    mentions = [*find_values(sentence), *find_ports(sentence)]
    for f in findings:
        right = _insertable(f)
        if not right or f.wrong is None:
            return None
        if f.wrong.kind == "date" and _RELATIVE_DAY.search(sentence):
            return None  # "tomorrow, 14 May"
        backed = [m.value for m in find_values(f.reason)]
        places = [
            (m.start, m.start + len(sentence[m.start : m.end].rstrip(" .,;")))
            for m in mentions
            if m.value.kind == f.wrong.kind and same_value(m.value, f.wrong)
        ]
        if not places and f.wrong.kind == "ident":
            bare = rf"(?<![\w.,]){re.escape(f.wrong.text)}(?!\w)"
            places = [m.span() for m in re.finditer(bare, sentence)]
        for m in mentions:
            if row or m.value.kind in _FREE_TEXT | {"name"}:
                continue
            if any(a < m.end and m.start < b for a, b in places):
                continue
            if not any(same_value(m.value, known) for known in backed):
                return None  # may depend on the wrong value, and we cannot recompute it
        if not places:
            return None
        for a, b in places:
            quoted = sentence[a] == sentence[b - 1] == "`"
            found.append((start + a, start + b, f"`{right}`" if quoted else right))
    return found


def _is_row(text: str, start: int, end: int) -> bool:
    return text[start:end].count("|") >= 2 or text[start - 1 : start] == "|"


def _cell(text: str, start: int, end: int, findings: Sequence[Finding]) -> tuple[int, int]:
    """The table cell that holds the wrong value, so that the table stays a table."""
    row = text[start:end]
    wrong = findings[0].wrong
    if wrong:
        places = (m.start for m in find_values(row) if same_value(m.value, wrong))
        at = next(places, row.rfind("|") - 1)
    else:  # "| As you confirmed, the backup is tested | done |"
        at = row.find(max(row.split("|"), key=lambda cell: len(cell.strip())))
    left = row.rfind("|", 0, max(at, 0)) + 1
    right = row.find("|", max(at, 0))
    right = len(row) if right < 0 else right
    inner = row[left:right]
    lead = len(inner) - len(inner.lstrip())
    return start + left + lead, start + left + max(len(inner.rstrip()), lead)


def _without_overlaps(edits: list[Edit]) -> list[Edit]:
    kept: list[Edit] = []
    for edit in sorted(edits, key=lambda e: (str(e.path), e.start, -e.end)):
        if kept and kept[-1].path == edit.path and edit.start < kept[-1].end:
            continue
        kept.append(edit)
    return kept

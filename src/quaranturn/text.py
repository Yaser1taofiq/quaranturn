"""Splits chat messages into sentences, table rows and code blocks.

Every segment remembers where it came from, so a statement can later be cut out of the original
message without touching the markdown around it.
"""

import hashlib
import re
import unicodedata
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field, replace

MAX_TEXT = 200_000  # characters of one message that are looked at
MAX_DEPTH = 3  # markdown inside of markdown

# Zero-width and bidirectional controls. They are invisible, and they break comparisons.
_INVISIBLE = [0xAD, 0xFEFF, *range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x206A)]
_CONTROL = [c for c in [*range(0x20), *range(0x7F, 0xA0)] if chr(c) not in "\t\n\r"]
_CLEAN: dict[int, str | None] = {
    **dict.fromkeys(_INVISIBLE + _CONTROL),
    **{  # the digits of Arabic, Hindi, Thai and others
        c: str(unicodedata.digit(chr(c)))
        for c in range(0x660, 0x1000)
        if unicodedata.category(chr(c)) == "Nd"
    },
}

_SAME_LETTER = str.maketrans("İıſ\u212a", "iisk")

# What a model thinks to itself, and the calls it writes into its text.
_TAG = re.compile(
    r"<(/?)(think|thinking|reasoning|tool_call|function_calls|function|invoke)\b[^<>\n]*>",
    re.IGNORECASE,
)
_THOUGHTS = ("think", "thinking", "reasoning")
_BLOCK_STARTS = re.compile(r"\s*[<{\[]|[ \t]*\n")

# `++` and `*+` never give back what they matched. Without them, a line of 20,000 dots or blanks
# keeps these patterns busy for seconds.
_FENCE = re.compile(r"^[ \t]{0,12}(`{3,}+|~{3,}+)[ \t]*+([\w+#.-]*+)[^\n`]*+$")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.*)$")
_LIST_ITEM = re.compile(r"^([ \t]*)(?:[-*+•–]|\d{1,3}[.)])[ \t]+(?:\[[ xX]\][ \t]+)?")
_TABLE_RULE = re.compile(
    r"^[ \t]*+(?:\|[ \t]*+)?:?-{2,}+:?[ \t]*+(?:\|[ \t]*+:?-{2,}+:?[ \t]*+)*+(?:\|[ \t]*+)?$"
)
_QUOTE = re.compile(r"^[ \t]*(?:>[ \t]*)+")
_RULE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_WHOLE_BOLD = re.compile(r"^(\*\*|__)(.+?)\1:?$")

QUOTED = re.compile(r"[\"“]([^\"“”]{20,400})[\"”]")

_SENTENCE_END = re.compile(r"(?<![.!?…؟۔।])[.!?…؟۔।]+[\"'”’)\]*_`]*(?=\s|$)")
_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|mr|mrs|ms|dr|prof|vs|etc|inc|ltd|fig|no|approx|dept|est|st|jan|feb|mar|apr"
    r"|jun|jul|aug|sept?|oct|nov|dec|a\.m|p\.m)|\b[A-Za-z])\.$",
    re.IGNORECASE,
)
_GERMAN_DAY = re.compile(r"\b\d{1,2}\.$")
_GERMAN_MONTH = re.compile(
    r"\s(?:Jan|Feb|März|Apr|Mai|Jun|Jul|Aug|Sep|Okt|Nov|Dez)\w*\b"  # "am 14. Juni"
)


Line = tuple[int, int, str]  # start, end and text


@dataclass(frozen=True, slots=True)
class Segment:
    """A piece of a message: one sentence, one table row or one code block."""

    kind: str
    text: str
    start: int
    end: int
    topic: str = ""  # the list item or introduction right above it
    heading: str = ""
    header: tuple[str, ...] = ()
    cells: tuple[str, ...] = ()


@dataclass(slots=True)
class _Topics:
    """The heading and list items the current line sits under."""

    heading: str = ""
    intro: str = ""
    items: list[tuple[int, str]] = field(default_factory=list)

    def current(self) -> str:
        if self.items:
            return self.items[-1][1]
        return self.intro or self.heading


def clean(text: str) -> str:
    """NFKC-normalize `text`, write all digits as 0 to 9 and drop what nobody can see."""
    return unicodedata.normalize("NFKC", text).translate(_CLEAN)


def lower(word: str) -> str:
    """Lower case for looking a word up. "LİRA" is "lira" for a pattern that ignores case, too."""
    return word.translate(_SAME_LETTER).lower()


def _blocks(text: str, *, calls: bool) -> Iterator[tuple[int, int]]:
    """Where `<think>...</think>` and, with `calls`, the like of `<tool_call>` start and end.

    The first tag can be missing, because some servers put it into the prompt, and the last one, if
    the reply was cut off. A tag in the middle of a sentence is only mentioned there.
    """
    opened: re.Match[str] | None = None
    first = True
    for m in _TAG.finditer(text):
        name = m[2].lower()
        if name not in _THOUGHTS and not calls:
            continue
        if not m[1]:
            if opened is None or _is_mention(opened):
                opened = m
        elif opened and name == opened[2].lower():
            yield opened.start(), m.end()
            opened = None
        elif first and name in _THOUGHTS and not text[m.end() :].partition("\n")[0].strip():
            yield 0, m.end()
        first = False
    if opened and not _is_mention(opened):
        yield opened.start(), len(text)


def _is_mention(tag: re.Match[str]) -> bool:
    before = tag.string[max(tag.start() - 20, 0) : tag.start()].rpartition("\n")[2]
    return bool(before.strip()) and not _BLOCK_STARTS.match(tag.string, tag.end())


def without_thinking(text: str) -> str:
    """Remove `<think>` blocks. Clients usually strip them before resending a reply."""
    for start, end in reversed(list(_blocks(text, calls=False))):
        text = text[:start] + text[end:]
    return text


def fingerprint(role: str, text: str) -> str:
    """Hash that survives the edits clients make to history: trimming, reflowing, `<think>`."""
    words = " ".join(clean(without_thinking(text)).split())
    return hashlib.sha256(f"{role}\0{words}".encode("utf-8", "replace")).hexdigest()[:32]


def plain(raw: str) -> str:
    """Strip inline markdown. Backticks stay, they mark identifiers."""
    text = clean(raw)
    text = re.sub(r"~~[^~\n]{1,300}~~", " ", text)
    text = re.sub(r"!\[[^\]\n]{0,300}\]\([^()\s]{0,500}\)", " ", text)
    text = re.sub(r"\[([^\]\n]{1,300})\]\([^()\s]{0,500}\)", r"\1", text)
    text = re.sub(r"\[\^?\d{1,3}\]", "", text)
    text = re.sub(r"</?[a-zA-Z][^<>\n]{0,80}>", " ", text)
    text = re.sub(r"\*{1,3}|(?<!\w)_{1,3}(?=\w)|(?<=[\w.,:;!?)])_{1,3}(?!\w)", "", text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+.!|~-])", r"\1", text)
    return " ".join(text.replace("’", "'").replace("‘", "'").split())


def segments(text: str, *, quotes: bool = False, depth: int = 0) -> Iterator[Segment]:
    """Yield the segments of a markdown message in order. `quotes` includes "> quoted" lines."""
    for start, end in list(_blocks(text, calls=True)):  # offsets must not move
        text = text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]
    lines = _lines(text[:MAX_TEXT])
    topics = _Topics()
    i = 0
    while i < len(lines):
        start, end, line = lines[i]
        fence = _FENCE.match(line)
        if fence:
            i = yield from _code_block(text, lines, i, fence, topics, depth)
            continue
        if not line.strip():
            topics.items.clear()
            i += 1
            continue
        quoted = _QUOTE.match(line)
        if quoted or _RULE.match(line):
            if quoted and quotes:
                for a, b in _sentences(text, start + quoted.end(), end):
                    yield Segment("sentence", plain(text[a:b]), a, b)
            i += 1
            continue
        if "|" in line and i + 1 < len(lines) and _TABLE_RULE.match(lines[i + 1][2]):
            i = yield from _table(lines, i, topics)
            continue
        heading = _HEADING.match(line)
        if heading:
            topics.heading, topics.intro = plain(heading[1].rstrip(" \t#")).rstrip(":"), ""
            topics.items.clear()
            i += 1
            continue
        i = yield from _paragraph(text, lines, i, topics)


def sentences(text: str) -> Iterator[Segment]:
    """Everything in a message that is not code, including what it quotes or drafts."""
    return (s for s in segments(text, quotes=True) if s.kind != "code")


def pieces(text: str) -> Iterator[Segment]:
    """Like `segments`, but with code cut into lines."""
    for s in segments(text, quotes=True):
        if s.kind != "code":
            yield s
            continue
        for start, end, line in _lines(s.text):
            if line.strip():
                yield replace(s, text=line, start=s.start + start, end=s.start + end)


def _lines(text: str) -> list[Line]:
    found, start = [], 0
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        found.append((start, start + len(body), body))
        start += len(raw)
    return found


def _code_block(
    text: str, lines: list[Line], i: int, fence: re.Match[str], topics: _Topics, depth: int
) -> Generator[Segment, None, int]:
    """This and the other block readers return the number of the line to go on with."""
    first = i + 1
    last = first
    while last < len(lines) and not (
        lines[last][2].strip().startswith(fence[1]) and not lines[last][2].strip().strip("`~")
    ):
        last += 1
    if first < last:
        start, end = lines[first][0], lines[last - 1][1]
        body, language = text[start:end], fence[2].lower()
        prose = language in ("", "text", "txt") and _is_prose(body)
        if depth < MAX_DEPTH and (prose or language in ("md", "markdown")):
            for inner in segments(body, quotes=True, depth=depth + 1):  # a drafted README or mail
                yield replace(inner, start=inner.start + start, end=inner.end + start)
        else:
            yield Segment("code", body, start, end, topics.current(), topics.heading)
    return last + 1


def _is_prose(body: str) -> bool:
    lines = [line for line in body.splitlines() if line.strip()]
    wordy = sum(len(line.split()) >= 5 and not re.search(r"[{};=<>$|\\]", line) for line in lines)
    return wordy * 2 > len(lines)


def _cells(line: str) -> tuple[str, ...]:
    row = line.strip().removeprefix("|").removesuffix("|")
    return tuple(plain(cell) for cell in re.split(r"(?<!\\)\|", row))


def _table(lines: list[Line], i: int, topics: _Topics) -> Generator[Segment, None, int]:
    header = _cells(lines[i][2])
    i += 2
    while i < len(lines) and "|" in lines[i][2]:
        start, end, line = lines[i]
        cells = _cells(line)
        yield Segment(
            "row", " | ".join(cells), start, end, topics.current(), topics.heading, header, cells
        )
        i += 1
    return i


def _paragraph(
    text: str, lines: list[Line], i: int, topics: _Topics
) -> Generator[Segment, None, int]:
    start, end, line = lines[i]
    item = _LIST_ITEM.match(line)
    indent = len(item[1].expandtabs(4)) if item else 0
    if item:
        start += item.end()
        while topics.items and topics.items[-1][0] >= indent:
            topics.items.pop()
    i += 1
    # Hard-wrapped text: a long line continued in lower case is one sentence, not two.
    while (
        i < len(lines)
        and len(lines[i - 1][2]) >= 60
        and lines[i][2][:1].islower()
        and not lines[i - 1][2].rstrip().endswith((".", "!", "?", ":"))
    ):
        end = lines[i][1]
        i += 1

    topic = topics.current(), topics.heading
    for s, e in _sentences(text, start, end):
        sentence = plain(text[s:e])
        if sentence:
            yield Segment("sentence", sentence, s, e, *topic)

    body = text[start:end].strip()
    bold = _WHOLE_BOLD.match(body)
    if body.endswith(":") or bold:
        label = plain(bold[2] if bold else body).rstrip(":")
        if item:
            topics.items.append((indent, label))
        else:
            topics.intro = label
    elif not item:
        topics.intro = ""
    return i


def _sentences(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    cursor = start
    for stop in _SENTENCE_END.finditer(text, start, end):
        before = text[max(cursor, stop.start() - 12) : stop.start() + 1]
        if stop[0][0] == "." and _ABBREVIATION.search(before):
            continue
        if _GERMAN_DAY.search(before) and _GERMAN_MONTH.match(text, stop.end()):
            continue
        yield from _trimmed(text, cursor, stop.end())
        cursor = stop.end()
    yield from _trimmed(text, cursor, end)


def _trimmed(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        yield start, end

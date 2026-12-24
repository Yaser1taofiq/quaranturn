"""Finds typed values in a sentence and compares them.

"30 seconds", "30s" and "half a minute" are the same duration, "3.1" and "3.10" are different
versions, and "8080" and "Friday" have nothing to say about each other.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

from quaranturn.lexicon import (
    AMBIGUOUS_NAMES,
    CURRENCIES,
    FAMILIES,
    MONTHS,
    NUMBER_WORDS,
    PREDICATE_ONLY_FAMILIES,
    UNITS,
    WEEKDAYS,
)
from quaranturn.text import lower


@dataclass(frozen=True, slots=True)
class Value:
    kind: str
    text: str
    key: tuple[object, ...]
    approx: bool = False

    @property
    def family(self) -> str:
        return str(self.key[0]) if self.kind == "name" else ""


@dataclass(frozen=True, slots=True)
class Mention:
    start: int
    end: int
    value: Value


def _alternatives(words: object) -> str:
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))  # type: ignore[call-overload]


_NUM = r"\d{1,3}(?:,\d{3}){1,4}(?:\.\d{1,20})?|\d{1,15}(?:\.\d{1,20})?"
_NUM_WORD = "|".join(w for w in NUMBER_WORDS if w not in ("zero", "one"))
_UNIT = _alternatives(
    u for u in UNITS if u not in ("us", "ft", "min", "ki", "mi", "gi", "ti", "cal")
)
_MONTH = _alternatives(MONTHS)
_WEEKDAY = _alternatives(WEEKDAYS)
_CURRENCY_SIGN = "[$€£₺¥₹]"
_CURRENCY_WORD = _alternatives(c for c in CURRENCIES if c.isalpha() and c != "try")
_I = re.IGNORECASE

_URL = re.compile(r"\b[a-z][a-z0-9+.-]{1,20}://[^\s<>\"'`()\[\]{}|]+", _I)
_EMAIL = re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,64}(?:\.[\w-]{2,}){1,4}\b")
_HOST_PORT = re.compile(
    r"(?<![\w.])(?:(?:localhost|\d{1,3}(?:\.\d{1,3}){3}|\*|\[::1?\]|[a-z][\w-]{0,40}(?:\.[\w-]{1,40}){0,4})?)"
    r":(\d{2,5})\b(?![:.\d])",
    _I,
)
_IP = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?(?![\w.]*\d)")
_ISO_DATE = re.compile(
    r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"
    r"(?:[T ](\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?!\d)"
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?(?!:)", _I
)
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b\.?(?:,?\s+(\d{{4}})\b)?", _I
)
_MONTH_ONLY = re.compile(
    rf"\b(?:in|by|until|since|during|early|late|mid|of|for|this|next)\s+({_MONTH})\b(?:\s+(\d{{4}})\b)?",
    _I,
)
_DAY_ONLY = re.compile(r"\bthe\s+(\d{1,2})(?:st|nd|rd|th)\b(?!\s+[a-z]+\s+(?:is|of)\b)", _I)
_WEEKDAY_RE = re.compile(rf"\b({_WEEKDAY})s?\b", _I)
_CLOCK = re.compile(
    r"(?<![\d:.])([01]?\d|2[0-4])[:.]([0-5]\d)(?::[0-5]\d)?\s*([ap])\.?\s?m\b\.?|(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])",
    _I,
)
_HOUR = re.compile(r"(?<![\d:.$])(1[0-2]|[1-9])\s*([ap])\.?\s?m\b\.?", _I)
_NOON = re.compile(r"\b(?:noon|midnight)\b", _I)
_MONEY = re.compile(
    rf"({_CURRENCY_SIGN})\s?({_NUM})\s?(k|m|bn)?\b(?:\s?[-–]\s?{_CURRENCY_SIGN}?({_NUM}))?"
    rf"|\b({_NUM})\s?(k)?\s?(?:({_CURRENCY_WORD})\b|({_CURRENCY_SIGN})(?!\w))",
    _I,
)
_TEMPERATURE = re.compile(
    r"(?<![\w.])(-?\d{1,4}(?:\.\d+)?)\s?(?:°\s?([CF])?\b|°|degrees?\b(?:\s+(celsius|fahrenheit|c|f)\b)?|([CF])\b)",
    re.UNICODE,
)
_PERCENT = re.compile(rf"({_NUM})\s?(?:%|percent\b|pct\b)", _I)
_QUANTITY = re.compile(
    rf"(?<![\w.$€£-])(?!(?:1[5-9]|20)\d0s\b)(?:({_NUM})(?:\s?(?:-|–|to)\s?({_NUM}))?|\b({_NUM_WORD})(?:\s(?:to|or)\s({_NUM_WORD}))?)"
    rf"(?:\s|-)?({_UNIT}|mins?|cal)\b(?![/²³])",
    _I,
)
_SPAN = re.compile(
    r"(?<![\w.])(\d{1,6})\s?h(?:ours?|rs?)?\s?(?:and\s)?(\d{1,6})\s?m(?:in(?:ute)?s?)?\b", _I
)
_ONE_UNIT = re.compile(
    r"\b(half an?|an?|one)\s+(second|minute|hour|day|night|week|month|year|kilo|liter|litre)\b"
    r"(?!\s+(?:old|and a half))",
    _I,
)
_K8S_SIZE = re.compile(r"(?<![\w.])(\d{1,15}(?:\.\d{1,15})?)(Ki|Mi|Gi|Ti)\b")
_VERSION = re.compile(
    r"(?<![\w./-])v?(\d{1,30}(?:\.\d{1,30}){1,3})(?:[-.]?(alpha|beta|rc|dev|lts)[-.]?\d{0,15})?"
    r"(?![\w%]|\.\d)|\bv(\d{1,15})\b",
    _I,
)
_NUMBER = re.compile(
    rf"(?<![\w.$€£#/-])({_NUM})(?:\s?(?:-|–|to)\s?({_NUM}))?\s?(k(?!-)|million|billion|thousand)?\b(?![%°:/]|\.\d|-\d)"
    rf"|\b({_NUM_WORD})(?:\s(?:to|or)\s({_NUM_WORD}))?\b",
    _I,
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
_PATH = re.compile(
    r"(?<![\w/:.])(?:~|\.{1,2})?/(?:[\w.@+-]+/)*[\w.@+-]*[\w@+-]/?"
    r"|(?<!\w)[A-Za-z]:\\(?:[\w.@+ -]{0,60}\\)*[\w.@+-]*[\w@+-]"  # C:\Program Files\x
    r"|(?<![\w/.@+-])(?:[\w.@+-]++/)+[\w@+-]+\.\w{1,8}\b"
)
_FILE = re.compile(
    r"(?<![\w/.])[\w-]{1,60}(?:\.[\w-]{1,30}){0,3}\.(?:py|js|ts|jsx|tsx|json|ya?ml|toml|ini|conf|cfg|env|md|txt|csv"
    r"|tsv|log|sql|sh|ps1|bat|xlsx?|docx?|pptx?|pdf|png|jpe?g|svg|zip|tar|gz|db|sqlite|lock|xml|html|css|go|rs|rb"
    r"|java|kt|c|h|cpp|ipynb|parquet|pem|key|crt|service|dockerfile)\b"
    r"|(?<![\w/])\.(?:env|gitignore|dockerignore|npmrc|bashrc|zshrc)(?:\.\w+)?\b",
    _I,
)
_URL_PORT = re.compile(r"://[^\s/:?#\"'`]{1,253}:(\d{2,5})(?!\d)")
_CODE = re.compile(r"`([^`\n]{1,200})`")
MAX_NAME_WORDS = 7  # what is longer than that was quoted from somebody, not named
_QUOTED = re.compile(r"\"([^\"\n]{1,80})\"|“([^”\n]{1,80})”")

_NAMES: dict[str, tuple[str, str]] = {
    alias: (family, canonical)
    for family, names in FAMILIES.items()
    for alias, canonical in names.items()
}
_NAME = re.compile(rf"(?<![\w.@/-])({_alternatives(_NAMES)})(?![\w@]|\.\w|-\w|/\w)", _I)
_NAME_CONTEXT = re.compile(
    r"\b(?:in|with|using|uses?|on|to|from|is|are|via|runs?|running|chose|prefer|than)\s+$", _I
)

_APPROX_BEFORE = re.compile(
    r"(?:\b(?:about|around|approximately|approx\.?|roughly|circa|almost|nearly|some)|~)\s*$", _I
)


def find_values(text: str) -> list[Mention]:
    """Return the typed values in `text`, left to right, without overlaps."""
    found: list[Mention] = []
    taken = bytearray(len(text))
    for mention in _scan(text):
        start, end = mention.start, mention.end
        if taken.find(1, start, end) < 0:
            taken[start:end] = b"\x01" * (end - start)
            found.append(mention)
    found.sort(key=lambda m: m.start)
    return _join_weekdays(text, found)


def find_ports(text: str) -> list[Mention]:
    """The ports inside of web addresses, which `find_values` returns in one piece."""
    return [
        Mention(m.start(1), m.end(1), Value("number", m[1], (float(m[1]), float(m[1]), "port")))
        for m in _URL_PORT.finditer(text)
    ]


def _join_weekdays(text: str, mentions: list[Mention]) -> list[Mention]:
    """ "Fri 14 May" is one date, not a weekday next to a date."""
    joined: list[Mention] = []
    for m in mentions:
        last = joined[-1] if joined else None
        if (
            last is not None
            and last.value.kind == m.value.kind == "date"
            and last.value.key[:3] == (None, None, None)
            and m.value.key[2] is not None
            and re.fullmatch(r"[\s,]*(?:the\s+)?", text[last.end : m.start])
        ):
            key = (*m.value.key[:3], last.value.key[3])
            joined[-1] = Mention(last.start, m.end, Value("date", text[last.start : m.end], key))
        else:
            joined.append(m)
    return joined


def _scan(text: str) -> Iterator[Mention]:
    # Most specific first. Whatever matches first owns its characters.
    for m in _CODE.finditer(text):
        inner = m[1].strip()
        whole = parse_value(inner)
        if whole is not None:
            yield Mention(m.start(), m.end(), whole)
        elif inner and len(inner) <= 80:
            yield Mention(m.start(), m.end(), Value("ident", inner, (_ident(inner),)))
    for m in _URL.finditer(text):
        url = m[0].rstrip(".,;:!?")
        yield Mention(m.start(), m.start() + len(url), Value("url", url, (_ident(url),)))
    for m in _EMAIL.finditer(text):
        yield Mention(*m.span(), Value("ident", m[0], (_ident(m[0]),)))
    has_digit = any(c.isdigit() for c in text)
    if has_digit:
        yield from _numeric(text)
    else:
        yield from _worded(text)
    for m in _PATH.finditer(text):
        yield Mention(*m.span(), Value("path", m[0], (_ident(m[0]),)))
    for m in _FILE.finditer(text):
        yield Mention(*m.span(), Value("path", m[0], (_ident(m[0]),)))
    for m in _NAME.finditer(text):
        family, canonical = _NAMES[lower(m[1])]
        if family in PREDICATE_ONLY_FAMILIES:
            continue
        if (
            m[1].lower() in AMBIGUOUS_NAMES
            and not (m[1][0].isupper() and m.start() > 0)
            and not _NAME_CONTEXT.search(text, max(0, m.start() - 20), m.start())
        ):
            continue
        yield Mention(*m.span(), Value("name", m[1], (family, canonical)))
    for m in _QUOTED.finditer(text):
        quoted = (m[1] or m[2]).strip().rstrip(".,")
        if quoted and quoted.count(" ") < MAX_NAME_WORDS:
            yield Mention(*m.span(), Value("ident", quoted, (_ident(quoted),)))


def _numeric(text: str) -> Iterator[Mention]:
    for m in _HOST_PORT.finditer(text):
        yield Mention(*m.span(), Value("number", m[1], (float(m[1]), float(m[1]), "port")))
    for m in _IP.finditer(text):
        yield Mention(*m.span(), Value("ident", m[0], (m[0],)))
    yield from _dates(text)
    for m in _CLOCK.finditer(text):
        hour, minute = int(m[1] or m[4]), int(m[2] or m[5])
        yield Mention(*m.span(), _clock(m[0], hour, minute, m[3]))
    for m in _HOUR.finditer(text):
        yield Mention(*m.span(), _clock(m[0], int(m[1]), 0, m[2]))
    for m in _MONEY.finditer(text):
        sign = lower(m[1] or m[7] or m[8])
        low = _number(m[2] or m[5]) * _SCALE.get(lower(m[3] or m[6] or ""), 1)
        high = _number(m[4]) if m[4] else low
        yield Mention(*m.span(), _measure("money", m, text, low, high, CURRENCIES[sign]))
    for m in _TEMPERATURE.finditer(text):
        scale = (m[2] or m[3] or m[4] or "")[:1].upper()
        degrees = float(m[1])
        celsius = (degrees - 32) / 1.8 if scale == "F" else degrees
        yield Mention(*m.span(), _measure("temperature", m, text, celsius, celsius, scale))
    for m in _PERCENT.finditer(text):
        yield Mention(*m.span(), _measure("percent", m, text, _number(m[1]), _number(m[1])))
    for m in _K8S_SIZE.finditer(text):
        amount = float(m[1]) * UNITS[lower(m[2])][1]
        yield Mention(*m.span(), _measure("size", m, text, amount, amount))
    for m in _SPAN.finditer(text):
        seconds = int(m[1]) * 3600.0 + int(m[2]) * 60
        yield Mention(*m.span(), _measure("duration", m, text, seconds, seconds))
    yield from _worded(text)
    for m in _VERSION.finditer(text):
        yield Mention(*m.span(), Value("version", m[0], _version_key(m[1] or m[3])))


def _worded(text: str) -> Iterator[Mention]:
    """Values that may be written without a single digit."""
    for m in _QUANTITY.finditer(text):
        unit = lower(m[5])
        kind, factor = UNITS[unit]
        if m[5] == "M":
            continue
        if unit == "m" and m[0][-2:-1].isdigit():
            kind, factor = "duration", 60  # "5m", as opposed to "5 m"
        low = _number(m[1] or m[3])
        high = _number(m[2] or m[4]) if m[2] or m[4] else low
        yield Mention(*m.span(), _measure(kind, m, text, low * factor, high * factor))
    for m in _ONE_UNIT.finditer(text):
        before = text[max(0, m.start() - 12) : m.start()].split()[-1:]
        if (
            m[1].lower() != "one"
            and before
            and before[0].lower() in ("once", "twice", "times", "such")
        ):
            continue
        kind, factor = UNITS[lower(m[2])]
        amount = factor / 2 if m[1].lower().startswith("half") else factor
        yield Mention(*m.span(), _measure(kind, m, text, amount, amount))
    yield from _calendar_words(text)
    for m in _NUMBER.finditer(text):
        if m[1] and re.fullmatch(r"\d+\.\d+", m[1]) and not m[2] and not m[3]:
            continue  # could be a version, see _VERSION
        low = _number(m[1] or m[4]) * _SCALE.get(lower(m[3] or ""), 1)
        high = _number(m[2] or m[5]) * _SCALE.get(lower(m[3] or ""), 1) if m[2] or m[5] else low
        yield Mention(*m.span(), _measure("number", m, text, low, high))


def _dates(text: str) -> Iterator[Mention]:
    for m in _WEEKDAY_AND_DAY.finditer(text):  # "Thursday the 13th"
        if 1 <= int(m[2]) <= 31:
            yield Mention(
                *m.span(), Value("date", m[0], (None, None, int(m[2]), WEEKDAYS[lower(m[1])]))
            )
    for m in _ISO_DATE.finditer(text):
        yield from _date(m, int(m[1]), int(m[2]), int(m[3]))
    for m in _MONTH_DAY.finditer(text):
        yield from _date(m, int(m[3]) if m[3] else None, MONTHS[lower(m[1])], int(m[2]))
    for m in _DAY_MONTH.finditer(text):
        yield from _date(m, int(m[3]) if m[3] else None, MONTHS[lower(m[2])], int(m[1]))
    for m in _DAY_ONLY.finditer(text):
        yield from _date(m, None, None, int(m[1]))


_WEEKDAY_AND_DAY = re.compile(
    rf"\b({_alternatives(WEEKDAYS)}),?\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)\b", _I
)


def _calendar_words(text: str) -> Iterator[Mention]:
    for m in _NOON.finditer(text):
        yield Mention(*m.span(), Value("time", m[0], (720 if m[0].lower() == "noon" else 0, True)))
    for m in _MONTH_ONLY.finditer(text):
        if m[1].lower() in ("may", "march", "mar", "sun") and not m[1][0].isupper():
            continue
        found = _date(m, int(m[2]) if m[2] else None, MONTHS[lower(m[1])], None)
        for mention in found:
            yield Mention(m.start(1), m.end(), mention.value)
    for m in _WEEKDAY_RE.finditer(text):
        if len(m[1]) <= 4 and not m[1][0].isupper():
            continue
        yield Mention(*m.span(), Value("date", m[0], (None, None, None, WEEKDAYS[lower(m[1])])))


def _date(
    m: re.Match[str], year: int | None, month: int | None, day: int | None
) -> Iterator[Mention]:
    if (month is not None and not 1 <= month <= 12) or (day is not None and not 1 <= day <= 31):
        return
    weekday = None
    if year and month and day:
        try:
            weekday = date(year, month, day).weekday()
        except ValueError:
            return
    yield Mention(*m.span(), Value("date", m[0].strip(), (year, month, day, weekday)))


def _clock(text: str, hour: int, minute: int, half: str | None) -> Value:
    if half and half.lower() == "p" and hour < 12:
        hour += 12
    elif half and half.lower() == "a" and hour == 12:
        hour = 0
    certain = bool(half) or hour > 12 or hour == 0
    return Value("time", text.strip(), (hour * 60 + minute, certain))


def _measure(
    kind: str, m: re.Match[str], text: str, low: float, high: float, scale: str = ""
) -> Value:
    if low > high:
        low, high = high, low
    approx = bool(_APPROX_BEFORE.search(text, max(0, m.start() - 16), m.start()))
    return Value(kind, m[0].strip(), (low, high, scale), approx)


def _number(text: str) -> float:
    word = NUMBER_WORDS.get(lower(text))
    return float(word) if word is not None else float(text.replace(",", ""))


def _version_key(text: str) -> tuple[object, ...]:
    return tuple(int(part) for part in re.findall(r"\d{1,30}", text)[:4])


def _ident(text: str) -> str:
    return text.strip().strip("\"'`").rstrip("/").lower()


def parse_value(text: str) -> Value | None:
    """Parse `text` as a single value, or return None when it is more or something else."""
    text = text.strip().strip("\"'")
    if not text or len(text) > 300:
        return None
    for scanner in (_numeric, _scan_rest):
        for mention in scanner(text):
            if mention.start == 0 and mention.end == len(text):
                return mention.value
    return None


def _scan_rest(text: str) -> Iterator[Mention]:
    for pattern, kind in ((_URL, "url"), (_PATH, "path"), (_FILE, "path"), (_EMAIL, "ident")):
        for m in pattern.finditer(text):
            yield Mention(*m.span(), Value(kind, m[0], (_ident(m[0]),)))
    if _NAME.fullmatch(text):
        yield Mention(0, len(text), Value("name", text, _NAMES[lower(text)]))


def family_member(word: str) -> Value | None:
    """Look up `word` in the name families, including the ones only used after "is"."""
    found = _NAMES.get(lower(word))
    return Value("name", word, found) if found else None


def text_value(text: str) -> Value:
    """A plain word or phrase; only meaningful for nouns that take a name."""
    return Value("text", text, (" ".join(re.findall(r"[\w+#.@/-]+", text.lower())),))


def version_value(text: str) -> Value:
    return Value("version", text, _version_key(text))


def flag(group: str, truth: bool, text: str) -> Value:
    return Value("flag", text, (group, truth))


_MEASURES = frozenset(
    {*(kind for kind, _ in UNITS.values()), "number", "money", "percent", "temperature"}
)
_WORDY = frozenset({"text", "ident", "path", "url", "name"})


def same_value(a: Value, b: Value) -> bool | None:
    """True when equal, False when they exclude each other, None when they cannot be compared."""
    if a.kind in _MEASURES and b.kind in _MEASURES:
        return _same_measure(a, b)
    if "version" in (a.kind, b.kind) and {a.kind, b.kind} <= {"version", "number"}:
        return _same_version(a, b)
    if a.kind in _WORDY and b.kind in _WORDY:
        return _same_words(a, b)
    if a.kind != b.kind:
        return None
    if a.kind == "date":
        return _same_date(a.key, b.key)
    if a.kind == "time":
        return _same_time(a.key, b.key)
    if a.kind == "flag":
        return a.key[1] == b.key[1] if a.key[0] == b.key[0] else None
    return None


# How far two values may be apart and still be the same one, converted or cut off.
_SLACK = {"size": 0.08, "temperature": 0.02, "money": 0.001}
_MOST = 0.2  # for "about 60 km"
_FACTORS = {kind: {f for k, f in UNITS.values() if k == kind} for kind, _ in UNITS.values()}


def _same_measure(a: Value, b: Value) -> bool | None:
    (a_low, a_high, a_scale), (b_low, b_high, b_scale) = a.key, b.key
    assert isinstance(a_low, float) and isinstance(a_high, float)
    assert isinstance(b_low, float) and isinstance(b_high, float)
    if a.kind != b.kind:
        if "number" not in (a.kind, b.kind):
            return None
        bare, measured = (a, b) if a.kind == "number" else (b, a)
        return _same_without_unit(bare, measured)
    if a.kind == "money" and a_scale != b_scale:
        return None
    if a.kind == "temperature" and not (a_scale and b_scale) and a_scale != b_scale:
        # "180 degrees" may be either scale; compare the digits.
        digits = [float(re.findall(r"-?\d+(?:\.\d+)?", v.text)[0]) for v in (a, b)]
        return True if digits[0] == digits[1] else None
    size = max(abs(a_high), abs(b_high))
    if a_low > b_high + _MOST * size or b_low > a_high + _MOST * size:
        return False
    if a.approx or b.approx:
        slack = _MOST
    elif _unit_of(a) != _unit_of(b):  # 10 miles are 16 km, 8 oz are 225 g
        slack = max(_SLACK.get(a.kind, 0), 0.03)
    elif re.search(r"\d\.\d", a.text + " " + b.text):
        slack = _SLACK.get(a.kind, 0.005)
    else:
        slack = 0.0  # 5432 and 5433, 2025 and 2026
    return a_low <= b_high + slack * size and b_low <= a_high + slack * size


def _unit_of(value: Value) -> str:
    return re.sub(r"[\d\s.,-]", "", value.text).lower()


def _same_without_unit(bare: Value, measured: Value) -> bool | None:
    amount = float(str(bare.key[0]))
    written = re.findall(r"\d+(?:\.\d+)?", measured.text.replace(",", ""))
    if any(float(w) == amount for w in written):
        return True
    low = float(str(measured.key[0]))
    if any(abs(amount * f - low) <= 0.01 * abs(low) for f in _FACTORS.get(measured.kind, ())):
        return True
    return False if written and measured.kind != "money" else None


def _same_version(a: Value, b: Value) -> bool | None:
    keys = [v.key if v.kind == "version" else _version_key(v.text) for v in (a, b)]
    if not all(keys):
        return None
    return _rounds_to(a.text, b.text) or all(x == y for x, y in zip(*keys, strict=False))


def _rounds_to(a: str, b: str) -> bool:
    """0.95 for 0.9476: then these are no versions after all."""
    short, long = sorted((a, b), key=len)
    if not all(re.fullmatch(r"\d+\.\d+", t) for t in (short, long)):
        return False
    decimals = len(short.partition(".")[2])
    if not long.startswith("0.") and len(long.partition(".")[2]) < 3:
        return False
    return abs(float(short) - float(long)) <= 0.5001 / 10.0**decimals


def _same_date(a: tuple[object, ...], b: tuple[object, ...]) -> bool | None:
    compared = [
        x == y for x, y in zip(a[:3], b[:3], strict=True) if x is not None and y is not None
    ]
    if compared:
        return all(compared)
    if a[3] is not None and b[3] is not None:
        return a[3] == b[3]
    return None


def _same_time(a: tuple[object, ...], b: tuple[object, ...]) -> bool:
    if a[0] == b[0]:
        return True
    both_certain = a[1] and b[1]
    return not both_certain and int(str(a[0])) % 720 == int(str(b[0])) % 720


def _same_words(a: Value, b: Value) -> bool | None:
    if a.kind == b.kind == "name":
        return a.key[1] == b.key[1] if a.key[0] == b.key[0] else None
    x, y = (str(v.key[-1]).lower().strip("./~") for v in (a, b))
    if a.kind == "name" or b.kind == "name":
        name, other = (a, b) if a.kind == "name" else (b, a)
        known = {alias for alias, target in _NAMES.items() if target == name.key}
        return True if known & set(str(other.key[-1]).split()) else None
    if not x or not y:
        return None
    if x == y or x.endswith(("/" + y, " " + y)) or y.endswith(("/" + x, " " + x)):
        return True
    if set(x.split()) & set(y.split()):
        return (
            True if set(x.split()) <= set(y.split()) or set(y.split()) <= set(x.split()) else None
        )
    return False

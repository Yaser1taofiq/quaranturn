"""Reads claims out of data: JSON, YAML, .env and INI files, command flags and CLI tables."""

import json
import re
from collections.abc import Iterator
from itertools import islice

from quaranturn.claims import Claim, make_about, split_identifier
from quaranturn.lexicon import STATES
from quaranturn.values import (
    Value,
    family_member,
    find_values,
    flag,
    parse_value,
    text_value,
    version_value,
)

MAX_CLAIMS = 400

_PAIR = re.compile(
    r"^(?P<indent>[ \t]*)(?:-[ \t]+)?(?:export[ \t]+|set[ \t]+|\$env:)?"
    r"(?P<quote>[\"']?)(?P<key>[A-Za-z_][\w.\-/]{0,58}(?:[ ][\w.\-/]{1,30}){0,5})(?P=quote)"
    r"(?:[ \t]+\([^)\n]{1,80}\))?[ \t]*(?:=>?|:(?=[ \t]|$)|(?<=[\"']):|(?<=[a-z]):(?=[\"'\[{\d]))"
    r"[ \t]*(?P<value>.*)$"
)
_SECTION = re.compile(r"^[ \t]*\[{1,2}([\w.\-/: \"]{1,60})\]{1,2}[ \t]*$")
_FLAG = re.compile(
    r"(?<![\w-])--(?P<key>[a-z][\w-]{1,40})(?:=|[ \t]+)"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s\"'-][^\s\"']*)"
)
_MOMENT = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_SOCKET = re.compile(r":(?P<port>\d{1,5})\s.*users:\(\(\"(?P<name>[^\"]{1,40})\"")  # ss -tlnp
_COMMENT = re.compile(r"(?<![ \t])[ \t]++(?:#|//)[ \t].*$")
_COLUMN_GAP = re.compile(r"[ \t]*\|[ \t]*|\t+|[ ]{2,}")
_LOG_PREFIX = re.compile(
    r"^[\[(]?(?:\d{4}-\d{2}-\d{2}[T ])?\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?[\])]?[ \t]*"
    r"|^[\[(]?(?:TRACE|DEBUG|INFO|NOTICE|WARN(?:ING)?|ERROR|FATAL)[\])]?[ \t:]+",
    re.IGNORECASE,
)
# "timeout_ms": 30000
_UNIT_SUFFIX = {
    "ns": "ns", "us": "µs", "ms": "ms", "millis": "ms",
    "s": "s", "sec": "s", "secs": "s", "seconds": "s",
    "min": "minutes", "mins": "minutes", "minutes": "minutes",
    "hours": "h", "hrs": "h", "h": "h",
    "days": "days", "bytes": "bytes", "kb": "kb", "mb": "mb", "gb": "gb", "tb": "tb",
    "pct": "%", "percent": "%", "celsius": "°C", "c": "°C", "kg": "kg", "km": "km",
    "usd": "usd", "eur": "eur",
}  # fmt: skip
_NAMING_KEYS = frozenset(
    "name service id host hostname container component app application module package title pod "
    "instance server resource device user username product item city key number client customer "
    "invoice order sku label email account ticket".split()
)
_BOOKKEEPING = frozenset("pid ppid fd uid gid tty ttl etag checksum hash digest uuid guid".split())
_ADDRESS_WORDS = frozenset("bind listen address addr host url uri endpoint port ports".split())
_WRAPPERS = frozenset(
    "data result results items response payload body metadata meta attributes attrs properties "
    "props spec status_detail output value values list records rows entries content".split()
)


# What common commands print.
_ASKS_VERSION = re.compile(r"(?P<name>[A-Za-z][\w.+-]*) (?:--version|-version|version|-[vV])\b")
_VERSION_LINE = re.compile(
    r"[\s│├└─]*(?P<name>[A-Za-z][\w.+-]*)(?: \([^)]*\))?(?: version:?)?(?:\s+|==)(?:[a-z]+/?)?"
    r"v?(?P<version>\d+(?:\.\d+)+)(?:[ ,-].{0,60})?"
)
_NOT_SOFTWARE = frozenset("section chapter figure table step part page appendix about".split())
_SIZE_LINE = re.compile(r"(?P<size>\d[\d.,]*[KMGT](?:i?B)?)\s+(?P<path>\S*[/.]\S+)")  # du -h
_COUNT_LINE = re.compile(r"\s*(?P<count>\d+)\s+(?P<path>\S*\w\.\w+)")  # wc -l
_FILE_LINE = re.compile(  # ls -l
    r"-[rwxsStT-]{9}\S?\s+\d+\s+\S+\s+\S+\s+(?P<size>[\d.]+[KMGT]?)\s.*?[\d:]{4,5}\s+(?P<path>\S+)"
)
_BRANCH_LINE = re.compile(r"(?:On branch|\* )\s*(?P<branch>[\w./-]+)")  # git status, git branch
_STARTED = re.compile(
    r"\b(?:listening|running|started|serving|available|ready)\b[^\n]{0,40}?"
    r"(?:\bport |://[\w.\[\]-]+:|\*:|0:)(?P<port>\d{2,5})\b",
    re.IGNORECASE,
)


def _command_output(line: str) -> list[tuple[str, Claim]] | None:
    """Claims from one line that has a well known form. None if it has not."""
    m = _VERSION_LINE.fullmatch(line)
    if m and m["name"].lower() not in _NOT_SOFTWARE:
        value = version_value(m["version"])
        about, scope = make_about([m["name"]], value)
        return [(line.strip(), Claim(about, value, scope=scope))] if about else []
    m = _SIZE_LINE.fullmatch(line) or _FILE_LINE.fullmatch(line)
    if m:
        amount = m["size"].rstrip("KMGTiB")
        unit = m["size"][len(amount) :].removesuffix("B")
        size = f"{amount} {unit + 'B' if unit else 'bytes'}"  # du writes 96G
        return list(pair("size", size, [_file_name(m["path"])]))
    m = _COUNT_LINE.fullmatch(line)
    if m:
        return list(pair("lines", m["count"], [_file_name(m["path"])]))
    m = _BRANCH_LINE.fullmatch(line)
    if m:
        return list(pair("branch", m["branch"], []))
    m = _STARTED.search(line)
    return list(pair("port", m["port"], [])) if m else None


def _file_name(path: str) -> str:
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def read_data(text: str, source: str = "") -> tuple[list[tuple[str, Claim]], str]:
    """Return (rendered fact, claim) pairs, and the lines that did not look like data.

    `source` is the tool call that printed the text, if there is one.
    """
    stripped = text.strip()
    if stripped[:1] in ("{", "["):
        try:
            document = json.loads(stripped)
        except (ValueError, RecursionError):
            pass
        else:
            return list(islice(_json(document, [], 0), MAX_CLAIMS)), ""
    asked = _ASKS_VERSION.search(source)
    if asked and re.fullmatch(r"v?\d+(?:\.\d+)+", stripped):  # node --version
        stripped = text = f"{asked['name']} {stripped}"
    prose: list[str] = []
    return list(islice(_lines(text, prose), MAX_CLAIMS)), "\n".join(prose)


def _json(node: object, path: list[str], depth: int) -> Iterator[tuple[str, Claim]]:
    if depth > 12:
        return
    if isinstance(node, list):
        for item in node[:200]:
            yield from _json(item, path, depth + 1)
        return
    if not isinstance(node, dict):
        return
    named = [
        str(value)
        for key, value in node.items()
        if str(key).lower() in _NAMING_KEYS and isinstance(value, str) and 0 < len(value) <= 60
    ][:1]
    for raw_key, value in node.items():
        key = str(raw_key)
        if isinstance(value, dict | list):
            deeper = path if key.lower() in _WRAPPERS else [*path, key]
            yield from _json(value, [*deeper, *named], depth + 1)
        elif value is not None:
            owner = [n for n in named if str(value) != n]
            yield from pair(key, value, [*path, *owner])


def pair(key: str, raw: object, path: list[str]) -> Iterator[tuple[str, Claim]]:
    """Claim for one `key: value`, with `path` naming what the key belongs to."""
    words = split_identifier(key)
    if not words or len(words) > 8 or key.lower() in _BOOKKEEPING:
        return
    value: Value | None
    if isinstance(raw, bool):
        value = flag("enabled", raw, str(raw).lower())
    else:
        text = str(raw).strip().strip("\"'").strip()
        if not text or len(text) > 200:
            return
        unit = _UNIT_SUFFIX.get(words[-1].lower()) if len(words) > 1 else None
        value = parse_value(f"{text} {unit}") if unit and re.fullmatch(r"[\d.,]+", text) else None
        if value is not None:
            words = words[:-1]
        else:
            value = _scalar(text)
    if value is None:
        return
    moment = _MOMENT.fullmatch(str(raw).strip())
    if moment:  # one timestamp, two facts
        for half in moment.groups():
            part = parse_value(half)
            if part is not None:
                about, scope = make_about(
                    [w for p in [*path, key] for w in split_identifier(p)], part
                )
                yield (
                    f"{' '.join([*path, key])}: {half}",
                    Claim(about, part, scope=scope, label=key),
                )
        return
    if value.kind == "flag":
        words = [
            w
            for w in words
            if w.lower() not in ("is", "enabled", "enable", "active", "disabled", "use")
        ]
        if key.lower().startswith(("disable", "no_", "no-")) or "disabled" in key.lower():
            value = flag(str(value.key[0]), not value.key[1], value.text)
            words = [w for w in words if w.lower() not in ("disable", "no")]
    if "port" in value.key:  # "bind: 127.0.0.1:8080"
        words = [w for w in words if w.lower() not in _ADDRESS_WORDS] + ["port"]
    owners = [w for part in path for w in split_identifier(part)]
    about, scope = make_about([*owners, *words], value)
    if not about and value.kind != "name":
        return
    label = " ".join([*path, key])
    yield f"{label}: {value.text}", Claim(about, value, scope=scope, label=label)


def _scalar(text: str) -> Value | None:
    state = STATES.get(text.lower())
    if text.lower() in ("true", "yes", "false", "no", "on", "off"):
        return flag("enabled", text.lower() in ("true", "yes", "on"), text)
    if state:
        return flag(state[0], state[1], text)
    value = parse_value(text) or family_member(text)
    if value is None:
        found = find_values(text)
        # "0.0.0.0:8080->80/tcp", "8080/tcp": one number that matters
        if len(found) == 1 and len(text) <= 40 and found[0].value.kind != "number":
            return found[0].value
        if len(text.split()) <= 5 and not re.search(r"[{}<>;$]", text):
            return text_value(text)
    return value


def _lines(text: str, prose: list[str]) -> Iterator[tuple[str, Claim]]:
    """Read line-based data. Lines without any end up in `prose`."""
    lines = text.splitlines()
    parents: list[tuple[int, str]] = []
    section: list[str] = []
    skip_until = 0
    for i, raw in enumerate(lines[:4000]):
        if i < skip_until or not raw.strip() or len(raw) > 1000:
            continue
        line = _COMMENT.sub("", raw)
        if line.lstrip().startswith(("#", "//", ";", "<!--")):
            continue
        rows = _cli_table(lines, i)
        if rows:
            skip_until, claims = rows
            yield from claims
            continue
        head = _SECTION.match(line)
        if head:
            section, parents = [head[1].strip('"')], []
            continue
        socket = _SOCKET.search(line)
        if socket:
            yield from pair("port", socket["port"], [socket["name"]])
            continue
        known = _command_output(line)
        if known is not None:
            yield from known
            continue
        flags = list(_FLAG.finditer(line))
        if flags:
            program = re.split(r"[\s=]+", line[: flags[0].start()].strip())
            owner = next(
                (w for w in reversed(program) if re.fullmatch(r"[\w./~-]*[A-Za-z]{2}[\w.-]*", w)),
                "",
            )
            for f in flags:
                yield from pair(f["key"], f["value"], [owner.rsplit("/", 1)[-1]] if owner else [])
            continue
        m = _PAIR.match(line)
        if m is None:
            prose.append(line)
        else:
            indent = len(m["indent"].expandtabs(4)) + (2 if line.lstrip().startswith("- ") else 0)
            while parents and parents[-1][0] >= indent:
                parents.pop()
            value = m["value"].strip().rstrip(",;")
            if value in ("", "{", "[", "|", ">"):
                parents.append((indent, m["key"]))
            else:
                yield from pair(m["key"], value, [*section, *(p for _, p in parents)])


def strip_log_prefix(line: str) -> str:
    for _ in range(3):
        shorter = _LOG_PREFIX.sub("", line)
        if shorter == line:
            break
        line = shorter
    return line


def _cli_table(lines: list[str], i: int) -> tuple[int, list[tuple[str, Claim]]] | None:
    """A header and at least one row with the same number of columns, as `kubectl get` prints."""
    header = [c for c in _columns(lines[i]) if c]
    if len(header) < 3 or not all(re.fullmatch(r"[A-Za-z][\w%#./() -]{0,30}", c) for c in header):
        return None
    j = i + 1
    if j < len(lines) and re.fullmatch(r"[\s|+=:-]{4,}", lines[j]):
        j += 1
    claims: list[tuple[str, Claim]] = []
    start = j
    while j < len(lines) and lines[j].strip():
        cells = _columns(lines[j])
        if len(cells) != len(header):
            break
        claims.extend(table_row(header, cells))
        j += 1
    return (j, claims) if j > start else None


def _columns(line: str) -> list[str]:
    line = line.strip()
    if len(line) > 1000:
        return []
    if len(line) > 1 and line[0] == line[-1] == "|":  # Markdown, or the output of mysql
        return [c.strip() for c in line[1:-1].split("|")]
    return [c.strip() for c in _COLUMN_GAP.split(line)]


def table_row(header: list[str], cells: list[str]) -> Iterator[tuple[str, Claim]]:
    """Claims of one table row: the first cell names the thing, the headers name the properties."""
    if len(cells) < 2 or len(cells) != len(header) or not cells[0]:
        return
    settings = len(cells) == 2 or header[1].lower() in ("value", "current", "setting", "default")
    if settings and not find_values(cells[0]):
        yield from pair(
            cells[0], cells[1], [] if len(cells) == 2 and _plain_header(header) else [header[1]]
        )
        return
    for name, cell in zip(header[1:], cells[1:], strict=True):
        if cell and cell not in ("-", "–", "—"):
            yield from pair(name, cell, [cells[0]])


def _plain_header(header: list[str]) -> bool:
    return header[1].lower() in (
        "", "value", "setting", "current", "amount", "detail", "details", "description", "info",
        "answer", "current value", "your value", "quantity", "time", "date", "price", "cost",
        "when", "what",
    )  # fmt: skip

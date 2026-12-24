"""Reads the message lists of the chat APIs, and writes corrections back into them.

OpenAI's `/v1/chat/completions` and `/v1/responses`, Ollama's `/api/chat` and Anthropic's
`/v1/messages` differ in where they put tool calls and results. Everything else in this package
only sees `Conversation`.
"""

import copy
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeGuard

from quaranturn.types import Message, Origin

_ROLES = {
    "user": Origin.USER,
    "assistant": Origin.MODEL,
    "model": Origin.MODEL,
    "tool": Origin.EVIDENCE,
    "function": Origin.EVIDENCE,
    "ipython": Origin.EVIDENCE,
    "system": Origin.SYSTEM,
    "developer": Origin.SYSTEM,
}
_TEXT_PARTS = ("text", "input_text", "output_text")
_HALF_A_CHARACTER = re.compile("[\ud800-\udfff]")  # half of a surrogate pair cannot be encoded

Path = tuple[str | int, ...]


@dataclass(slots=True)
class Conversation:
    """A request as the analysis sees it, and where each of its texts came from."""

    messages: list[Message] = field(default_factory=list)
    paths: list[tuple[Path, ...]] = field(default_factory=list)

    def add(self, message: Message, paths: Sequence[Path]) -> None:
        if message.texts or message.calls:
            self.messages.append(message)
            self.paths.append(tuple(paths))

    def index(self, message: int, part: int) -> int:
        """Where a message with text is in the request's own list."""
        return int(self.paths[message][part][1])


@dataclass(frozen=True, slots=True)
class Edit:
    """Replace `[start, end)` of one text in the request body."""

    path: Path
    start: int
    end: int
    new: str


def is_conversation(body: object) -> TypeGuard[dict[str, Any]]:
    if not isinstance(body, dict):
        return False
    return isinstance(body.get("messages"), list) or isinstance(body.get("input"), list)


def read(body: dict[str, Any]) -> Conversation:
    """Read a request body in any of the formats."""
    conversation = _read_fields(body)
    made: tuple[str, ...] = ()
    for i, message in enumerate(conversation.messages):
        if message.origin is Origin.MODEL:
            made = message.calls
            if not made:
                made = tuple(call for text in message.texts for call in _written_calls(text))
                conversation.messages[i] = replace(message, calls=made)
        elif i and message.origin is Origin.USER:
            result = _RESULT.match("".join(message.texts[:1]))
            if result is None:
                made = ()
                continue
            tool = result["tool"] or result["by"]
            named = [call for call in made if call.split(" ", 1)[0] == tool] or [tool]
            conversation.messages[i] = Message(
                Origin.EVIDENCE,
                tuple(_RESULT.sub("", text, count=1) for text in message.texts),
                source=_one_per_line(named if tool else made),
            )
        elif message.source:
            conversation.messages[i] = replace(message, source=_one_per_line([message.source]))
    return conversation


def _one_per_line(calls: Iterable[str]) -> str:
    """The calls a result can belong to: some agents make several and return one text for all."""
    return "\n".join(" ".join(call.split()) for call in calls)


# Many agents get by without a tool interface: the model writes its calls into the text, and the
# results come back as messages of the user.
_CALL = re.compile(
    r"<function=(?P<function>[\w.-]+)>|<invoke name=\"(?P<invoke>[\w.-]+)\">|<(?P<json>tool_call)>"
    r"|^Action:[ \t]*(?P<action>[\w.-]+)(?=[ \t]*(?:[\[({]|\r?\n\s*Action Input:))",
    re.MULTILINE,
)
_CALL_END = {
    "function": "</function>",
    "invoke": "</invoke>",
    "json": "</tool_call>",
    "action": "\n",
}
_RESULT = re.compile(
    r"\A\s*+(?:observation:|<(?:function_results?|tool_(?:response|results?|output)|observation)\b"
    r"|\[(?P<by>[\w-]+)(?: for '[^'\n]*')?\] result:|(?:tool|command|code) (?:output|result)s?:"
    r"|execution result of \[(?P<tool>[\w.-]+)\]:"
    r"|your command ran successfully)",
    re.IGNORECASE,
)


def _written_calls(text: str) -> Iterator[str]:
    start = 0
    while m := _CALL.search(text, start):
        kind = str(m.lastgroup)
        end = text.find(_CALL_END[kind], m.end())
        start = end if end >= 0 else len(text)  # servers often cut off the end tag
        inside = text[m.end() : start].strip()
        if kind != "json":
            yield f"{m[kind]} {inside}"
            continue
        try:
            call = json.loads(inside)
        except (ValueError, RecursionError):
            start = m.end()  # there can be a <function=...> inside
            continue
        if isinstance(call, dict):
            yield _call(call.get("name"), call.get("arguments"))


def _read_fields(body: dict[str, Any]) -> Conversation:
    if not isinstance(body.get("messages"), list):
        return _read_responses(body)
    messages = body["messages"]
    blocks = (
        part.get("type")
        for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list)
        for part in m["content"] if isinstance(part, dict)
    )  # fmt: skip
    if "system" in body or any(kind in ("tool_use", "tool_result") for kind in blocks):
        return _read_anthropic(body)
    return _read_chat(messages)


def _read_chat(messages: Sequence[object]) -> Conversation:
    conversation = Conversation()
    made: dict[str, str] = {}  # tool call id -> what was called
    waiting: list[str] = []  # Ollama has no ids, results come in the order of the calls
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        origin = _ROLES.get(str(m.get("role")))
        if origin is None:
            continue
        texts = list(_texts(m.get("content"), ("messages", i, "content")))
        calls = []
        for call in _dicts(m.get("tool_calls")):
            function = call.get("function")
            if isinstance(function, dict):
                calls.append(_call(function.get("name"), function.get("arguments")))
                if call.get("id"):
                    made[str(call["id"])] = calls[-1]
        if isinstance(m.get("function_call"), dict):
            calls.append(_call(m["function_call"].get("name"), m["function_call"].get("arguments")))
        if calls:
            waiting = list(calls)
        source = ""
        if origin is Origin.EVIDENCE:
            in_order = waiting.pop(0) if waiting else str(m.get("name") or "")
            source = made.get(str(m.get("tool_call_id"))) or in_order
            if m.get("tool_call_id") and not source:
                origin = Origin.OUTSIDE  # the call has left the window, so it can be a web page
        conversation.add(
            Message(origin, tuple(t for _, t in texts), tuple(calls), source), [p for p, _ in texts]
        )
    return conversation


def _read_anthropic(body: dict[str, Any]) -> Conversation:
    conversation = Conversation()
    system = list(_texts(body.get("system"), ("system",)))
    if system:
        conversation.add(
            Message(Origin.SYSTEM, tuple(t for _, t in system)), [p for p, _ in system]
        )
    made: dict[str, str] = {}
    for i, m in enumerate(body["messages"]):
        if not isinstance(m, dict):
            continue
        origin = _ROLES.get(str(m.get("role")))
        if origin is None:
            continue
        content, where = m.get("content"), ("messages", i, "content")
        calls = []
        for k, block in enumerate(content if isinstance(content, list) else ()):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                calls.append(_call(block.get("name"), block.get("input")))
                made[str(block.get("id"))] = calls[-1]
            elif block.get("type") == "tool_result":
                results = list(_texts(block.get("content"), (*where, k, "content")))
                source = made.get(str(block.get("tool_use_id")), "")
                result = Origin.EVIDENCE if source else Origin.OUTSIDE
                message = Message(result, tuple(t for _, t in results), (), source)
                conversation.add(message, [p for p, _ in results])
        texts = list(_texts(content, where))
        message = Message(origin, tuple(t for _, t in texts), tuple(calls))
        conversation.add(message, [p for p, _ in texts])
    return conversation


def _read_responses(body: dict[str, Any]) -> Conversation:
    conversation = Conversation()
    instructions = list(_texts(body.get("instructions"), ("instructions",)))
    if instructions:
        message = Message(Origin.SYSTEM, tuple(t for _, t in instructions))
        conversation.add(message, [p for p, _ in instructions])
    made: dict[str, str] = {}
    for i, item in enumerate(body["input"]):
        if not isinstance(item, dict):
            continue
        kind = item.get("type", "message")
        if kind == "function_call":
            call = _call(item.get("name"), item.get("arguments"))
            made[str(item.get("call_id"))] = call
            conversation.add(Message(Origin.MODEL, (), (call,)), [])
        elif kind == "function_call_output":
            texts = list(_texts(item.get("output"), ("input", i, "output")))
            source = made.get(str(item.get("call_id")), "")
            result = Origin.EVIDENCE if source else Origin.OUTSIDE
            message = Message(result, tuple(t for _, t in texts), (), source)
            conversation.add(message, [p for p, _ in texts])
        elif kind == "message" and (origin := _ROLES.get(str(item.get("role")))):
            texts = list(_texts(item.get("content"), ("input", i, "content")))
            conversation.add(Message(origin, tuple(t for _, t in texts)), [p for p, _ in texts])
    return conversation


def _texts(content: object, where: Path) -> Iterator[tuple[Path, str]]:
    for path, text in _raw_texts(content, where):
        yield path, text if text.isascii() else _HALF_A_CHARACTER.sub("\ufffd", text)


def _raw_texts(content: object, where: Path) -> Iterator[tuple[Path, str]]:
    if isinstance(content, str):
        if content.strip():
            yield where, content
        return
    for k, part in enumerate(content if isinstance(content, list) else ()):
        if isinstance(part, str):
            yield (*where, k), part
        elif isinstance(part, dict) and part.get("type") in _TEXT_PARTS:
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                yield (*where, k, "text"), text


def _dicts(value: object) -> Iterator[dict[str, Any]]:
    yield from (v for v in (value if isinstance(value, list) else ()) if isinstance(v, dict))


def _call(name: object, arguments: object) -> str:
    text = arguments
    if not isinstance(text, str):
        text = json.dumps(arguments, ensure_ascii=False, default=str)
    return _HALF_A_CHARACTER.sub("\ufffd", f"{name} {text}")


def apply(body: dict[str, Any], edits: Sequence[Edit]) -> dict[str, Any]:
    """Return the body with all edits made. The original is left alone."""
    changed = copy.deepcopy(body)
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):  # back to front
        holder: Any = changed
        for key in edit.path[:-1]:
            holder = holder[key]
        text = holder[edit.path[-1]]
        holder[edit.path[-1]] = text[: edit.start] + edit.new + text[edit.end :]
    return changed


def add_to_system(path: str, body: dict[str, Any], text: str) -> dict[str, Any]:
    """Append text to the system prompt. Many chat templates allow only one, at the start."""
    changed = {**body}
    if path.endswith("/messages") or "messages" not in body:
        key = "system" if "messages" in body else "instructions"
        system = body.get(key) or ""
        if isinstance(system, list):
            changed[key] = [*system, {"type": "text", "text": text}]
        else:
            changed[key] = f"{system}\n\n{text}".strip()
        return changed
    messages = list(body["messages"])
    first = messages[0] if messages and isinstance(messages[0], dict) else {}
    if first.get("role") in ("system", "developer"):
        content = first.get("content") or ""
        if isinstance(content, list):
            content = [*content, {"type": "text", "text": text}]
        else:
            content = f"{content}\n\n{text}".strip()
        messages[0] = {**first, "content": content}
    else:
        messages.insert(0, {"role": "system", "content": text})
    changed["messages"] = messages
    return changed


def read_reply(data: bytes) -> str | None:
    """The text of a response, streamed or not. None if it broke off before the end."""
    try:
        events = [json.loads(data)]
    except (ValueError, RecursionError):
        events = list(_events(data))
    text, complete = "", data.rstrip().endswith(b"[DONE]")
    for event in _dicts(events):
        piece, last = _read_event(event)
        text += piece
        complete = complete or last
    return text if complete else None


def _events(data: bytes) -> Iterator[object]:
    """Server-sent events, or Ollama's one object per line."""
    for line in data.split(b"\n"):
        line = line.strip().removeprefix(b"data:").strip()
        if line.startswith(b"{"):
            try:
                yield json.loads(line)
            except (ValueError, RecursionError):
                continue


def _read_event(event: dict[str, Any]) -> tuple[str, bool]:
    """The text in one event, and whether it is the last one with text."""
    kind, delta = event.get("type"), event.get("delta")
    if event.get("object") == "response":  # Responses API, all at once
        return "".join(_said(item) for item in _dicts(event.get("output"))), True
    if kind == "response.output_text.delta":
        return (delta if isinstance(delta, str) else ""), False
    if kind == "content_block_delta":  # Anthropic
        text = delta.get("text") if isinstance(delta, dict) else None
        return (text if isinstance(text, str) else ""), False
    if kind == "message":
        return _said(event), True
    if kind in ("response.completed", "message_stop"):
        return "", True
    for choice in _dicts(event.get("choices")):  # OpenAI. Only the first of several answers
        if not choice.get("index"):
            text = _said(choice.get("delta")) or _said(choice.get("message"))
            return text, bool(choice.get("finish_reason"))
    return _said(event.get("message")), event.get("done") is True  # Ollama


def _said(message: object) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    parts = (part.get("text") for part in _dicts(content))
    return "".join(text for text in parts if isinstance(text, str))

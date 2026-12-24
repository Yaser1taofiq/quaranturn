"""Checks and cleans conversations. This is the library interface; the proxy sits on top of it."""

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from quaranturn import formats
from quaranturn.analysis import review
from quaranturn.rewrite import Strategy, edits_for
from quaranturn.store import Pin, Session, Store, Turn
from quaranturn.text import fingerprint
from quaranturn.types import Finding, Gone, Message, Origin, Review, Statement

CHAT = "/v1/chat/completions"
MAX_KNOWN = 2000  # statements from the output of tools that has left the window

# Tools that return whatever some website says. Nothing gets corrected because of their output.
UNTRUSTED_TOOLS = (
    "*web*", "*brows*", "*crawl*", "*scrap*", "*url*", "fetch", "*_fetch", "fetch_page",
    "fetch_html", "open_page", "read_page", "visit_page", "http_get", "http_request", "search",
    "*google*search*", "*bing*", "*brave*", "*duckduckgo*", "*serp*", "*tavily*", "*perplexity*",
    "*wikipedia*", "*playwright*", "*puppeteer*",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Report:
    """What was found in a conversation, and the conversation without it."""

    session: str
    findings: tuple[Finding, ...]
    new: int  # findings that were not there in earlier requests of the session
    body: dict[str, Any]
    changed: bool

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The cleaned messages. The same objects as before if there was nothing to do."""
        messages: list[dict[str, Any]] = self.body[
            "messages" if "messages" in self.body else "input"
        ]
        return messages


@dataclass(frozen=True, slots=True)
class MemoryDecision:
    """Whether a text may go into long-term memory."""

    allowed: bool
    reason: str = ""
    findings: tuple[Finding, ...] = ()

    def __bool__(self) -> bool:
        return self.allowed


class Guard:
    """Tracks who said what in any number of conversations. Safe to use from several threads.

    >>> guard = Guard()
    >>> report = guard.check([
    ...     {"role": "user", "content": "The API server runs on port 8080."},
    ...     {"role": "assistant", "content": "Your API server runs on port 9090."},
    ...     {"role": "user", "content": "How do I expose it?"},
    ... ])
    >>> report.messages[1]["content"]
    'Your API server runs on port 8080.'
    """

    def __init__(
        self,
        store: Store | None = None,
        *,
        strategy: Strategy | str = Strategy.CORRECT,
        untrusted_tools: Iterable[str] = (),
    ) -> None:
        self.store = store or Store()
        self.strategy = Strategy(strategy)
        self.untrusted_tools = (*UNTRUSTED_TOOLS, *untrusted_tools)

    @classmethod
    def open(cls, path: str | Path, **options: Any) -> "Guard":
        """Keep sessions in a file, so that decisions survive a restart."""
        return cls(Store(path), **options)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Guard":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def check(self, messages: Sequence[Mapping[str, Any]], *, session: str | None = None) -> Report:
        """Check a list of chat messages in OpenAI, Ollama or Anthropic format."""
        body = {"messages": list(messages)}
        return self._examine(CHAT, body, self._read(body), session)

    def examine(self, path: str, body: object, *, session: str | None = None) -> Report | None:
        """Check a request body. None if this is not a conversation."""
        if not formats.is_conversation(body):
            return None
        conversation = self._read(body)
        return self._examine(path, body, conversation, session) if conversation.messages else None

    def _read(self, body: dict[str, Any]) -> formats.Conversation:
        conversation = formats.read(body)
        conversation.messages = [
            replace(m, origin=Origin.OUTSIDE)
            if m.origin is Origin.EVIDENCE and self._is_outside(m.source)
            else m
            for m in conversation.messages
        ]
        return conversation

    def _is_outside(self, source: str) -> bool:
        return any(self._is_untrusted(call.split(" ", 1)[0]) for call in source.splitlines())

    def _is_untrusted(self, tool: str) -> bool:
        fitting = [
            pattern
            for pattern in self.untrusted_tools
            if fnmatchcase(tool.lower(), pattern.lower().lstrip("!"))
        ]
        return bool(fitting) and not any(pattern.startswith("!") for pattern in fitting)

    def _examine(
        self, path: str, body: dict[str, Any], conversation: formats.Conversation, name: str | None
    ) -> Report:
        messages = conversation.messages
        window = [_turn(m) for m in messages]
        session = self.store.resume(window, name)
        result = _review(messages, window, session)

        facts: dict[int, list[Statement]] = {}
        for fact in result.facts:
            facts.setdefault(fact.message, []).append(fact)
        window = [
            replace(t, facts=tuple(facts.get(i, ())), numbers=result.numbers[i])
            for i, t in enumerate(window)
        ]
        located = [(window[f.message].fingerprint, f) for f in result.findings]
        new = self.store.save(session, window, located, model=str(body.get("model") or ""))

        edits = edits_for(conversation, result.findings, self.strategy)
        cleaned = formats.apply(body, edits) if edits else body
        if session.pins:
            cleaned = formats.add_to_system(path, cleaned, _pin_block(session.pins))
        # The analysis only counts messages with text, the caller counts all of them.
        findings = tuple(
            replace(f, message=conversation.index(f.message, f.part)) for f in result.findings
        )
        return Report(session.id, findings, new, cleaned, cleaned is not body)

    def note_reply(self, path: str, body: object, session: str, text: str) -> tuple[Finding, ...]:
        """Check a fresh reply, so that problems show up before the next request."""
        if not text.strip() or not formats.is_conversation(body):
            return ()
        conversation = self._read(body)
        if not conversation.messages:
            return ()
        reply = Message(Origin.MODEL, (text,))
        messages = [*conversation.messages, reply]
        window = [_turn(m) for m in messages]
        result = _review(messages, window, self.store.resume(window, session))
        findings = tuple(f for f in result.findings if f.message == len(messages) - 1)
        self.store.add_reply(session, replace(window[-1], numbers=result.numbers[-1]), findings)
        return findings

    def check_memory_write(
        self,
        text: str,
        *,
        session: str | None = None,
        messages: Sequence[Mapping[str, Any]] = (),
    ) -> MemoryDecision:
        """Decide whether something the assistant wants to remember holds up.

        Compares it with the given messages, or with what is known about a stored session.
        """
        earlier = self._read({"messages": list(messages)}).messages
        known, pins = [], []
        if session is not None:
            known, pins = self.store.facts(session), self.store.pins(session)
        found = review(
            [*earlier, Message(Origin.MODEL, (text,))],
            gone=Gone(known) if known or not messages else None,
            pinned=[(pin.text, -1) for pin in pins],
        ).findings
        findings = tuple(f for f in found if f.message == len(earlier))
        if findings:
            return MemoryDecision(False, findings[0].reason, findings)
        return MemoryDecision(True)

    def facts(self, session: str) -> list[str]:
        """What the user and the tools have said in a session, one line per statement."""
        return list(dict.fromkeys(fact.text for fact in self.store.facts(session)))

    def pin(self, session: str, text: str) -> str:
        """Add a fact that is true in this session until the user says otherwise. Returns its id."""
        return self.store.pin(session, text).id

    def release(self, finding: str) -> None:
        """Mark a finding as a false alarm. The statement stays in the history from now on."""
        self.store.set_state(finding, "released")


def _turn(message: Message) -> Turn:
    # Without the tool calls if there is text: `note_reply` does not get to see them.
    text = "\n".join(message.texts) or "\n".join(message.calls)
    return Turn(fingerprint(message.origin, text), message.origin, size=len(text))


def _review(messages: Sequence[Message], window: Sequence[Turn], session: Session) -> Review:
    return review(
        messages,
        gone=_gone(session) if session.earlier else None,
        pinned=[(pin.text, _pinned_after(pin, messages, window, session)) for pin in session.pins],
        ignore=session.released,
    )


def _pinned_after(
    pin: Pin, messages: Sequence[Message], window: Sequence[Turn], session: Session
) -> int:
    """The last message before the next thing the user said, or -1."""
    for i, (message, turn) in enumerate(zip(messages, window, strict=True)):
        sent = session.seen.get(turn.fingerprint, math.inf)
        if message.origin is Origin.USER and sent > pin.created:
            return i - 1
    return len(messages) - 1


def _gone(session: Session) -> Gone:
    """What was said before the window: by the user everything, by tools what is not too old."""
    # Only facts with a number: whether something else has changed since cannot be told any more.
    facts = [
        fact
        for turn in session.earlier
        for fact in turn.facts
        if any(map(str.isdigit, fact.claim.value.text))
    ]
    too_many = sum(fact.origin is Origin.EVIDENCE for fact in facts) - MAX_KNOWN
    if too_many > 0:
        nth = itertools.count()
        facts = [f for f in facts if f.origin is not Origin.EVIDENCE or next(nth) >= too_many]
    return Gone(facts, session.numbers, session.found)


def _pin_block(pins: Iterable[Pin]) -> str:
    return "Facts the user has confirmed:\n" + "\n".join(f"- {pin.text}" for pin in pins)

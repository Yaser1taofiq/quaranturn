"""The objects that the other modules pass around."""

from collections.abc import Container, Sequence
from dataclasses import dataclass
from enum import StrEnum

from quaranturn.claims import Claim
from quaranturn.text import fingerprint
from quaranturn.values import Value


class Origin(StrEnum):
    """Who stands behind a statement."""

    USER = "user"
    EVIDENCE = "evidence"  # the output of a tool
    OUTSIDE = "outside"  # text a tool brought in from the web: nobody vouches for it
    SYSTEM = "system"
    MODEL = "model"


class Verdict(StrEnum):
    CONTRADICTION = "contradiction"  # the user or a tool said otherwise
    UNCONFIRMED = "unconfirmed"  # refers to a confirmation nobody gave
    DERIVED = "derived"  # builds on a statement that was wrong
    UNDONE = "undone"  # reports work that no tool call did


@dataclass(frozen=True, slots=True)
class Message:
    origin: Origin
    texts: tuple[str, ...]
    calls: tuple[str, ...] = ()  # name and arguments of the tool calls it makes
    source: str = ""  # for tool output: the call that produced it


@dataclass(frozen=True, slots=True)
class Statement:
    """A claim together with the place it was made."""

    claim: Claim
    text: str
    origin: Origin
    message: int = 0
    part: int = 0
    start: int = 0
    end: int = 0
    code: bool = False


@dataclass(frozen=True, slots=True)
class Finding:
    """A sentence, table row or line of the assistant that should not be relied on."""

    verdict: Verdict
    message: int  # index in the list of messages
    part: int  # index of the text in a message that has several
    start: int
    end: int
    text: str
    reason: str
    statement: Statement | None = None
    against: Statement | None = None
    wrong: Value | None = None
    right: Value | None = None
    source: Origin | None = None  # who gave the right value

    @property
    def id(self) -> str:
        """Depends on what was said, not on where: it survives a shortened history."""
        right = self.right.text if self.right else ""
        return fingerprint(self.verdict, f"{self.text}\n{right}")[:10]


@dataclass(frozen=True, slots=True)
class Review:
    findings: tuple[Finding, ...]
    facts: tuple[Statement, ...]  # everything the user, the tools and the system prompt stated
    numbers: tuple[frozenset[str], ...]  # for each message, see `Gone`


@dataclass(frozen=True, slots=True)
class Gone:
    """What is left of messages that are no longer part of the conversation."""

    facts: Sequence[Statement] = ()
    numbers: frozenset[str] = frozenset()  # what the user and the assistant used, except mistakes
    found: Container[str] = ()  # ids of what was found while they were there


SAID = {
    Origin.USER: "the user said",
    Origin.EVIDENCE: "a tool said",
    Origin.OUTSIDE: "a web page said",
    Origin.SYSTEM: "the system prompt said",
}

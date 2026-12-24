"""Remembers sessions in SQLite: facts, findings, and what the user decided about them.

Full messages are not kept. For every message there is a fingerprint, for messages from the user or
a tool the sentences that contain a fact, and for messages from the user or the assistant the
numbers in them.
"""

import json
import math
import os
import sqlite3
import threading
import time
import uuid
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from quaranturn.claims import Claim, Mood
from quaranturn.types import Finding, Origin, Statement
from quaranturn.values import Value

VERSION = 1
MAX_TURNS = 5000
MAX_IN_MEMORY = 1000  # sessions of a store without a file, where nobody runs `purge`
# What two requests must have in common to belong together: this many characters of the assistant's
# own words, or this many messages in a row. "Hi" and "Hello! How can I help you today?" are the
# beginning of too many conversations, and so is a long greeting.
COMMON_SIZE = 200
COMMON_TURNS = 3

_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    model TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    updated REAL NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE turns (
    session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    origin TEXT NOT NULL,
    facts BLOB NOT NULL DEFAULT x'',  -- compressed JSON
    numbers TEXT NOT NULL,  -- separated by spaces
    seen REAL NOT NULL,  -- when it was sent for the first time
    PRIMARY KEY (session, position)
);
CREATE INDEX turns_by_fingerprint ON turns(fingerprint);
CREATE TABLE findings (
    session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    turn TEXT NOT NULL,
    verdict TEXT NOT NULL,
    text TEXT NOT NULL,
    reason TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'active',
    created REAL NOT NULL,
    PRIMARY KEY (session, id)
);
CREATE TABLE pins (
    session TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    text TEXT NOT NULL,
    created REAL NOT NULL,
    PRIMARY KEY (session, id)
);
"""


class StoreError(Exception):
    """The database is missing, broken, or was written by a newer version."""


@dataclass(frozen=True, slots=True)
class Turn:
    fingerprint: str
    origin: Origin
    facts: tuple[Statement, ...] = ()
    numbers: frozenset[str] = frozenset()
    size: int = 0  # characters; not stored


@dataclass(frozen=True, slots=True)
class Pin:
    id: str
    text: str
    created: float


@dataclass(frozen=True, slots=True)
class Session:
    """What is known about a conversation before looking at the current request."""

    id: str
    earlier: tuple[Turn, ...] = ()  # turns the client no longer sends
    numbers: frozenset[str] = frozenset()  # that came up in them
    released: frozenset[str] = frozenset()
    found: frozenset[str] = frozenset()
    pins: tuple[Pin, ...] = ()
    seen: Mapping[str, float] = field(default_factory=dict)  # fingerprint of a turn -> when


@dataclass(frozen=True, slots=True)
class SessionInfo:
    id: str
    model: str
    created: float
    updated: float
    requests: int
    turns: int
    findings: int


@dataclass(frozen=True, slots=True)
class StoredFinding:
    session: str
    id: str
    verdict: str
    text: str
    reason: str
    state: str
    created: float


class Store:
    """One SQLite file. Safe to use from several threads."""

    def __init__(self, path: str | Path = ":memory:", *, create: bool = True) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        if self.path != ":memory:":
            _prepare(Path(path), create)
        with self._access():
            # Transactions are explicit, see _write.
            self._db = sqlite3.connect(
                self.path, timeout=10, isolation_level=None, check_same_thread=False
            )
            self._db.row_factory = sqlite3.Row
            self._check_version()
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._migrate()

    def _check_version(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version > VERSION:
            raise StoreError(f"{self.path} was written by a newer version of quaranturn")
        if version == 0 and self._db.execute("SELECT 1 FROM sqlite_master").fetchone():
            raise StoreError(f"{self.path} belongs to another program, or to quaranturn 0.1")

    def _migrate(self) -> None:
        if self._db.execute("PRAGMA user_version").fetchone()[0] == VERSION:
            return
        with self._write():
            if self._db.execute("PRAGMA user_version").fetchone()[0] == 0:
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        self._db.execute(statement)
                self._db.execute(f"PRAGMA user_version = {VERSION}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _access(self) -> Iterator[None]:
        with self._lock:
            try:
                yield
            except sqlite3.DatabaseError as error:
                raise StoreError(f"cannot use {self.path}: {error}") from error

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._access():
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _rows(self, query: str, *values: object) -> list[sqlite3.Row]:
        with self._access():
            return self._db.execute(query, values).fetchall()

    # -- requests ---------------------------------------------------------------------------------

    def resume(self, window: Sequence[Turn], name: str | None = None) -> Session:
        """Find the session a request belongs to, or start one."""
        # System prompts are left out: many of them contain the time of day.
        spoken = [t for t in window if t.origin is not Origin.SYSTEM]
        for session in [name] if name else self._similar(spoken):
            rows = self._rows(
                "SELECT fingerprint FROM turns WHERE session = ? AND origin != 'system' "
                "ORDER BY position",
                session,
            )
            before = _turns_before(spoken, [r["fingerprint"] for r in rows], certain=bool(name))
            if before is not None:
                return self._session(session, before, {t.fingerprint for t in window})
        return Session(name or uuid.uuid4().hex[:12])

    def _similar(self, window: Sequence[Turn]) -> list[str]:
        """Sessions that have something in common with the window, the closest ones first."""
        rows = self._rows(
            "SELECT session FROM turns WHERE fingerprint IN (SELECT value FROM json_each(?)) "
            "GROUP BY session ORDER BY COUNT(DISTINCT fingerprint) DESC, MAX(rowid) DESC LIMIT 20",
            json.dumps([t.fingerprint for t in window[-100:]]),
        )
        return [r["session"] for r in rows]

    def _session(self, session: str, before: int, present: set[str]) -> Session:
        rows = self._rows(
            "SELECT fingerprint, origin, facts, numbers FROM turns "
            "WHERE session = ? AND origin != 'system' ORDER BY position LIMIT ?",
            session,
            before,
        )
        findings = self._rows("SELECT id, state FROM findings WHERE session = ?", session)
        seen = self._rows(
            "SELECT fingerprint, MIN(seen) AS first FROM turns WHERE session = ? "
            "GROUP BY fingerprint",
            session,
        )
        return Session(
            session,
            tuple(_load_turn(r) for r in rows if r["fingerprint"] not in present),
            frozenset(number for r in rows for number in r["numbers"].split()),
            frozenset(r["id"] for r in findings if r["state"] == "released"),
            frozenset(r["id"] for r in findings),
            tuple(self.pins(session)),
            {r["fingerprint"]: r["first"] for r in seen},
        )

    def save(
        self,
        session: Session,
        window: Sequence[Turn],
        findings: Sequence[tuple[str, Finding]],
        *,
        model: str = "",
    ) -> int:
        """Write one request: the turns, and findings as (fingerprint of the turn, finding).

        Returns how many of the findings are new.
        """
        now = time.time()
        # What is new here came after the pins, even if the clock has not moved on since. On Windows
        # it goes in steps of 15 ms.
        seen = max([now, *(math.nextafter(pin.created, math.inf) for pin in session.pins)])
        turns = [*session.earlier, *window][-MAX_TURNS:]
        with self._write() as db:
            db.execute(
                "INSERT INTO sessions(id, model, created, updated, requests) "
                "VALUES (?, ?, ?, ?, 1) ON CONFLICT(id) DO UPDATE "
                "SET updated = excluded.updated, requests = requests + 1, "
                "model = CASE WHEN excluded.model = '' THEN model ELSE excluded.model END",
                (session.id, _text(model), now, now),
            )
            stored = [
                r["fingerprint"]
                for r in db.execute(
                    "SELECT fingerprint FROM turns WHERE session = ? ORDER BY position",
                    (session.id,),
                )
            ]
            same = 0
            while same < min(len(stored), len(turns)) and stored[same] == turns[same].fingerprint:
                same += 1
            if same < len(stored):
                db.execute(
                    "DELETE FROM turns WHERE session = ? AND position >= ?", (session.id, same)
                )
            db.executemany(
                "INSERT INTO turns(session, position, fingerprint, origin, facts, numbers, seen) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        session.id,
                        i,
                        t.fingerprint,
                        t.origin,
                        _dump(t.facts),
                        " ".join(sorted(t.numbers)),
                        session.seen.get(t.fingerprint, seen),
                    )
                    for i, t in enumerate(turns[same:], start=same)
                ],
            )
            db.execute(
                "UPDATE findings SET state = 'resolved' WHERE session = ? AND state = 'active' "
                "AND turn IN (SELECT value FROM json_each(?))",
                (session.id, json.dumps([t.fingerprint for t in window])),
            )
            count = "SELECT COUNT(*) FROM findings WHERE session = ?"
            before: int = db.execute(count, (session.id,)).fetchone()[0]
            db.executemany(
                "INSERT INTO findings(session, id, turn, verdict, text, reason, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(session, id) DO UPDATE SET state = 'active' WHERE state = 'resolved'",
                [
                    (session.id, f.id, turn, f.verdict, _text(f.text), _text(f.reason), now)
                    for turn, f in findings
                ],
            )
            after: int = db.execute(count, (session.id,)).fetchone()[0]
            if self.path == ":memory:":
                db.execute(
                    "DELETE FROM sessions WHERE id IN "
                    "(SELECT id FROM sessions ORDER BY updated DESC, rowid DESC LIMIT -1 OFFSET ?)",
                    (MAX_IN_MEMORY,),
                )
        return after - before

    def add_reply(self, session: str, turn: Turn, findings: Sequence[Finding]) -> None:
        """Append the reply that just came in. The next request will bring it along anyway."""
        now = time.time()
        with self._write() as db:
            row = db.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 AS next FROM turns WHERE session = ?",
                (session,),
            ).fetchone()
            db.execute(
                "INSERT INTO turns(session, position, fingerprint, origin, numbers, seen) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session,
                    row["next"],
                    turn.fingerprint,
                    turn.origin,
                    " ".join(sorted(turn.numbers)),
                    now,
                ),
            )
            db.executemany(
                "INSERT OR IGNORE INTO findings(session, id, turn, verdict, text, reason, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        session,
                        f.id,
                        turn.fingerprint,
                        f.verdict,
                        _text(f.text),
                        _text(f.reason),
                        now,
                    )
                    for f in findings
                ],
            )

    # -- inspection -------------------------------------------------------------------------------

    def sessions(self, limit: int = 50) -> list[SessionInfo]:
        rows = self._rows(
            "SELECT s.*, (SELECT COUNT(*) FROM turns t WHERE t.session = s.id) AS turns, "
            "(SELECT COUNT(*) FROM findings f WHERE f.session = s.id AND f.state = 'active') "
            "AS findings FROM sessions s ORDER BY s.updated DESC, s.rowid DESC LIMIT ?",
            limit,
        )
        return [SessionInfo(**dict(r)) for r in rows]

    def find_session(self, prefix: str) -> str:
        """The full id for the beginning of one."""
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._rows("SELECT id FROM sessions WHERE id LIKE ? ESCAPE '\\'", escaped + "%")
        exact = [r["id"] for r in rows if r["id"] == prefix]
        if exact or len(rows) == 1:
            return str((exact or [rows[0]["id"]])[0])
        raise StoreError(f"no session {prefix!r}" if not rows else f"{prefix!r} is ambiguous")

    def findings(self, session: str) -> list[StoredFinding]:
        rows = self._rows(
            "SELECT session, id, verdict, text, reason, state, created FROM findings "
            "WHERE session = ? ORDER BY created, rowid",
            session,
        )
        return [StoredFinding(**dict(r)) for r in rows]

    def facts(self, session: str) -> list[Statement]:
        rows = self._rows("SELECT facts FROM turns WHERE session = ? ORDER BY position", session)
        return [fact for r in rows for fact in _load(r["facts"])]

    # -- decisions --------------------------------------------------------------------------------

    def set_state(self, finding: str, state: str) -> StoredFinding:
        """Release a finding ("leave this alone") or make it active again."""
        rows = self._rows(
            "SELECT session, id, verdict, text, reason, state, created FROM findings "
            "WHERE id LIKE ?",
            finding + "%",
        )
        if not finding.isalnum() or not rows:
            raise StoreError(f"no finding {finding!r}")
        if len({r["id"] for r in rows}) > 1:
            raise StoreError(f"{finding!r} is ambiguous")
        with self._write() as db:
            db.execute("UPDATE findings SET state = ? WHERE id = ?", (state, rows[0]["id"]))
        return StoredFinding(**{**dict(rows[0]), "state": state})

    def pins(self, session: str) -> list[Pin]:
        rows = self._rows(
            "SELECT id, text, created FROM pins WHERE session = ? ORDER BY created, rowid", session
        )
        return [Pin(**dict(r)) for r in rows]

    def pin(self, session: str, text: str) -> Pin:
        now = time.time()
        with self._write() as db:
            last = db.execute("SELECT MAX(seen) FROM turns WHERE session = ?", (session,))
            pin = Pin(uuid.uuid4().hex[:8], text, max(now, last.fetchone()[0] or 0))
            db.execute(
                "INSERT OR IGNORE INTO sessions(id, created, updated) VALUES (?, ?, ?)",
                (session, now, now),
            )
            db.execute("INSERT INTO pins VALUES (?, ?, ?, ?)", (session, pin.id, text, pin.created))
        return pin

    def unpin(self, pin: str) -> bool:
        with self._write() as db:
            return db.execute("DELETE FROM pins WHERE id = ?", (pin,)).rowcount > 0

    def purge(self, session: str | None = None, *, older_than_days: float | None = None) -> int:
        """Delete one session, old sessions, or everything. Returns how many went."""
        with self._write() as db:
            if session is not None:
                done = db.execute("DELETE FROM sessions WHERE id = ?", (session,))
            elif older_than_days is not None:
                limit = time.time() - older_than_days * 86400
                done = db.execute("DELETE FROM sessions WHERE updated < ?", (limit,))
            else:
                done = db.execute("DELETE FROM sessions")
        if done.rowcount:
            with self._access():
                self._db.execute("VACUUM")
        return done.rowcount


def _turns_before(window: Sequence[Turn], stored: list[str], *, certain: bool) -> int | None:
    """How many of the stored turns came before the window. None if they do not belong together.

    Clients send the whole history, or cut off the beginning, or replace it with a summary. Users go
    back and edit a message, and then everything that followed it is gone. Two chats can also have
    something in common without being the same: a support bot greets everybody with the same words,
    and an agent begins every task with the same look around.
    """
    sent = [t.fingerprint for t in window]
    if stored == sent[: len(stored)]:
        goes_on = len(sent) > len(stored) or any(t.origin is Origin.MODEL for t in window)
        return 0 if certain or goes_on else None
    blocks = SequenceMatcher(None, stored, sent, autojunk=False).get_matching_blocks()
    for a, b, size in reversed(blocks):
        replies = sum(t.size for t in window[b : b + size] if t.origin is Origin.MODEL)
        if b == 0:
            enough = size >= COMMON_TURNS or (replies >= COMMON_SIZE and (size > 1 or a > 0))
        else:  # after a summary, which is shorter than what it replaces, comes the latest part
            is_latest = len(stored) - (a + size) <= 2
            enough = replies >= COMMON_SIZE and size > 1 and a > b and is_latest
        if enough:
            return a
    if not certain:
        return None
    a, b, size = max(blocks, key=lambda block: block.size)
    if not size:
        return len(stored)
    return a if a > b else 0


def _prepare(path: Path, create: bool) -> None:
    if path.is_file():
        return
    if not create:
        raise StoreError(f"nothing recorded yet ({path} does not exist)")
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Conversations are private: readable by the owner only. Windows profiles already are.
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    except OSError as error:
        raise StoreError(f"cannot create {path}: {error}") from error


def _dump(facts: Sequence[Statement]) -> bytes:
    if not facts:
        return b""
    rows = json.dumps(
        [
            {
                "text": s.text[:500],
                "about": sorted(s.claim.about),
                "scope": sorted(s.claim.scope),
                "kind": s.claim.value.kind,
                "value": s.claim.value.text,
                "key": s.claim.value.key,
                "approx": s.claim.value.approx,
                "mood": s.claim.mood,
                "negated": s.claim.negated,
                "firm": s.claim.firm,
                "bare": s.claim.bare,
                "origin": s.origin,
            }
            for s in facts
        ],
        separators=(",", ":"),
    )
    return zlib.compress(rows.encode())


def _text(text: str) -> str:
    """SQLite takes no half characters, and a tool can return JSON with "\\ud83d" in it."""
    return text[:1000].encode("utf-8", "replace").decode()


def _load_turn(row: sqlite3.Row) -> Turn:
    numbers = frozenset(row["numbers"].split())
    return Turn(row["fingerprint"], Origin(row["origin"]), _load(row["facts"]), numbers)


def _load(data: bytes) -> tuple[Statement, ...]:
    try:
        return tuple(
            Statement(
                Claim(
                    about=frozenset(d["about"]),
                    value=Value(d["kind"], d["value"], tuple(d["key"]), d["approx"]),
                    mood=Mood(d["mood"]),
                    negated=d["negated"],
                    scope=frozenset(d["scope"]),
                    firm=d["firm"],
                    bare=d["bare"],
                ),
                d["text"],
                Origin(d["origin"]),
            )
            for d in (json.loads(zlib.decompress(data)) if data else ())
        )
    except (zlib.error, ValueError, KeyError, TypeError) as error:
        raise StoreError("the database is damaged, its facts cannot be read") from error

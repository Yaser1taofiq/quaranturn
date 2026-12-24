import sqlite3
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from quaranturn.guard import Guard
from quaranturn.store import Store, StoreError, Turn
from quaranturn.types import Origin


def turns(*texts: str) -> list[Turn]:
    """Alternating user and assistant turns; the text doubles as the fingerprint."""
    return [
        Turn(t, Origin.MODEL if i % 2 else Origin.USER, size=len(t)) for i, t in enumerate(texts)
    ]


LONG = "a detailed answer " * 20


@pytest.mark.parametrize(
    ("stored", "sent", "same"),
    [
        (["hi", "hello"], ["hi", "hello", "more"], True),
        (["hi"], ["hi", "hello", "more"], True),  # the first reply was only a tool call
        (["hi"], ["hi"], False),  # everybody says hi
        (["hi", "hello"], ["hi"], False),
        (["hi", "hello"], ["hi", "good day", "more"], False),
        (["port 80", "hello", "a"], ["hi", "hello", "b"], False),
        (["hi", "hello", "a", "b"], ["hi", "hello", "c"], False),
        ([LONG, "hello", "a"], [LONG, "good day", "b"], False),  # a long greeting
        (["u1", "a1", "u2", "a2"], ["u1", "a1", "u2"], True),  # regenerated
        (["u1", LONG, "u2", "a2"], ["u1", LONG, "u3"], True),  # edited
        (["u1", "a1", "u2", "a2", "u3", LONG], ["summary", "ok", "u3", LONG, "u4"], True),
        (["u1", "a1", "u2", LONG], ["u2", LONG, "u3"], True),  # only the end
        (["u1", LONG, "u2", "a2"], ["v1", LONG, "v2"], False),  # a support bot says hello
        (["u1", LONG, "u2", "a2"], ["v1", LONG, "u2", "a2", "v3"], False),  # same first steps
        (["u1", "a1", "u2", LONG, "u3"], ["v1", LONG, "v2"], False),  # "I cannot do that, but"
        (["u1", "a1", "u2", "a2"], ["u2", "a2", "u3"], False),  # too little to be sure
    ],
)
def test_sessions_are_recognized(stored: list[str], sent: list[str], same: bool) -> None:
    store = Store()
    first = store.resume(turns(*stored))
    store.save(first, turns(*stored), [])
    assert (store.resume(turns(*sent)).id == first.id) is same


def test_what_was_cut_off_is_remembered_and_what_was_edited_is_not() -> None:
    store = Store()
    window = turns("u1", "a1", "u2", "a2", "u3", "a3")
    session = store.resume(window, "s")
    store.save(session, window, [])
    shortened = store.resume(window[2:4], "s")
    assert [t.fingerprint for t in shortened.earlier] == ["u1", "a1"]
    store.save(shortened, [*window[2:4], *turns("u3 edited")], [])
    again = store.resume(turns("u1", "a1", "u2", "a2", "u3 edited"), "s")
    assert again.earlier == ()
    # A "yes" after the edited message is no sign that the old version still counts.
    store.save(again, turns("u1", "a1", "port 80", "a2", "yes"), [])
    assert store.resume(turns("u1", "a1", "port 90", "b2", "yes"), "s").earlier == ()


def test_parallel_requests_lose_nothing(tmp_path: Path) -> None:
    store = Store(tmp_path / "q.db")

    def work(n: int) -> str:
        window = turns(f"question {n}", f"answer {n}")
        session = store.resume(window, f"session {n % 8}")
        store.save(session, window, [])
        return session.id

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(work, range(160)))
    sessions = store.sessions()
    assert (len(sessions), sum(s.requests for s in sessions)) == (8, 160)


def test_two_processes_can_share_a_file(tmp_path: Path) -> None:
    one, two = Store(tmp_path / "q.db"), Store(tmp_path / "q.db")
    one.save(one.resume(turns("u", "a"), "s"), turns("u", "a"), [])
    assert two.sessions()[0].id == "s"
    two.purge()
    assert one.sessions() == []


def test_reading_does_not_create_a_file(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="nothing recorded yet"):
        Store(tmp_path / "none" / "q.db", create=False)
    assert not (tmp_path / "none").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no permission bits")
def test_the_file_is_private(tmp_path: Path) -> None:
    Store(tmp_path / "new" / "q.db")
    assert (tmp_path / "new" / "q.db").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "new").stat().st_mode & 0o777 == 0o700


def test_foreign_and_newer_files_are_refused(tmp_path: Path) -> None:
    (tmp_path / "text.db").write_text("this is not a database, " * 50, encoding="utf-8")
    with pytest.raises(StoreError, match="not a database"):
        Store(tmp_path / "text.db")
    with sqlite3.connect(tmp_path / "newer.db") as db:
        db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(StoreError, match="newer version"):
        Store(tmp_path / "newer.db")
    with sqlite3.connect(tmp_path / "other.db") as db:
        db.execute("CREATE TABLE sessions (id TEXT)")
    db.close()
    with pytest.raises(StoreError, match="another program"):
        Store(tmp_path / "other.db")


def test_purge(tmp_path: Path) -> None:
    store = Store(tmp_path / "q.db")
    for name in ("a", "b", "c"):
        store.save(store.resume([], name), turns("u", name), [])
    store.pin("a", "The port is 8080.")
    assert store.purge("a") == 1
    assert store.pins("a") == []
    assert store.purge(older_than_days=1) == 0
    assert store.purge() == 2


def test_ids_may_be_shortened() -> None:
    store = Store()
    for name in ("abc1", "abd2", "x%_y"):
        store.save(store.resume([], name), turns("u", "a"), [])
    assert store.find_session("abc") == "abc1"
    assert store.find_session("x%") == "x%_y"
    with pytest.raises(StoreError, match="ambiguous"):
        store.find_session("ab")
    with pytest.raises(StoreError, match="no session"):
        store.find_session("%")


def test_a_finding_is_new_only_once() -> None:
    messages = [
        {"role": "user", "content": "My API server runs on port 8080."},
        {"role": "assistant", "content": "Your API server runs on port 9090."},
    ]
    with Guard() as guard:
        assert [guard.check(messages).new for _ in range(3)] == [1, 0, 0]


def test_the_conversation_itself_is_not_stored(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "My API server runs on port 8080. I had a horrible day."},
        {"role": "assistant", "content": "I am sorry to hear about your horrible day."},
    ]
    with Guard.open(tmp_path / "q.db") as guard:
        guard.check(messages)
    with sqlite3.connect(tmp_path / "q.db") as db:
        facts = [zlib.decompress(row[0]) for row in db.execute("SELECT facts FROM turns") if row[0]]
        db.execute("UPDATE turns SET facts = x''")
        rest = "\n".join(db.iterdump())
    db.close()
    assert [b"8080" in f for f in facts] == [True]
    assert "horrible" not in str(facts) + rest


def test_only_a_file_keeps_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("quaranturn.store.MAX_IN_MEMORY", 2)
    monkeypatch.setattr("time.time", lambda: 1_800_000_000.0)  # as on Windows: 15 ms per tick
    for store, left in ((Store(), ["d", "c"]), (Store(tmp_path / "q.db"), ["d", "c", "b", "a"])):
        for name in "abcd":
            store.save(store.resume([], name), turns("u", name), [])
        assert [s.id for s in store.sessions()] == left
        store.close()

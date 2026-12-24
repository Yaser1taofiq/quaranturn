import io
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from quaranturn import Guard, __version__
from quaranturn.cli import main

CHAT = [
    {"role": "user", "content": "The API server runs on port 8080. Größe: 5 GB 🦙"},
    {"role": "assistant", "content": "Your API server runs on port 9090."},
]


@pytest.fixture(autouse=True)
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "q.db"
    monkeypatch.setenv("QUARANTURN_DATABASE", str(path))
    monkeypatch.setattr("quaranturn.config.config_dir", lambda: tmp_path / "none")
    return path


@pytest.fixture
def session(database: Path) -> str:
    with Guard.open(database) as guard:
        return guard.check(CHAT).session


def save(tmp_path: Path, content: object) -> str:
    path = tmp_path / "chat.json"
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_check_reports_and_sets_the_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", save(tmp_path, CHAT)]) == 1
    out = capsys.readouterr().out
    assert "message 1: contradiction" in out
    assert "1 finding in 2 messages" in out
    assert main(["check", save(tmp_path, {"messages": CHAT[:1]})]) == 0
    assert "no findings" in capsys.readouterr().out


def test_check_can_fix_and_print_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = save(tmp_path, CHAT)
    assert main(["check", "--fix", file]) == 0
    fixed = json.loads(capsys.readouterr().out)
    assert fixed == [CHAT[0], {**CHAT[1], "content": "Your API server runs on port 8080."}]
    assert main(["check", "--json", file]) == 1
    (finding,) = json.loads(capsys.readouterr().out)
    assert (finding["message"], finding["wrong"], finding["right"]) == (1, "9090", "8080")


def test_check_reads_standard_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(CHAT)))
    assert main(["check", "-"]) == 1


@pytest.mark.parametrize("text", ["not json", '{"a": 1}', "3"])
def test_unreadable_input(text: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "chat.json").write_text(text, encoding="utf-8")
    assert main(["check", str(tmp_path / "chat.json")]) == 2
    assert "quaranturn: " in capsys.readouterr().err


def test_looking_at_sessions(session: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sessions"]) == 0
    assert session in capsys.readouterr().out
    assert main(["show", session[:6]]) == 0
    assert "Your API server runs on port 9090." in capsys.readouterr().out
    assert main(["show", session, "--facts"]) == 0
    assert "The API server runs on port 8080." in capsys.readouterr().out
    assert main(["show", session, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["findings"][0]["state"] == "active"


def test_release_restore_pin_and_purge(session: str, capsys: pytest.CaptureFixture[str]) -> None:
    main(["show", session, "--json"])
    finding = json.loads(capsys.readouterr().out)["findings"][0]["id"]
    assert main(["release", finding]) == 0
    main(["show", session])
    assert "(released)" in capsys.readouterr().out
    assert main(["restore", finding]) == 0
    assert main(["pin", session, "The release is on 14 May."]) == 0
    pin = capsys.readouterr().out.split()[-1]
    assert main(["unpin", pin]) == 0
    assert main(["unpin", pin]) == 2
    assert main(["purge"]) == 2
    assert main(["purge", "--all"]) == 0
    assert "deleted 1 session" in capsys.readouterr().out


def test_reading_commands_leave_no_file_behind(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["sessions"]) == 2
    assert "nothing recorded yet" in capsys.readouterr().err
    assert not database.exists()


@pytest.mark.parametrize("damage", ["UPDATE turns SET facts = x'00ff'", "DROP TABLE findings"])
def test_a_damaged_database_is_no_reason_for_a_traceback(
    damage: str, session: str, database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with sqlite3.connect(database) as db:
        db.execute(damage)
    db.close()
    assert main(["show", session]) == 2
    assert capsys.readouterr().err.startswith("quaranturn: ")


def test_serving_the_network_needs_a_token(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serve", "--host", "0.0.0.0"]) == 2
    assert "--insecure" in capsys.readouterr().err


def test_escape_codes_do_not_reach_the_terminal(
    database: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reply = {"role": "assistant", "content": "Your API server\x1b[31m runs on port 9090."}
    with Guard.open(database) as guard:
        session = guard.check([CHAT[0], reply]).session
    assert main(["show", session]) == 0
    assert "\x1b" not in capsys.readouterr().out


def test_as_a_program_with_a_legacy_code_page(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "quaranturn", "check", "--fix", save(tmp_path, CHAT)]
    env = {"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    done = subprocess.run(command, capture_output=True, env={**os.environ, **env}, check=False)  # noqa: S603
    assert json.loads(done.stdout.decode("utf-8"))[0] == CHAT[0], done.stderr
    version = subprocess.run([*command[:3], "--version"], capture_output=True, check=True)  # noqa: S603
    assert version.stdout.decode().split() == ["quaranturn", __version__]

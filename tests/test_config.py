from pathlib import Path
from typing import Any

import pytest

from quaranturn import config
from quaranturn.config import ConfigError, Mode, Settings, load
from quaranturn.rewrite import Strategy


@pytest.fixture(autouse=True)
def nothing_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "config_dir", lambda: tmp_path / "none")


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_text(text, encoding=encoding)
    return path


def test_defaults() -> None:
    assert load(environ={}) == Settings()


def test_flags_beat_the_environment_which_beats_the_file(tmp_path: Path) -> None:
    file = write(tmp_path / "c.toml", 'port = 1\nhost = "::1"\nmode = "observe"\n')
    settings = load(file, {"QUARANTURN_PORT": "2", "QUARANTURN_HOST": "localhost"}, port=3)
    assert (settings.port, settings.host, settings.mode) == (3, "localhost", Mode.OBSERVE)


def test_file_may_use_a_section_and_a_byte_order_mark(tmp_path: Path) -> None:
    text = '[quaranturn]\nstrategy = "redact"\nallowed_hosts = ["nas", "nas.lan"]\n'
    settings = load(write(tmp_path / "c.toml", text, "utf-8-sig"), {})
    assert settings.strategy is Strategy.REDACT
    assert settings.allowed_hosts == ("nas", "nas.lan")


def test_file_can_be_named_in_the_environment(tmp_path: Path) -> None:
    file = write(tmp_path / "c.toml", "port = 7")
    assert load(environ={"QUARANTURN_CONFIG": str(file)}).port == 7


def test_lists_in_the_environment() -> None:
    environ = {"QUARANTURN_ALLOWED_ORIGINS": "https://a.example, https://b.example"}
    assert load(environ=environ).allowed_origins == ("https://a.example", "https://b.example")
    environ = {"QUARANTURN_UNTRUSTED_TOOLS": '["*web*", "read_email"]'}
    assert load(environ=environ).untrusted_tools == ("*web*", "read_email")


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"mode": "strict"}, "use one of: observe, enforce"),
        ({"port": "many"}, "port: 'many' is not valid"),
        ({"port": 70000}, "out of range"),
        ({"upstream": "localhost:11434"}, "not an http"),
        ({"timeout": 0}, "greater than 0"),
        ({"colour": "red"}, "unknown setting: colour"),
        ({"insecure": "maybe"}, "insecure"),
        ({"allowed_hosts": "[gpu-box"}, "allowed_hosts"),
    ],
)
def test_mistakes_are_named(values: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load(environ={}, **values)


def test_broken_and_missing_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load(write(tmp_path / "c.toml", "port ="), {})
    with pytest.raises(ConfigError, match="not found"):
        load(tmp_path / "none.toml", {})


def test_secrets_are_not_printed() -> None:
    shown = Settings(api_key="sk-1", token="t").public()
    assert (shown["api_key"], shown["token"]) == ("********", "********")
    assert Settings().public()["api_key"] == ""


@pytest.mark.parametrize(
    ("platform", "variable", "expected"),
    [
        ("linux", "XDG_DATA_HOME", "quaranturn"),
        ("win32", "LOCALAPPDATA", "quaranturn"),
    ],
)
def test_data_directory(
    platform: str, variable: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setenv(variable, str(tmp_path))
    assert config.data_dir() == tmp_path / expected


def test_data_directory_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.platform", "darwin")
    assert config.data_dir() == Path.home() / "Library" / "Application Support" / "quaranturn"


@pytest.mark.parametrize(
    ("host", "local"),
    [
        ("localhost", True),
        ("ollama.localhost", True),
        ("127.0.0.1", True),
        ("::1", True),
        ("0.0.0.0", False),
        ("192.168.1.5", False),
        ("localhost.evil.example", False),
        ("", False),
    ],
)
def test_local_addresses(host: str, local: bool) -> None:
    assert config.is_local(host) is local

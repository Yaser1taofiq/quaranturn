"""Settings from defaults, a TOML file, environment variables and command line flags."""

import ipaddress
import os
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from quaranturn.rewrite import Strategy

PREFIX = "QUARANTURN_"


class ConfigError(Exception):
    """A setting has a value we cannot work with."""


class Mode(StrEnum):
    OBSERVE = "observe"  # report findings, forward everything unchanged
    ENFORCE = "enforce"  # also correct the history before the model reads it


@dataclass(frozen=True, slots=True)
class Settings:
    """All options. Every one can be set in the file, the environment or on the command line."""

    upstream: str = "http://127.0.0.1:11434"
    host: str = "127.0.0.1"
    port: int = 8400
    mode: Mode = Mode.ENFORCE
    strategy: Strategy = Strategy.CORRECT
    untrusted_tools: tuple[str, ...] = ()
    api_key: str = field(default="", metadata={"secret": True})
    token: str = field(default="", metadata={"secret": True})
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    database: str = ""
    retention_days: int = 30
    timeout: float = 600.0
    insecure: bool = False
    max_request_mb: int = 64
    log_level: str = "info"

    def database_path(self) -> Path:
        return Path(self.database).expanduser() if self.database else data_dir() / "quaranturn.db"

    def public(self) -> dict[str, object]:
        """All values, with secrets blanked out."""
        shown: dict[str, object] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            shown[f.name] = "********" if f.metadata.get("secret") and value else value
        return shown


def is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def is_local(host: str) -> bool:
    """Does this name or address stay on this machine?"""
    if host in ("localhost", "host.docker.internal") or host.endswith(".localhost"):
        return True
    return is_address(host) and ipaddress.ip_address(host).is_loopback


def data_dir() -> Path:
    """Where applications keep their data on this system."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "quaranturn"


def config_dir() -> Path:
    if sys.platform in ("win32", "darwin"):
        return data_dir()
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "quaranturn"


def load(
    file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    **flags: object,
) -> Settings:
    """Merge all sources. Flags win over the environment, the environment over the file."""
    env = os.environ if environ is None else environ
    values: dict[str, Any] = {}
    path = _find_file(file, env)
    if path is not None:
        values.update(_read_file(path))
    for f in fields(Settings):
        if PREFIX + f.name.upper() in env:
            values[f.name] = env[PREFIX + f.name.upper()]
    values.update({name: value for name, value in flags.items() if value is not None})

    known = {f.name: f for f in fields(Settings)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ConfigError(f"unknown setting: {', '.join(unknown)}")
    defaults = Settings()
    converted: dict[str, Any] = {
        name: _convert(name, value, getattr(defaults, name)) for name, value in values.items()
    }
    return _checked(replace(defaults, **converted))


def _find_file(file: str | Path | None, env: Mapping[str, str]) -> Path | None:
    named = file or env.get(PREFIX + "CONFIG")
    if named:
        path = Path(named).expanduser()
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        return path
    usual = config_dir() / "config.toml"
    return usual if usual.is_file() else None


def _read_file(path: Path) -> dict[str, Any]:
    try:
        # Windows editors like to put a byte order mark in front, which tomllib rejects.
        table = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"cannot read {path}: {error}") from error
    section = table.get("quaranturn", table)
    return dict(section) if isinstance(section, dict) else {}


def _convert(name: str, value: object, default: object) -> object:
    try:
        if isinstance(default, StrEnum):
            return type(default)(str(value).lower())
        if isinstance(default, tuple):
            items = value.split(",") if isinstance(value, str) else value
            if isinstance(value, str) and value.lstrip().startswith("["):
                items = tomllib.loads(f"list = {value}")["list"]
            if not isinstance(items, list | tuple):
                raise ValueError
            return tuple(str(item).strip() for item in items if str(item).strip())
        if isinstance(default, bool):
            return {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}[
                str(value).lower()
            ]
        if isinstance(value, bool):
            raise ValueError
        if isinstance(default, int):
            return int(str(value))
        if isinstance(default, float):
            return float(str(value))
        return str(value)
    except (ValueError, KeyError):
        wanted = ""
        if isinstance(default, StrEnum):
            wanted = f", use one of: {', '.join(type(default))}"
        raise ConfigError(f"{name}: {value!r} is not valid{wanted}") from None


def _checked(s: Settings) -> Settings:
    url = urlsplit(s.upstream)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ConfigError(f"upstream: {s.upstream!r} is not an http(s) address")
    if not 0 <= s.port <= 65535:
        raise ConfigError(f"port: {s.port} is out of range")
    for name in ("retention_days", "timeout", "max_request_mb"):
        if getattr(s, name) <= 0:
            raise ConfigError(f"{name}: has to be greater than 0")
    if s.log_level.lower() not in ("debug", "info", "warning", "error"):
        raise ConfigError("log_level: use one of: debug, info, warning, error")
    return replace(s, upstream=s.upstream.rstrip("/"), log_level=s.log_level.lower())

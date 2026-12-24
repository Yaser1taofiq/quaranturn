"""The command line."""

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from quaranturn import __version__
from quaranturn.config import ConfigError, Mode, Settings, is_local, load
from quaranturn.guard import Guard
from quaranturn.rewrite import Strategy
from quaranturn.store import Store, StoreError
from quaranturn.types import Finding

OK, FOUND, FAILED = 0, 1, 2


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # Windows pipes default to a legacy code page
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    command: Callable[[argparse.Namespace], int] = args.command
    try:
        return command(args)
    except (ConfigError, StoreError, InputError) as error:
        print(f"quaranturn: {error}", file=sys.stderr)
        return FAILED
    except BrokenPipeError:  # `quaranturn show ... | head`
        sys.stderr.close()
        return OK


class InputError(Exception):
    pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quaranturn",
        description="Keeps a model's own mistakes from coming back as facts.",
    )
    parser.add_argument("--version", action="version", version=f"quaranturn {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", metavar="FILE", help="TOML file with settings")
    common.add_argument("--database", metavar="FILE", help="where sessions are stored")
    as_json = argparse.ArgumentParser(add_help=False)
    as_json.add_argument("--json", action="store_true", help="print JSON")
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")

    def add(name: str, command: Callable[[argparse.Namespace], int], summary: str,
            *parents: argparse.ArgumentParser) -> argparse.ArgumentParser:  # fmt: skip
        sub = commands.add_parser(
            name, help=summary, description=summary, parents=[common, *parents]
        )
        sub.set_defaults(command=command)
        return sub

    p = add("serve", _serve, "Run the proxy.")
    p.add_argument("--upstream", metavar="URL", help="address of the model server")
    p.add_argument("--host", help="address to listen on")
    p.add_argument("--port", type=int, help="port to listen on")
    p.add_argument("--mode", choices=list(Mode), help="observe only reports, enforce also corrects")
    p.add_argument("--strategy", choices=list(Strategy), help="what happens to a wrong statement")
    p.add_argument("--log-level", choices=["debug", "info", "warning", "error"])
    p.add_argument("--insecure", action="store_true", default=None,
                   help="listen on a public address without a token")  # fmt: skip

    p = add("check", _check, "Check a saved conversation.", as_json)
    p.add_argument("file", help="JSON file with a list of messages, or - for standard input")
    p.add_argument("--fix", action="store_true", help="print the corrected conversation instead")
    p.add_argument("--strategy", choices=list(Strategy), help="what happens to a wrong statement")

    p = add("sessions", _sessions, "List recorded sessions.", as_json)
    p.add_argument("--limit", type=int, default=20)

    p = add("show", _show, "Show what was found in a session.", as_json)
    p.add_argument("session", help="id, or the beginning of one")
    p.add_argument("--facts", action="store_true", help="show what the user and the tools stated")

    p = add("release", _release, "Mark a finding as a false alarm.")
    p.add_argument("finding", help="id, as printed by show")
    p = add("restore", _restore, "Take a release back.")
    p.add_argument("finding", help="id, as printed by show")

    p = add("pin", _pin, "Add a fact that the model gets to see in a session.")
    p.add_argument("session")
    p.add_argument("text")
    p = add("unpin", _unpin, "Remove a pinned fact.")
    p.add_argument("pin", help="id, as printed by show")

    p = add("purge", _purge, "Delete recorded sessions.")
    p.add_argument("session", nargs="?", help="only this session")
    p.add_argument("--older-than", type=float, metavar="DAYS")
    p.add_argument("--all", action="store_true", help="every session")

    add("config", _config, "Show the settings in effect.", as_json)
    return parser


def _settings(args: argparse.Namespace, *names: str) -> Settings:
    flags = {name: getattr(args, name) for name in ("database", *names)}
    return load(args.config, **flags)


def _store(args: argparse.Namespace) -> Store:
    return Store(_settings(args).database_path(), create=False)


# -- commands --------------------------------------------------------------------------------------


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from quaranturn.proxy import create_app

    names = ("upstream", "host", "port", "mode", "strategy", "log_level", "insecure")
    settings = _settings(args, *names)
    if not (is_local(settings.host) or settings.token or settings.insecure):
        raise ConfigError(
            f"listening on {settings.host} opens your model to the network. "
            "Set a token, or use --insecure if that is what you want"
        )
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    logging.getLogger("quaranturn").setLevel(settings.log_level.upper())
    app = create_app(settings)
    host = f"[{settings.host}]" if ":" in settings.host else settings.host
    print(
        f"quaranturn {__version__}, {settings.mode} mode\n"
        f"http://{host}:{settings.port} -> {settings.upstream}"
    )
    print(f"sessions: {settings.database_path()}", flush=True)
    _probe(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_config=None, access_log=False,
                server_header=False, date_header=False)  # fmt: skip
    return OK


def _probe(settings: Settings) -> None:
    """Say early that the model server is not running. It may still come up later."""
    import httpx

    local = is_local(urlsplit(settings.upstream).hostname or "")
    try:
        httpx.get(settings.upstream, timeout=2, trust_env=not local)
    except httpx.HTTPError:
        print(f"warning: nothing answers at {settings.upstream} yet", file=sys.stderr)


def _check(args: argparse.Namespace) -> int:
    body = _read_conversation(args.file)
    settings = _settings(args, "strategy")
    guard = Guard(strategy=settings.strategy, untrusted_tools=settings.untrusted_tools)
    report = guard.examine("", body)
    findings = report.findings if report else ()
    if args.fix:
        fixed = report.messages if report else body["messages"]
        print(json.dumps(fixed, ensure_ascii=False, indent=2))
        return OK
    if args.json:
        print(json.dumps([_as_dict(f) for f in findings], ensure_ascii=False, indent=2))
        return FOUND if findings else OK
    for f in findings:
        print(f"message {f.message}: {f.verdict}\n    {_line(f.text)}\n    {_line(f.reason)}")
    count = len(findings)
    print(f"{count or 'no'} finding{'' if count == 1 else 's'} in {len(body['messages'])} messages")
    return FOUND if findings else OK


def _read_conversation(name: str) -> dict[str, Any]:
    try:
        text = sys.stdin.read() if name == "-" else Path(name).read_text(encoding="utf-8-sig")
        body = json.loads(text)
    except (OSError, ValueError) as error:
        raise InputError(f"cannot read {name}: {error}") from error
    if isinstance(body, list):
        body = {"messages": body}
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise InputError(f'{name}: expected a list of messages, or an object with "messages"')
    return body


def _as_dict(f: Finding) -> dict[str, object]:
    return {
        "id": f.id,
        "message": f.message,
        "verdict": f.verdict,
        "text": f.text,
        "reason": f.reason,
        "wrong": f.wrong.text if f.wrong else None,
        "right": f.right.text if f.right else None,
    }


def _sessions(args: argparse.Namespace) -> int:
    rows = _store(args).sessions(args.limit)
    if args.json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
        return OK
    _table(
        ["SESSION", "LAST USED", "TURNS", "FINDINGS", "MODEL"],
        [[r.id, _when(r.updated), str(r.turns), str(r.findings), r.model or "-"] for r in rows],
    )
    return OK


def _show(args: argparse.Namespace) -> int:
    store = _store(args)
    session = store.find_session(args.session)
    findings, pins = store.findings(session), store.pins(session)
    facts = list(dict.fromkeys(s.text for s in store.facts(session)))
    if args.json:
        everything = {
            "session": session,
            "findings": [asdict(f) for f in findings],
            "pins": [asdict(p) for p in pins],
            "facts": facts,
        }
        print(json.dumps(everything, ensure_ascii=False, indent=2))
        return OK
    for p in pins:
        print(f"{p.id}  pinned\n    {_line(p.text)}")
    if args.facts:
        for fact in facts:
            print(_line(fact))
        return OK
    for f in findings:
        state = "" if f.state == "active" else f" ({f.state})"
        print(f"{f.id}  {f.verdict}{state}\n    {_line(f.text)}\n    {_line(f.reason)}")
    if not findings:
        print("nothing found in this session")
    return OK


def _release(args: argparse.Namespace) -> int:
    finding = _store(args).set_state(args.finding, "released")
    print(f"released, this stays in the history: {_line(finding.text)}")
    return OK


def _restore(args: argparse.Namespace) -> int:
    finding = _store(args).set_state(args.finding, "active")
    print(f"will be corrected again: {_line(finding.text)}")
    return OK


def _pin(args: argparse.Namespace) -> int:
    store = _store(args)
    pin = store.pin(store.find_session(args.session), args.text)
    print(f"pinned as {pin.id}")
    return OK


def _unpin(args: argparse.Namespace) -> int:
    if not _store(args).unpin(args.pin):
        raise StoreError(f"no pinned fact {args.pin!r}")
    return OK


def _purge(args: argparse.Namespace) -> int:
    store = _store(args)
    if args.session:
        count = store.purge(store.find_session(args.session))
    elif args.older_than is not None:
        count = store.purge(older_than_days=args.older_than)
    elif args.all:
        count = store.purge()
    else:
        raise InputError("name a session, or use --older-than DAYS or --all")
    print(f"deleted {count} session{'' if count == 1 else 's'}")
    return OK


def _config(args: argparse.Namespace) -> int:
    settings = _settings(args)
    values = {**settings.public(), "database": str(settings.database_path())}
    if args.json:
        print(json.dumps(values, indent=2))
        return OK
    for name, value in values.items():
        shown = ", ".join(value) if isinstance(value, tuple) else value
        print(f"{name:16} {shown}")
    return OK


# -- output ----------------------------------------------------------------------------------------


def _table(header: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )


def _when(moment: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(moment))


def _line(text: str, limit: int = 160) -> str:
    """One printable line. Model output may contain terminal escape codes."""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"

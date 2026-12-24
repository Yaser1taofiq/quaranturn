"""A fake model server, and the real proxy in front of it. Both listen on real sockets."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import uvicorn

from quaranturn.config import Settings
from quaranturn.guard import Guard
from quaranturn.proxy import create_app

Scope = dict[str, Any]


@dataclass
class Received:
    method: str
    path: str
    query: str
    headers: list[tuple[str, str]]
    body: bytes

    def header(self, name: str) -> str | None:
        return next((v for k, v in self.headers if k == name), None)

    @property
    def json(self) -> Any:
        return json.loads(self.body)


@dataclass
class Upstream:
    """Answers every request with the same prepared response and remembers what it was asked."""

    status: int = 200
    headers: list[tuple[str, str]] = field(
        default_factory=lambda: [("content-type", "application/json")]
    )
    chunks: list[bytes] = field(default_factory=lambda: [completion("Hello!")])
    requests: list[Received] = field(default_factory=list)
    before_chunk: Callable[[int], None] = lambda _: None
    hung_up: threading.Event = field(default_factory=threading.Event)
    url: str = ""

    async def __call__(self, scope: Scope, receive: Any, send: Any) -> None:
        import anyio

        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                await send({"type": f"{event['type']}.complete"})
                if event["type"] == "lifespan.shutdown":
                    return
        body, more = b"", True
        while more:
            event = await receive()
            body += event.get("body", b"")
            more = event.get("more_body", False)
        path = (scope.get("raw_path") or scope["path"].encode()).decode()
        headers = [(k.decode(), v.decode()) for k, v in scope["headers"]]
        self.requests.append(
            Received(scope["method"], path, scope["query_string"].decode(), headers, body)
        )

        async def watch() -> None:
            while (await receive())["type"] != "http.disconnect":
                pass
            self.hung_up.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(watch)
            raw = [(k.encode(), v.encode()) for k, v in self.headers]
            for i, chunk in enumerate(self.chunks):
                await anyio.to_thread.run_sync(self.before_chunk, i, abandon_on_cancel=True)
                if i == 0:
                    start = {"type": "http.response.start", "status": self.status, "headers": raw}
                    await send(start)
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
            tasks.cancel_scope.cancel()


def completion(text: str) -> bytes:
    message = {"role": "assistant", "content": text}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return json.dumps({"id": "1", "object": "chat.completion", "choices": [choice]}).encode()


@contextmanager
def running(app: Any) -> Iterator[str]:
    """Run an application on a free port."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None, server_header=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "server did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def upstream() -> Iterator[Upstream]:
    fake = Upstream()
    with running(fake) as url:
        fake.url = url
        yield fake


@pytest.fixture
def guard() -> Iterator[Guard]:
    with Guard() as guard:
        yield guard


Start = Callable[..., httpx.Client]


@pytest.fixture
def start(upstream: Upstream, guard: Guard) -> Iterator[Start]:
    """Start a proxy with the given settings and return a client for it."""
    open_things: list[Any] = []

    def _start(**settings: Any) -> httpx.Client:
        app = create_app(Settings(**{"upstream": upstream.url, **settings}), guard=guard)
        context = running(app)
        client = httpx.Client(base_url=context.__enter__(), timeout=20, trust_env=False)
        open_things.extend([context, client])
        return client

    yield _start
    for thing in reversed(open_things):
        thing.__exit__(None, None, None)


@pytest.fixture
def proxy(start: Start) -> httpx.Client:
    return start()

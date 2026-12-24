"""The HTTP proxy: checks chat requests on their way to the model and passes everything else on."""

import asyncio
import hmac
import json
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from fnmatch import fnmatchcase
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from quaranturn import __version__
from quaranturn.config import Mode, Settings, is_address, is_local
from quaranturn.formats import read_reply
from quaranturn.guard import Guard, Report
from quaranturn.types import Finding

log = logging.getLogger("quaranturn")

CHECKED_PATHS = (
    "/v1/chat/completions",
    "/chat/completions",
    "/v1/responses",
    "/responses",
    "/api/chat",
    "/v1/messages",
)
SESSION_HEADER = "x-quaranturn-session"
_LONGEST_REPLY = 8 * 1024 * 1024
_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
# Desktop applications, which no website can pretend to be.
_APP_SCHEMES = ("app", "file", "tauri", "vscode-webview", "vscode-file")
# These describe one connection, not the message (RFC 9110, section 7.6.1).
_HOP_BY_HOP = frozenset(
    {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
     "te", "trailer", "transfer-encoding", "upgrade"}
)  # fmt: skip


class TooLarge(Exception):
    pass


def create_app(settings: Settings, *, guard: Guard | None = None) -> Starlette:
    """Build the application."""
    own = guard or Guard.open(
        settings.database_path(),
        strategy=settings.strategy,
        untrusted_tools=settings.untrusted_tools,
    )
    proxy = Proxy(settings, own)

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        # HTTP_PROXY must not capture requests to a model on this machine.
        local = is_local(urlsplit(settings.upstream).hostname or "")
        timeout = httpx.Timeout(settings.timeout, connect=10)
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=20)
        async with httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=not local) as client:
            proxy.client = client
            await asyncio.to_thread(
                proxy.guard.store.purge, older_than_days=settings.retention_days
            )
            yield
        if guard is None:
            proxy.guard.close()

    return Starlette(
        routes=[
            Route("/healthz", proxy.health, methods=["GET"]),
            Route("/{path:path}", proxy.handle, methods=_METHODS),
        ],
        lifespan=lifespan,
    )


class Proxy:
    def __init__(self, settings: Settings, guard: Guard) -> None:
        self.settings = settings
        self.guard = guard
        self.client: httpx.AsyncClient

    async def health(self, request: Request) -> Response:
        if refusal := self._refuse(request, check_token=False):
            return refusal
        return JSONResponse({"status": "ok", "version": __version__, "mode": self.settings.mode})

    async def handle(self, request: Request) -> Response:
        if refusal := self._refuse(request):
            return refusal
        origin = request.headers.get("origin", "")
        if not self._is_listed(origin):
            return await self._handle(request)
        # The upstream does not know the origins that are allowed here, so we answer for it.
        if request.method == "OPTIONS" and "access-control-request-method" in request.headers:
            response = Response(status_code=204)
            response.headers["access-control-allow-methods"] = ", ".join(_METHODS)
            wanted = request.headers.get("access-control-request-headers", "*")
            response.headers["access-control-allow-headers"] = wanted
        else:
            response = await self._handle(request)
        response.headers["access-control-allow-origin"] = origin
        response.headers.add_vary_header("Origin")
        return response

    async def _handle(self, request: Request) -> Response:
        path = request.scope["path"].rstrip("/")
        if request.method != "POST" or path not in CHECKED_PATHS:
            return await self._forward(request, path, _body_of(request), None, None)
        try:
            body = await self._read(request)
        except TooLarge:
            limit = self.settings.max_request_mb
            return _error(413, f"request is larger than {limit} MB (setting: max_request_mb)")
        except ClientDisconnect:
            return Response(status_code=499)

        payload = _parse(body)
        report = await self._check(path, payload, request.headers.get(SESSION_HEADER))
        if report and report.changed and self.settings.mode is Mode.ENFORCE:
            body = json.dumps(report.body).encode()
        return await self._forward(request, path, body, payload, report)

    async def _check(self, path: str, payload: object, session: str | None) -> Report | None:
        try:
            report = await asyncio.to_thread(self.guard.examine, path, payload, session=session)
        except Exception:
            # A bug in here must never cost anybody their conversation.
            log.exception("check failed, request forwarded unchanged")
            return None
        if report and report.new:
            _announce(report.session, report.findings, report.new)
        return report

    async def _forward(
        self,
        request: Request,
        path: str,
        body: bytes | AsyncIterator[bytes] | None,
        payload: object,
        report: Report | None,
    ) -> Response:
        headers = self._request_headers(request, path)
        if report:
            headers.append(("accept-encoding", "identity"))  # the reply has to be readable for us
        if not isinstance(body, bytes) and "content-length" in request.headers:
            headers.append(("content-length", request.headers["content-length"]))
        outgoing = self.client.build_request(
            request.method, self._url(request), headers=headers, content=body
        )
        try:
            response = await self._send(request, outgoing)
        except httpx.TimeoutException:
            return _error(504, f"no answer from {self.settings.upstream} in time")
        except ClientDisconnect:
            return Response(status_code=499)
        except httpx.HTTPError as error:
            return _error(
                502, f"cannot reach {self.settings.upstream}: {error or type(error).__name__}"
            )
        if response is None:
            return Response(status_code=499)

        reply = bytearray()
        finish = None
        if report and response.status_code == 200:
            finish = BackgroundTask(self._check_reply, path, payload, report.session, reply)
        relay = StreamingResponse(_relay(response, reply), response.status_code, background=finish)
        relay.raw_headers = [
            (name.lower(), value)
            for name, value in response.headers.raw
            if name.decode("latin-1").lower() not in _HOP_BY_HOP
        ]
        if report:
            relay.headers["x-quaranturn-session"] = report.session
            relay.headers["x-quaranturn-findings"] = str(len(report.findings))
        return relay

    async def _send(self, request: Request, outgoing: httpx.Request) -> httpx.Response | None:
        """Wait for the upstream, but stop it when the client hangs up. Models are slow."""
        sending = asyncio.create_task(self.client.send(outgoing, stream=True))
        try:
            while not sending.done():
                await asyncio.wait({sending}, timeout=1)
                if not sending.done() and await request.is_disconnected():
                    return None
            return await sending
        finally:
            sending.cancel()

    async def _check_reply(
        self, path: str, payload: object, session: str, reply: bytearray
    ) -> None:
        def check() -> tuple[Finding, ...]:
            text = read_reply(bytes(reply))
            return self.guard.note_reply(path, payload, session, text) if text else ()

        try:
            findings = await asyncio.to_thread(check)
        except Exception:
            log.exception("reply could not be checked")
            return
        if findings:
            _announce(session, findings, len(findings))

    async def _read(self, request: Request) -> bytes:
        limit = self.settings.max_request_mb * 1024 * 1024
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise TooLarge
            chunks.append(chunk)
        return b"".join(chunks)

    def _url(self, request: Request) -> httpx.URL:
        """`/v1/models` or `/api/tags`, whether or not the upstream's address ends in `/v1`."""
        path = request.scope.get("raw_path") or request.scope["path"].encode()
        base = self.settings.upstream
        # "GET %2F@evil.example" must not turn our address into the user name for another host.
        target = "/" + path.split(b"?")[0].decode("latin-1").removeprefix("/")
        if target.startswith(("/v1/", "/api/")):
            base = base.removesuffix("/v1")
        query = request.scope["query_string"].decode("latin-1")
        return httpx.URL(base + target + (f"?{query}" if query else ""))

    def _request_headers(self, request: Request, path: str) -> list[tuple[str, str]]:
        dropped = _HOP_BY_HOP | {"host", "content-length", "expect"}
        if path in CHECKED_PATHS:
            dropped |= {"accept-encoding"}
        if self._is_listed(request.headers.get("origin", "")):
            dropped |= {"origin"}
        if self.settings.token or self.settings.api_key:
            # Our token is none of the upstream's business.
            dropped |= {"authorization", "x-api-key"}
        headers = [
            (name, value)
            for name, value in request.headers.items()
            if name not in dropped and not name.startswith("x-quaranturn-")
        ]
        if self.settings.api_key:
            headers.append(("authorization", f"Bearer {self.settings.api_key}"))
            if path.startswith("/v1/messages"):
                headers.append(("x-api-key", self.settings.api_key))
        return headers

    def _refuse(self, request: Request, *, check_token: bool = True) -> Response | None:
        """Keep out other websites the user has open: they can reach localhost, too."""
        s = self.settings
        host = _host_of(request.headers.get("host", ""))
        # DNS rebinding needs a name. An address in this header is always what the user typed.
        names = {name.lower() for name in (*s.allowed_hosts, s.host)}
        if not (is_local(host) or is_address(host) or host in names):
            return _error(403, f"host {host!r} is not allowed (setting: allowed_hosts)")
        origin = request.headers.get("origin", "")
        if origin and not (_is_own(origin) or self._is_listed(origin)):
            return _error(403, f"origin {origin!r} is not allowed (setting: allowed_origins)")
        # Images, scripts and frames come without an origin.
        if not origin and request.headers.get("sec-fetch-site") == "cross-site":
            return _error(403, "requests from other websites are not allowed")
        if s.token and check_token and request.method != "OPTIONS":
            given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            given = given or request.headers.get("x-api-key", "")
            if not hmac.compare_digest(given.encode(), s.token.encode()):
                return _error(401, "missing or wrong token")
        return None

    def _is_listed(self, origin: str) -> bool:
        patterns = self.settings.allowed_origins
        return bool(origin) and any(fnmatchcase(origin, p) for p in patterns)


def _announce(session: str, findings: Sequence[Finding], new: int) -> None:
    """Parts of a conversation only get into the log on request."""
    for f in findings:
        log.debug("%s %s: %r (%s)", f.id, f.verdict, f.text[:200], f.reason[:200])
    count = f"{new} new finding{'' if new == 1 else 's'}"
    log.info("session %s: %s, see: quaranturn show %s", session, count, session)


def _body_of(request: Request) -> AsyncIterator[bytes] | None:
    """The body of a request that is only passed on. It can be a whole model."""
    has_body = {"content-length", "transfer-encoding"} & set(request.headers.keys())
    return request.stream() if has_body else None


async def _relay(response: httpx.Response, copy: bytearray) -> AsyncIterator[bytes]:
    """Pass a response on as it arrives, and keep a copy of it unless it is very long."""
    size = 0
    try:
        async for chunk in response.aiter_raw():
            size += len(chunk)
            if size <= _LONGEST_REPLY:
                copy += chunk
            yield chunk
    except httpx.HTTPError as error:
        log.warning("upstream broke off: %s", error or type(error).__name__)
        raise
    finally:
        await response.aclose()


def _parse(body: bytes) -> object:
    try:
        return json.loads(body)
    except (ValueError, RecursionError):
        return None  # the upstream has a better error message for this


def _host_of(header: str) -> str:
    try:
        return (urlsplit(f"//{header}").hostname or "").lower()
    except ValueError:
        return ""


def _is_own(origin: str) -> bool:
    """A page served by this machine, or a desktop application."""
    scheme, _, rest = origin.partition("://")
    return scheme in _APP_SCHEMES or is_local(_host_of(rest))


def _error(status: int, message: str) -> JSONResponse:
    """Errors in the shape that OpenAI clients know how to print."""
    return JSONResponse(
        {"error": {"message": f"quaranturn: {message}", "type": "proxy_error"}}, status
    )

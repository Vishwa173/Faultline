"""The environment server: scenario episodes over HTTP, for an agent whose model runs elsewhere.

The server is reachable from the internet through a tunnel, so it trusts nothing the client
sends: every request needs the bearer token, every command is checked against the allowlist
again, every file read against the path policy, and only instances of the frozen splits can be
opened (test only when the server was started with ``allow_test``). Results and traces are
written to ``runs/<config>/`` exactly as the local harness writes them, so ``faultline judge``
and ``faultline report`` work on remote runs unchanged.
"""

import base64
import hmac
import json
import re
import shlex
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from faultline.bench.gen import Instance
from faultline.bench.harness import (
    RUNS_DIR,
    BenchConfig,
    Episode,
    SandboxFactory,
    _sandbox,
    _status,
    archive_stale,
    git_commit,
    instances,
    result_path,
    successes,
)
from faultline.executors import Executor
from faultline.gym.protocol import (
    EPISODE_ID,
    EpisodeStatus,
    FinishRequest,
    Health,
    OpenRequest,
    PathRequest,
    PlanRequest,
    PlanResponse,
    ReadResponse,
    RealpathResponse,
    RunRequest,
    RunResponse,
    TrialRef,
)
from faultline.safety.allowlist import UnsafeCommand, validate
from faultline.safety.paths import PathDenied, check_readable
from faultline.tools.read_file import MAX_FILE_BYTES
from faultline.tools.search_logs import args_from_argv

MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_COMMAND_TIMEOUT_S = 60.0
# Events the server writes itself; a client may not forge them into a trace.
_SERVER_EVENTS = {"scenario", "grade"}
_ACTIVE = {"starting", "ready", "grading"}


class Refused(Exception):
    """A request the server will not serve, with its HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def check_argv(argv: list[str]) -> None:
    """Raise ``UnsafeCommand`` unless a tool could have produced ``argv`` from allowed input.

    Every command the tools run is either a command line the allowlist accepts, or a
    ``search_logs`` journalctl invocation, whose pattern travels as one ``--grep=`` token.
    """
    if args_from_argv(argv) is not None:
        return
    if validate(shlex.join(argv)) != argv:
        raise UnsafeCommand("the argv does not match its own command line")


@dataclass
class _Live:
    episode_id: str
    key: tuple[str, str, int, int]  # config, template, seed, trial
    episode: Episode
    state: str = "starting"
    executor: Executor | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    last_used: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def status(self) -> EpisodeStatus:
        tracer = self.episode.tracer
        return EpisodeStatus(
            episode_id=self.episode_id,
            state=self.state,  # type: ignore[arg-type]
            run_id=tracer.run_id if tracer and self.state == "ready" else None,
            user_report=self.episode.inst.user_report if self.state == "ready" else None,
            error=self.error,
            result=self.result,
        )


class GymServer:
    """Episode bookkeeping, independent of HTTP so that it can be tested directly."""

    def __init__(
        self,
        runs_dir: Path = RUNS_DIR,
        *,
        allow_test: bool = False,
        max_episodes: int = 6,
        idle_timeout_s: float = 900.0,
        sandbox: SandboxFactory = _sandbox,
        commit: str | None = None,
        log: Callable[[str], None] = print,
    ):
        self.runs_dir = runs_dir
        self.allow_test = allow_test
        self.max_episodes = max_episodes
        self.idle_timeout_s = idle_timeout_s
        self.sandbox = sandbox
        self.commit = commit or git_commit()
        self.log = log
        self._episodes: dict[str, _Live] = {}
        self._lock = threading.Lock()
        self._instances: dict[str, dict[tuple[str, int], Instance]] = {}

    # Configs and plans

    def _check_config(self, cfg: BenchConfig) -> dict[tuple[str, int], Instance]:
        if cfg.split == "test" and not self.allow_test:
            raise Refused(403, "test-split configs need a server started with --allow-test")
        key = cfg.model_dump_json()
        if key not in self._instances:
            try:
                found = instances(cfg)
            except ValueError as e:  # TemplateError and SplitError are ValueErrors
                raise Refused(400, str(e)) from None
            self._instances[key] = {(i.template_id, i.seed): i for i in found}
        return self._instances[key]

    def _out_dir(self, cfg: BenchConfig) -> Path:
        return self.runs_dir / cfg.name

    def plan(self, req: PlanRequest) -> PlanResponse:
        if self.commit.endswith("-dirty") or req.git_commit != self.commit:
            raise Refused(
                409,
                f"commit mismatch: client {req.git_commit}, server {self.commit}. Both sides "
                "must run the same clean commit, or results could not be reproduced.",
            )
        cfg = req.config
        out = self._out_dir(cfg)
        todo, done = [], 0
        for inst in self._check_config(cfg).values():
            for t in range(cfg.trials):
                if _status(result_path(out, inst, t), inst) == "done":
                    done += 1
                else:
                    todo.append(TrialRef(template_id=inst.template_id, seed=inst.seed, trial=t))
        return PlanResponse(trials=todo, done=done, successes=successes(out))

    # Episodes

    def open(self, req: OpenRequest) -> EpisodeStatus:
        cfg, ref = req.config, req.trial
        inst = self._check_config(cfg).get((ref.template_id, ref.seed))
        if inst is None or not 0 <= ref.trial < cfg.trials:
            raise Refused(400, f"{ref.template_id} seed {ref.seed} trial {ref.trial} is not a "
                               f"trial of config {cfg.name}")  # fmt: skip
        key = (cfg.name, ref.template_id, ref.seed, ref.trial)
        with self._lock:
            if (live := self._episodes.get(req.episode_id)) is not None:
                return live.status()  # a retried request
            active = [e for e in self._episodes.values() if e.state in _ACTIVE]
            if any(e.key == key for e in active):
                raise Refused(409, f"trial {key} is already running")
            if len(active) >= self.max_episodes:
                raise Refused(429, f"{len(active)} episodes running; try again shortly")
            episode = Episode(cfg, inst, ref.trial, self._out_dir(cfg), self.sandbox)
            live = _Live(req.episode_id, key, episode)
            self._episodes[req.episode_id] = live
        threading.Thread(target=self._start, args=(live,), daemon=True).start()
        return live.status()

    def _start(self, live: _Live) -> None:
        ep = live.episode
        try:
            status = _status(ep.path, ep.inst)
            if status == "done":
                raise Refused(409, "this trial already has a result")
            if status == "stale":
                archive_stale(ep.path.parents[1], ep.inst, ep.trial)
            live.executor = ep.open()
            live.state = "ready"
        except Exception as e:
            live.error, live.state = f"{type(e).__name__}: {e}", "failed"
            ep.close()
            self.log(f"open failed {live.key}: {live.error}")
        live.last_used = time.monotonic()

    def _get(self, episode_id: str) -> _Live:
        live = self._episodes.get(episode_id)
        if live is None:
            raise Refused(404, "no such episode (finished, abandoned or timed out)")
        live.last_used = time.monotonic()
        return live

    def _ready(self, episode_id: str) -> tuple[_Live, Executor]:
        live = self._get(episode_id)
        if live.state != "ready" or live.executor is None:
            raise Refused(409, f"episode is {live.state}, not ready")
        return live, live.executor

    def status(self, episode_id: str) -> EpisodeStatus:
        return self._get(episode_id).status()

    def run(self, episode_id: str, req: RunRequest) -> RunResponse:
        _, executor = self._ready(episode_id)
        check_argv(req.argv)
        r = executor.run(req.argv, timeout=min(req.timeout, MAX_COMMAND_TIMEOUT_S))
        return RunResponse(
            stdout=r.stdout, stderr=r.stderr, returncode=r.returncode, timed_out=r.timed_out
        )

    def realpath(self, episode_id: str, req: PathRequest) -> RealpathResponse:
        _, executor = self._ready(episode_id)
        return RealpathResponse(path=executor.realpath(req.path))

    def read(self, episode_id: str, req: PathRequest) -> ReadResponse:
        _, executor = self._ready(episode_id)
        resolved = executor.realpath(req.path)
        check_readable(resolved)
        try:
            data = executor.read_bytes(resolved, min(req.max_bytes, MAX_FILE_BYTES + 1))
        except FileNotFoundError:
            return ReadResponse(error="not_found")
        except OSError as e:
            return ReadResponse(error="os_error", message=e.strerror or str(e))
        return ReadResponse(data_b64=base64.b64encode(data).decode())

    def finish(self, episode_id: str, req: FinishRequest) -> EpisodeStatus:
        live = self._get(episode_id)
        with live.lock:
            if live.state in ("grading", "done"):
                return live.status()  # a retried request
            if live.state != "ready":
                raise Refused(409, f"episode is {live.state}, not ready")
            live.state = "grading"
        threading.Thread(target=self._grade, args=(live, req), daemon=True).start()
        return live.status()

    def _grade(self, live: _Live, req: FinishRequest) -> None:
        ep = live.episode
        try:
            assert ep.tracer is not None
            for event in req.events:
                if event.get("event") not in _SERVER_EVENTS:
                    ep.tracer.record(event)
            result = ep.finish(req.outcome)
            live.result = result.model_dump(mode="json")
            live.state = "done"
            fix = "fixed" if result.fix.verified else "-"
            verdict = "PASS" if result.rules.passed else "fail"
            self.log(f"done {live.key}: {verdict}, {fix}, {result.stop_reason}, "
                     f"{result.steps} steps")  # fmt: skip
        except Exception as e:
            live.error, live.state = f"{type(e).__name__}: {e}", "failed"
            self.log(f"grading failed {live.key}: {live.error}")
        finally:
            ep.close()
            live.last_used = time.monotonic()

    def abort(self, episode_id: str) -> None:
        with self._lock:
            live = self._episodes.pop(episode_id, None)
        if live is not None and live.state in ("starting", "ready"):
            live.state = "failed"
            live.episode.close()
            self.log(f"abandoned {live.key}")

    def reap(self) -> None:
        """Close episodes nobody has touched for ``idle_timeout_s``: a client that died."""
        now = time.monotonic()
        stale = [
            eid
            for eid, live in list(self._episodes.items())
            if now - live.last_used > self.idle_timeout_s and live.state != "grading"
        ]
        for eid in stale:
            self.abort(eid)

    def close_all(self) -> None:
        for eid in list(self._episodes):
            self.abort(eid)

    def health(self) -> Health:
        active = sum(e.state in _ACTIVE for e in self._episodes.values())
        return Health(
            git_commit=self.commit,
            episodes=active,
            max_episodes=self.max_episodes,
            allow_test=self.allow_test,
        )


# HTTP

_EPISODE = rf"/episodes/(?P<id>{EPISODE_ID[1:-1]})"


def make_handler(gym: GymServer, token: str) -> type[BaseHTTPRequestHandler]:
    expected = f"Bearer {token}".encode()

    def route(method: str, path: str) -> tuple[Callable[..., Any], type[BaseModel] | None, str]:
        """(handler, request model, episode id) for a request, or raise Refused(404)."""
        table: list[tuple[str, str, Callable[..., Any], type[BaseModel] | None]] = [
            ("GET", "/health", lambda _id: gym.health(), None),
            ("POST", "/plan", lambda _id, req: gym.plan(req), PlanRequest),
            ("POST", "/episodes", lambda _id, req: gym.open(req), OpenRequest),
            ("GET", _EPISODE, gym.status, None),
            ("DELETE", _EPISODE, gym.abort, None),
            ("POST", _EPISODE + "/run", gym.run, RunRequest),
            ("POST", _EPISODE + "/realpath", gym.realpath, PathRequest),
            ("POST", _EPISODE + "/read", gym.read, PathRequest),
            ("POST", _EPISODE + "/finish", gym.finish, FinishRequest),
        ]
        for m, pattern, fn, model in table:
            if m == method and (match := re.fullmatch(pattern, path)):
                return fn, model, match.groupdict().get("id", "")
        raise Refused(404, f"no route {method} {path}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass  # the server logs episodes, not requests

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                if length > MAX_BODY_BYTES:
                    raise Refused(413, "request body too large")
                body = self.rfile.read(length) if length else b""
                if not hmac.compare_digest(
                    self.headers.get("Authorization", "").encode(), expected
                ):
                    raise Refused(401, "missing or wrong token")
                fn, model, episode_id = route(method, self.path)
                args: list[Any] = [episode_id]
                if model is not None:
                    args.append(model.model_validate_json(body or b"{}"))
                out = fn(*args)
                self._send(200, out.model_dump(mode="json") if isinstance(out, BaseModel) else {})
            except Refused as e:
                self._send(e.status, {"error": str(e)})
            except ValidationError as e:
                self._send(422, {"error": str(e)})
            except (UnsafeCommand, PathDenied) as e:
                self._send(403, {"error": f"{type(e).__name__}: {e}"})
            except Exception as e:  # report, keep serving
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    return Handler


def serve(gym: GymServer, token: str, host: str = "127.0.0.1", port: int = 8800) -> None:
    """Serve until interrupted; then remove every open sandbox."""
    httpd = ThreadingHTTPServer((host, port), make_handler(gym, token))
    httpd.daemon_threads = True
    stop = threading.Event()

    def reaper() -> None:
        while not stop.wait(30):
            gym.reap()

    threading.Thread(target=reaper, daemon=True).start()
    try:
        httpd.serve_forever()
    finally:
        stop.set()
        httpd.server_close()
        gym.close_all()

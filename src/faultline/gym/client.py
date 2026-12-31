"""The remote side of Faultline-Gym: the unchanged agent loop, acting through the server.

:class:`RemoteExecutor` implements the executor protocol over HTTP, so the agent, its tools and
their output pipeline (validation, redaction, truncation) are the same objects as in a local
run. :func:`run_remote` plays the harness's part: it asks the server for a config's unfinished
trials, runs them in parallel, and hands each run to the server to grade.
"""

import base64
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from faultline.agent import AgentConfig, run_agent
from faultline.bench.harness import (
    AgentOutcome,
    BackendFactory,
    BenchConfig,
    TemplateStop,
    TrialResult,
    _backend,
    collection_order,
    git_commit,
)
from faultline.executors import ExecResult, ExecutorError
from faultline.gym.protocol import (
    EpisodeStatus,
    PlanResponse,
    ReadResponse,
    TrialRef,
)
from faultline.tools import default_tools
from faultline.tracing import Tracer, read_trace

# Statuses worth retrying: the tunnel or the server is briefly unavailable, or busy.
_RETRY_STATUS = {429, 502, 503, 504, 520, 521, 522, 523, 524, 530}
OPEN_TIMEOUT_S = 600.0
FINISH_TIMEOUT_S = 900.0


class GymError(Exception):
    """The server refused a request or could not be reached."""


class GymClient:
    def __init__(
        self,
        url: str,
        token: str,
        retries: int = 6,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.http = httpx.Client(
            base_url=url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )
        self.retries = retries

    def request(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        """Send one request, retrying network failures and busy or unavailable servers.

        Retries are safe: every call either reads, or is made idempotent by a client-chosen
        episode ID."""
        delay = 1.0
        for attempt in range(self.retries + 1):
            try:
                resp = self.http.request(method, path, json=body)
            except httpx.TransportError as e:
                if attempt == self.retries:
                    raise GymError(f"{method} {path}: {e}") from None
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError:  # a truncated body (seen through the tunnel): retry
                        if attempt == self.retries:
                            raise GymError(f"{method} {path}: unreadable reply") from None
                elif resp.status_code not in _RETRY_STATUS or attempt == self.retries:
                    try:
                        detail = resp.json().get("error", resp.text)
                    except ValueError:
                        detail = resp.text[:300]
                    raise GymError(f"{method} {path}: HTTP {resp.status_code}: {detail}")
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise AssertionError("unreachable")

    def health(self) -> dict[str, Any]:
        return self.request("GET", "/health")

    def plan(self, cfg: BenchConfig, commit: str) -> PlanResponse:
        body = {"config": cfg.model_dump(mode="json"), "git_commit": commit}
        return PlanResponse.model_validate(self.request("POST", "/plan", body))

    def wait(self, episode_id: str, states: set[str], timeout: float) -> EpisodeStatus:
        """Poll an episode until it reaches one of ``states``, or fails."""
        deadline = time.monotonic() + timeout
        pause = 0.1
        while True:
            status = EpisodeStatus.model_validate(self.request("GET", f"/episodes/{episode_id}"))
            if status.state in states:
                return status
            if status.state == "failed":
                raise GymError(f"episode failed: {status.error}")
            if time.monotonic() > deadline:
                raise GymError(f"episode still {status.state} after {timeout:.0f}s")
            time.sleep(pause)
            pause = min(pause * 2, 2.0)

    def open(self, cfg: BenchConfig, ref: TrialRef) -> EpisodeStatus:
        episode_id = uuid.uuid4().hex
        body = {
            "episode_id": episode_id,
            "config": cfg.model_dump(mode="json"),
            "trial": ref.model_dump(),
        }
        self.request("POST", "/episodes", body)
        return self.wait(episode_id, {"ready"}, OPEN_TIMEOUT_S)

    def finish(
        self, episode_id: str, outcome: AgentOutcome, events: list[dict[str, Any]]
    ) -> TrialResult:
        body = {"outcome": outcome.model_dump(mode="json"), "events": events}
        self.request("POST", f"/episodes/{episode_id}/finish", body)
        status = self.wait(episode_id, {"done"}, FINISH_TIMEOUT_S)
        return TrialResult.model_validate(status.result)

    def abort(self, episode_id: str) -> None:
        try:
            self.request("DELETE", f"/episodes/{episode_id}")
        except GymError:
            pass  # the server reaps idle episodes anyway


class RemoteExecutor:
    """The executor protocol, served by an episode's sandbox on the environment server."""

    def __init__(self, client: GymClient, episode_id: str):
        self.client = client
        self.base = f"/episodes/{episode_id}"

    def run(self, argv: list[str], timeout: float) -> ExecResult:
        try:
            r = self.client.request("POST", f"{self.base}/run", {"argv": argv, "timeout": timeout})
        except GymError as e:
            raise ExecutorError(str(e)) from None
        return ExecResult(r["stdout"], r["stderr"], r["returncode"], r["timed_out"])

    def realpath(self, path: str) -> str:
        try:
            return self.client.request("POST", f"{self.base}/realpath", {"path": path})["path"]
        except GymError as e:
            raise ExecutorError(str(e)) from None

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        try:
            r = self.client.request(
                "POST", f"{self.base}/read", {"path": path, "max_bytes": max_bytes}
            )
        except GymError as e:
            raise ExecutorError(str(e)) from None
        read = ReadResponse.model_validate(r)
        if read.error == "not_found":
            raise FileNotFoundError(path)
        if read.error == "os_error":
            raise OSError(read.message)
        return base64.b64decode(read.data_b64 or "")


def run_remote_trial(
    client: GymClient,
    cfg: BenchConfig,
    ref: TrialRef,
    trace_dir: Path,
    backend: BackendFactory = _backend,
) -> TrialResult:
    """Open an episode on the server, run the agent here, and let the server grade it."""
    agent_cfg = AgentConfig(
        max_steps=cfg.max_steps, max_context_tokens=cfg.max_context_tokens, prompt_id=cfg.prompt
    )
    model = backend(cfg)
    status = client.open(cfg, ref)
    episode_id = status.episode_id
    try:
        assert status.user_report is not None and status.run_id is not None
        trace = trace_dir / ref.template_id / f"{ref.seed}-{ref.trial}.jsonl"
        trace.unlink(missing_ok=True)
        executor = RemoteExecutor(client, episode_id)
        with Tracer(trace, run_id=status.run_id) as tracer:
            t_agent = time.monotonic()
            run = run_agent(status.user_report, model, default_tools(), executor, agent_cfg, tracer)
        outcome = AgentOutcome.from_run(run, model.model, time.monotonic() - t_agent)
        return client.finish(episode_id, outcome, read_trace(trace))
    except BaseException:
        client.abort(episode_id)
        raise


def run_remote(
    cfg: BenchConfig,
    client: GymClient,
    trace_dir: Path,
    backend: BackendFactory = _backend,
    progress: Callable[[str], None] = print,
    limit: int | None = None,
    commit: str | None = None,
) -> tuple[list[TrialResult], list[str]]:
    """Run a config's unfinished trials through the server. Returns results and errors."""
    plan = client.plan(cfg, commit or git_commit())
    todo = plan.trials
    if cfg.stop_template_after is not None:
        keys = [(r.template_id, r.seed, r.trial) for r in todo]
        todo = [todo[i] for i in collection_order(keys)]
    if limit is not None:
        todo = todo[:limit]
    progress(f"{cfg.name}: {plan.done} trials already done, running {len(todo)}")
    results: list[TrialResult] = []
    errors: list[str] = []
    stop = TemplateStop(cfg.stop_template_after, plan.successes)

    def one(ref: TrialRef) -> TrialResult | None:
        if stop.blocked(ref.template_id):
            return None
        r = run_remote_trial(client, cfg, ref, trace_dir, backend)
        stop.record(r)
        return r

    with ThreadPoolExecutor(max_workers=cfg.parallel) as pool:
        futures = {pool.submit(one, ref): ref for ref in todo}
        for n, future in enumerate(as_completed(futures), 1):
            ref = futures[future]
            label = f"[{n}/{len(todo)}] {ref.template_id} seed {ref.seed} trial {ref.trial}"
            try:
                r = future.result()
            except Exception as e:  # an infrastructure failure, not an agent failure
                errors.append(f"{label}: {type(e).__name__}: {e}")
                progress(f"{label}: ERROR {type(e).__name__}: {e}")
                continue
            if r is None:
                progress(f"{label}: skipped ({cfg.stop_template_after} verified fixes reached)")
                continue
            results.append(r)
            fix = "fixed" if r.fix.verified else ("fix failed" if r.fix.attempted else "no fix")
            verdict = "PASS" if r.rules.passed else "fail"
            progress(f"{label}: {verdict}, {fix}, {r.stop_reason}, {r.steps} steps, "
                     f"{r.agent_s:.0f}s")  # fmt: skip
    return results, errors

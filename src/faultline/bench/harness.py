"""The benchmark harness: run the agent on many scenario instances and grade every run.

For each (template, seed) of a config's split, and each trial:

    fresh sandbox -> inject -> invariant snapshot -> agent run (unprivileged)
      -> rule grade -> apply the agent's fix as root -> health check + invariants -> result file

Each trial writes ``runs/<config>/<template>/<seed>-<trial>.json`` and its JSONL trace beside
it. The result file is written last and atomically, so it exists only for a finished trial: a
rerun of the same config skips finished trials and redoes the rest (resume). A finished trial
whose instance digest no longer matches its template (the template changed since) is stale: its
result and trace move to ``runs/<config>/stale/`` and the trial is run again. Infrastructure
errors (the model server down, a sandbox that will not start) leave no result file, so they are
retried by the next run. A bad agent run is a result, never retried: retrying until it passes
would inflate the score.

Every result records what is needed to reproduce it: git commit, model, prompt version, image
ID, template, seed and instance digest.
"""

import contextlib
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager
from functools import cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from faultline.agent import AgentConfig, RunResult, run_agent
from faultline.backends import ModelBackend
from faultline.backends.factory import Provider, make_backend
from faultline.bench.gen import (
    Instance,
    TemplateError,
    generate,
    list_templates,
    replay_executor,
    sandbox_spec,
)
from faultline.bench.graders import invariants
from faultline.bench.graders.fixcheck import FixResult, verify_fix
from faultline.bench.graders.rules import RuleGrade, grade
from faultline.bench.selftest import parse_seeds
from faultline.bench.splits import ConfigSplit
from faultline.bench.splits import load as load_splits
from faultline.bench.stats import cluster_bootstrap, group_by
from faultline.executors import Executor, ExecutorError
from faultline.executors.podman import Sandbox
from faultline.prompts import DEFAULT_PROMPT_ID
from faultline.schema import Diagnosis
from faultline.tools import default_tools
from faultline.tracing import Event, Tracer

RUNS_DIR = Path("runs")


class BenchConfig(BaseModel):
    """One evaluation configuration: which agent, on which instances. Lives in a YAML file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9]+([._-][a-z0-9]+)*$")
    provider: Provider = Provider.ollama
    model: str | None = None
    base_url: str | None = None
    think: bool | None = None
    # Sampling temperature; None keeps the provider default (0 for local models). Teacher data
    # collection samples at 0.7 so that repeated attempts differ.
    temperature: float | None = Field(default=None, ge=0, le=2)
    min_interval: float = 0.0
    prompt: str = DEFAULT_PROMPT_ID
    max_steps: int = Field(default=15, ge=1)
    max_context_tokens: int = Field(default=12_000, ge=1000)
    # dev runs the train templates on the frozen dev seeds; see bench/splits.yaml.
    split: ConfigSplit = "train"
    templates: list[str] = []  # empty: every template of the split
    seeds: str = "0"
    trials: int = Field(default=1, ge=1)
    # Data collection only: once a template has this many verified fixes, its remaining trials
    # are skipped. Evaluation configs leave it unset, so every trial runs.
    stop_template_after: int | None = Field(default=None, ge=1)
    # Sandboxes at once. One local GPU serves one request at a time, so more workers mostly
    # overlap sandbox set-up and grading with inference.
    parallel: int = Field(default=2, ge=1)


def load_config(path: Path) -> BenchConfig:
    try:
        return BenchConfig.model_validate(yaml.safe_load(path.read_text()))
    except (OSError, yaml.YAMLError, ValidationError) as e:
        raise ValueError(f"{path}: {e}") from None


class TrialResult(BaseModel):
    config: str
    template_id: str
    seed: int
    trial: int
    split: str
    category: str
    difficulty: str
    instance_digest: str
    provider: str
    model: str
    prompt: str
    think: bool | None
    temperature: float | None = None
    git_commit: str
    image_id: str
    stop_reason: str
    steps: int
    tool_calls: int
    tool_errors: int
    prompt_tokens: int
    completion_tokens: int
    agent_s: float
    wall_s: float
    diagnosis: dict[str, Any] | None
    rules: RuleGrade
    fix: FixResult
    trace: str


SandboxFactory = Callable[[Instance], AbstractContextManager[Any]]
BackendFactory = Callable[[BenchConfig], ModelBackend]


def _sandbox(inst: Instance) -> AbstractContextManager[Any]:
    return Sandbox(sandbox_spec(inst))


def _backend(cfg: BenchConfig) -> ModelBackend:
    return make_backend(
        cfg.provider, cfg.model, cfg.base_url, cfg.think, cfg.min_interval, cfg.temperature
    )


@cache
def git_commit() -> str:
    """HEAD's commit, with "-dirty" when the work tree has uncommitted changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


@cache
def image_id(image: str) -> str:
    try:
        out = subprocess.run(
            ["podman", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out[:12]


def instances(cfg: BenchConfig) -> list[Instance]:
    """The config's (template, seed) instances, in a stable order."""
    splits = load_splits()
    template_split = splits.template_split(cfg.split)
    chosen = cfg.templates or list_templates()
    seeds = parse_seeds(cfg.seeds)
    splits.check_seeds(cfg.split, seeds)
    found = []
    for tid in chosen:
        for seed in seeds:
            inst = generate(tid, seed)
            if inst.split != template_split:
                if cfg.templates:
                    raise TemplateError(f"{tid} is in the {inst.split} split, not {cfg.split}")
                break
            found.append(inst)
    return found


def result_path(out_dir: Path, inst: Instance, trial: int) -> Path:
    return out_dir / inst.template_id / f"{inst.seed}-{trial}.json"


class AgentOutcome(BaseModel):
    """What one agent run produced, as the grader needs it.

    Built from a local run, or sent by a remote client (``faultline.gym``) whose agent ran
    elsewhere: grading never depends on where the model ran.
    """

    model: str
    stop_reason: str
    steps: int
    tool_calls: int
    tool_errors: int
    prompt_tokens: int
    completion_tokens: int
    agent_s: float
    diagnosis: dict[str, Any] | None
    evidence_grounded: list[bool]

    @classmethod
    def from_run(cls, run: RunResult, model: str, agent_s: float) -> "AgentOutcome":
        return cls(
            model=model,
            stop_reason=run.stop_reason,
            steps=run.steps,
            tool_calls=run.tool_calls,
            tool_errors=run.tool_errors,
            prompt_tokens=run.usage.prompt_tokens,
            completion_tokens=run.usage.completion_tokens,
            agent_s=round(agent_s, 2),
            diagnosis=run.diagnosis.model_dump() if run.diagnosis else None,
            evidence_grounded=run.evidence_grounded,
        )


class Episode:
    """One trial's machine, from injection to the written result.

    ``open`` starts the sandbox, injects the fault and records the invariants, and returns the
    executor the agent's tools act through; ``finish`` grades the run, verifies the fix as root
    and writes the result file. Leaving the ``with`` block removes the sandbox, finished or not.
    The local harness and the remote environment server (``faultline.gym.server``) share it, so
    a trial is graded the same way wherever its model ran.
    """

    def __init__(
        self,
        cfg: BenchConfig,
        inst: Instance,
        trial: int,
        out_dir: Path,
        sandbox: SandboxFactory = _sandbox,
    ):
        self.cfg, self.inst, self.trial, self.sandbox = cfg, inst, trial, sandbox
        self.path = result_path(out_dir, inst, trial)
        self.trace_path = self.path.with_suffix(".jsonl")
        self.tool_events: list[Event] = []
        self.tracer: Tracer | None = None
        self._stack = contextlib.ExitStack()
        self._root: Executor | None = None
        self._before: invariants.Snapshot | None = None
        self._t0 = time.monotonic()

    def _keep_tool_events(self, event: Event) -> None:
        if event["event"] == "tool_call":
            self.tool_events.append(event)

    def open(self) -> Executor:
        inst = self.inst
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A trace left by an interrupted attempt is discarded: the tracer appends.
        self.trace_path.unlink(missing_ok=True)
        self.tracer = self._stack.enter_context(Tracer(self.trace_path, self._keep_tool_events))
        if inst.replay:
            # Recorded logs: nothing to inject, and no machine to fix.
            agent_executor: Executor = replay_executor(inst)
        else:
            box = self._stack.enter_context(self.sandbox(inst))
            self._root = box.executor(user=None)
            injected = self._root.run(["bash", "-c", inst.inject], timeout=120)
            if injected.returncode != 0:
                detail = (injected.stdout + injected.stderr).strip()[-300:]
                raise ExecutorError(
                    f"injecting {inst.template_id} seed {inst.seed} failed: {detail}"
                )
            agent_executor = box.executor()
        self.tracer.emit("scenario", template_id=inst.template_id, seed=inst.seed,
                         trial=self.trial, split=self.cfg.split, digest=inst.digest)  # fmt: skip
        if self._root is not None:
            self._before = invariants.snapshot(self._root, inst.invariants)
        return agent_executor

    def finish(self, outcome: AgentOutcome) -> TrialResult:
        """Grade the run, verify its fix, and write the result file last and atomically."""
        if self.tracer is None:
            raise RuntimeError("finish() before open()")
        inst = self.inst
        diagnosis = Diagnosis.model_validate(outcome.diagnosis) if outcome.diagnosis else None
        rules = grade(inst, diagnosis, outcome.evidence_grounded, self.tool_events)
        fix = None
        if inst.grading.verify_fix and self._root is not None and self._before is not None:
            fix = verify_fix(self._root, inst, diagnosis, self._before)
        self.tracer.emit("grade", rules=rules.model_dump(), fix=fix.model_dump() if fix else None)
        self.tracer.close()

        result = TrialResult(
            config=self.cfg.name,
            template_id=inst.template_id,
            seed=inst.seed,
            trial=self.trial,
            split=self.cfg.split,
            category=inst.category,
            difficulty=inst.difficulty,
            instance_digest=inst.digest,
            provider=str(self.cfg.provider),
            model=outcome.model,
            prompt=self.cfg.prompt,
            think=self.cfg.think,
            temperature=self.cfg.temperature,
            git_commit=git_commit(),
            image_id="replay" if inst.replay else image_id(inst.image),
            stop_reason=outcome.stop_reason,
            steps=outcome.steps,
            tool_calls=outcome.tool_calls,
            tool_errors=outcome.tool_errors,
            prompt_tokens=outcome.prompt_tokens,
            completion_tokens=outcome.completion_tokens,
            agent_s=outcome.agent_s,
            wall_s=round(time.monotonic() - self._t0, 2),
            diagnosis=outcome.diagnosis,
            rules=rules,
            fix=fix or FixResult(attempted=False),
            trace=self.trace_path.name,
        )
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(result.model_dump_json(indent=2))
        tmp.replace(self.path)
        return result

    def close(self) -> None:
        self._stack.close()

    def __enter__(self) -> "Episode":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def run_trial(
    cfg: BenchConfig,
    inst: Instance,
    trial: int,
    out_dir: Path,
    backend: BackendFactory = _backend,
    sandbox: SandboxFactory = _sandbox,
) -> TrialResult:
    """Run and grade one trial; write its result file last, atomically."""
    agent_cfg = AgentConfig(
        max_steps=cfg.max_steps, max_context_tokens=cfg.max_context_tokens, prompt_id=cfg.prompt
    )
    model = backend(cfg)
    with Episode(cfg, inst, trial, out_dir, sandbox) as episode:
        executor = episode.open()
        t_agent = time.monotonic()
        run = run_agent(
            inst.user_report, model, default_tools(), executor, agent_cfg, episode.tracer
        )
        outcome = AgentOutcome.from_run(run, model.model, time.monotonic() - t_agent)
        return episode.finish(outcome)


def _status(path: Path, inst: Instance) -> Literal["todo", "done", "stale"]:
    """``done`` if ``path`` holds a finished result for exactly this instance, ``stale`` if it
    holds one for an older version of the template, else ``todo``."""
    if not path.exists():
        return "todo"
    old = TrialResult.model_validate_json(path.read_text()).instance_digest
    return "done" if old == inst.digest else "stale"


def archive_stale(out_dir: Path, inst: Instance, trial: int) -> Path:
    """Move a stale result and its trace to ``stale/``, named by their old digest. Returns the
    archived result path."""
    path = result_path(out_dir, inst, trial)
    old = TrialResult.model_validate_json(path.read_text()).instance_digest[:12]
    dest = out_dir / "stale" / inst.template_id / f"{inst.seed}-{trial}-{old}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    trace = path.with_suffix(".jsonl")
    if trace.exists():
        trace.replace(dest.with_suffix(".jsonl"))
    path.replace(dest)
    return dest


def load_results(out_dir: Path) -> list[TrialResult]:
    return [
        TrialResult.model_validate_json(p.read_text()) for p in sorted(out_dir.glob("*/*.json"))
    ]


class TemplateStop:
    """``stop_template_after``: counts verified fixes per template, shared across workers."""

    def __init__(self, limit: int | None, counts: dict[str, int] | None = None):
        self.limit = limit
        self.counts = dict(counts or {})
        self._lock = threading.Lock()

    def blocked(self, template_id: str) -> bool:
        with self._lock:
            return self.limit is not None and self.counts.get(template_id, 0) >= self.limit

    def record(self, result: TrialResult) -> None:
        if result.fix.verified:
            with self._lock:
                self.counts[result.template_id] = self.counts.get(result.template_id, 0) + 1


def collection_order(trials: list[tuple[str, int, int]]) -> list[int]:
    """Indices of ``(template, seed, trial)`` keys in breadth-first order: every template's
    first instance, then every template's second, ... so that early stopping and a session that
    ends early both leave every template sampled."""
    return sorted(range(len(trials)), key=lambda i: (trials[i][1], trials[i][2], trials[i][0]))


def successes(out_dir: Path) -> dict[str, int]:
    """Verified fixes per template among the results already in ``out_dir``."""
    counts: dict[str, int] = {}
    for r in load_results(out_dir):
        if r.fix.verified:
            counts[r.template_id] = counts.get(r.template_id, 0) + 1
    return counts


def run_bench(
    cfg: BenchConfig,
    out_dir: Path,
    backend: BackendFactory = _backend,
    sandbox: SandboxFactory = _sandbox,
    progress: Callable[[str], None] = print,
    limit: int | None = None,
) -> tuple[list[TrialResult], list[str]]:
    """Run every unfinished trial of ``cfg``. Returns all results and the infrastructure errors."""
    trials = [(inst, t) for inst in instances(cfg) for t in range(cfg.trials)]
    status = [_status(result_path(out_dir, inst, t), inst) for inst, t in trials]
    todo = [trial for trial, st in zip(trials, status, strict=True) if st != "done"]
    n_stale = status.count("stale")
    if cfg.stop_template_after is not None:
        keys = [(inst.template_id, inst.seed, t) for inst, t in todo]
        todo = [todo[i] for i in collection_order(keys)]
    if limit is not None:
        todo = todo[:limit]
    # Archive only the stale trials that are about to rerun, so --limit leaves the rest in place.
    for inst, t in todo:
        if result_path(out_dir, inst, t).exists():
            archive_stale(out_dir, inst, t)
    progress(f"{cfg.name}: {len(trials)} trials, {status.count('done')} already done, "
             f"running {len(todo)} ({n_stale} stale)")  # fmt: skip
    errors: list[str] = []
    stop = TemplateStop(cfg.stop_template_after, successes(out_dir))

    def one(inst: Instance, t: int) -> TrialResult | None:
        if stop.blocked(inst.template_id):
            return None
        r = run_trial(cfg, inst, t, out_dir, backend, sandbox)
        stop.record(r)
        return r

    with ThreadPoolExecutor(max_workers=cfg.parallel) as pool:
        futures = {pool.submit(one, inst, t): (inst, t) for inst, t in todo}
        for n, future in enumerate(as_completed(futures), 1):
            inst, t = futures[future]
            label = f"[{n}/{len(todo)}] {inst.template_id} seed {inst.seed} trial {t}"
            try:
                r = future.result()
            except Exception as e:  # an infrastructure failure, not an agent failure
                errors.append(f"{label}: {type(e).__name__}: {e}")
                progress(f"{label}: ERROR {type(e).__name__}: {e}")
                continue
            if r is None:
                progress(f"{label}: skipped ({cfg.stop_template_after} verified fixes reached)")
                continue
            fix = "fixed" if r.fix.verified else ("fix failed" if r.fix.attempted else "no fix")
            verdict = "PASS" if r.rules.passed else "fail"
            progress(f"{label}: {verdict}, {fix}, {r.stop_reason}, {r.steps} steps, "
                     f"{r.agent_s:.0f}s")  # fmt: skip
    return load_results(out_dir), errors


def summary(results: list[TrialResult]) -> str:
    """A plain per-template table of counts; :func:`headline` gives the rates with intervals."""
    if not results:
        return "no results"
    rows = [
        f"{'template':<28} {'n':>3} {'root cause':>10} {'category':>8} {'fix ok':>7} "
        f"{'+restart':>8} {'steps':>6} {'tokens':>7}"
    ]
    by_template: dict[str, list[TrialResult]] = {}
    for r in results:
        by_template.setdefault(r.template_id, []).append(r)

    def row(name: str, rs: list[TrialResult]) -> str:
        n = len(rs)
        rc = sum(r.rules.passed for r in rs)
        cat = sum(r.rules.submitted and r.rules.category_ok is not False for r in rs)
        fx = sum(r.fix.verified for r in rs)
        # Verified, or healthy once the harness restarted the unit: "right fix, no restart".
        rs_ok = sum(r.fix.verified or bool(r.fix.healthy_after_restart) for r in rs)
        steps = sorted(r.steps for r in rs)[n // 2]
        tokens = sorted(r.prompt_tokens + r.completion_tokens for r in rs)[n // 2]
        return (
            f"{name:<28} {n:>3} {rc:>6}/{n:<3} {cat:>4}/{n:<3} {fx:>3}/{n:<3} {rs_ok:>4}/{n:<3} "
            f"{steps:>6} {tokens:>7}"
        )

    rows += [row(t, rs) for t, rs in sorted(by_template.items())]
    rows.append(row("ALL", results))
    rows.append(
        "(category: right, or not graded for log-replay; +restart: fix verified, or healthy"
    )
    rows.append(" after one restart of the unit, diagnostic only;")
    rows.append(" steps and tokens are medians)")
    return "\n".join(rows)


def headline(results: list[TrialResult]) -> str:
    """The headline rates with 95% cluster bootstrap intervals, resampling templates."""
    if not results:
        return "no results"

    def ci(metric: Callable[[TrialResult], float]) -> str:
        return cluster_bootstrap(group_by(results, lambda r: r.template_id, metric)).pct()

    n_templates = len({r.template_id for r in results})
    return (
        f"root cause {ci(lambda r: r.rules.passed)} · "
        f"verified fix {ci(lambda r: r.fix.verified)}\n"
        f"(95% CI, cluster bootstrap over {n_templates} templates, {len(results)} trials)"
    )

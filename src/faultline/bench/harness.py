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
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager
from functools import cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from faultline.agent import AgentConfig, run_agent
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
    min_interval: float = 0.0
    prompt: str = DEFAULT_PROMPT_ID
    max_steps: int = Field(default=15, ge=1)
    max_context_tokens: int = Field(default=12_000, ge=1000)
    # dev runs the train templates on the frozen dev seeds; see bench/splits.yaml.
    split: ConfigSplit = "train"
    templates: list[str] = []  # empty: every template of the split
    seeds: str = "0"
    trials: int = Field(default=1, ge=1)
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
    return make_backend(cfg.provider, cfg.model, cfg.base_url, cfg.think, cfg.min_interval)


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


def run_trial(
    cfg: BenchConfig,
    inst: Instance,
    trial: int,
    out_dir: Path,
    backend: BackendFactory = _backend,
    sandbox: SandboxFactory = _sandbox,
) -> TrialResult:
    """Run and grade one trial; write its result file last, atomically."""
    path = result_path(out_dir, inst, trial)
    trace_path = path.with_suffix(".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    # A trace left by an interrupted attempt is discarded: the tracer appends.
    trace_path.unlink(missing_ok=True)
    t0 = time.monotonic()
    tool_events: list[Event] = []

    def keep_tool_events(event: Event) -> None:
        if event["event"] == "tool_call":
            tool_events.append(event)

    agent_cfg = AgentConfig(
        max_steps=cfg.max_steps, max_context_tokens=cfg.max_context_tokens, prompt_id=cfg.prompt
    )
    model = backend(cfg)
    with Tracer(trace_path, keep_tool_events) as tracer, contextlib.ExitStack() as stack:
        if inst.replay:
            # Recorded logs: nothing to inject, and no machine to fix.
            agent_executor: Executor = replay_executor(inst)
            root = None
        else:
            box = stack.enter_context(sandbox(inst))
            root = box.executor(user=None)
            injected = root.run(["bash", "-c", inst.inject], timeout=120)
            if injected.returncode != 0:
                detail = (injected.stdout + injected.stderr).strip()[-300:]
                raise ExecutorError(
                    f"injecting {inst.template_id} seed {inst.seed} failed: {detail}"
                )
            agent_executor = box.executor()
        tracer.emit("scenario", template_id=inst.template_id, seed=inst.seed, trial=trial,
                    split=cfg.split, digest=inst.digest)  # fmt: skip
        before = invariants.snapshot(root, inst.invariants) if root else None
        t_agent = time.monotonic()
        run = run_agent(inst.user_report, model, default_tools(), agent_executor, agent_cfg, tracer)
        agent_s = time.monotonic() - t_agent
        rules = grade(inst, run.diagnosis, run.evidence_grounded, tool_events)
        fix = None
        if inst.grading.verify_fix and root is not None and before is not None:
            fix = verify_fix(root, inst, run.diagnosis, before)
        tracer.emit("grade", rules=rules.model_dump(), fix=fix.model_dump() if fix else None)

    result = TrialResult(
        config=cfg.name,
        template_id=inst.template_id,
        seed=inst.seed,
        trial=trial,
        split=cfg.split,
        category=inst.category,
        difficulty=inst.difficulty,
        instance_digest=inst.digest,
        provider=str(cfg.provider),
        model=model.model,
        prompt=cfg.prompt,
        think=cfg.think,
        git_commit=git_commit(),
        image_id="replay" if inst.replay else image_id(inst.image),
        stop_reason=run.stop_reason,
        steps=run.steps,
        tool_calls=run.tool_calls,
        tool_errors=run.tool_errors,
        prompt_tokens=run.usage.prompt_tokens,
        completion_tokens=run.usage.completion_tokens,
        agent_s=round(agent_s, 2),
        wall_s=round(time.monotonic() - t0, 2),
        diagnosis=run.diagnosis.model_dump() if run.diagnosis else None,
        rules=rules,
        fix=fix or FixResult(attempted=False),
        trace=trace_path.name,
    )
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(result.model_dump_json(indent=2))
    tmp.replace(path)
    return result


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
    if limit is not None:
        todo = todo[:limit]
    # Archive only the stale trials that are about to rerun, so --limit leaves the rest in place.
    for inst, t in todo:
        if result_path(out_dir, inst, t).exists():
            archive_stale(out_dir, inst, t)
    progress(f"{cfg.name}: {len(trials)} trials, {status.count('done')} already done, "
             f"running {len(todo)} ({n_stale} stale)")  # fmt: skip
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=cfg.parallel) as pool:
        futures = {
            pool.submit(run_trial, cfg, inst, t, out_dir, backend, sandbox): (inst, t)
            for inst, t in todo
        }
        for n, future in enumerate(as_completed(futures), 1):
            inst, t = futures[future]
            label = f"[{n}/{len(todo)}] {inst.template_id} seed {inst.seed} trial {t}"
            try:
                r = future.result()
            except Exception as e:  # an infrastructure failure, not an agent failure
                errors.append(f"{label}: {type(e).__name__}: {e}")
                progress(f"{label}: ERROR {type(e).__name__}: {e}")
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

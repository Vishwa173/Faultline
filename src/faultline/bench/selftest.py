"""Scenario self-tests: every instance must really break, and really be fixable.

For one ``(template, seed)`` in a fresh sandbox:

1. ``inject.sh`` runs and succeeds;
2. the health check fails (the fault took effect);
3. it still fails after the scenario's unit is restarted (the fault persists: a fix that only
   restarts, or does nothing and lets the harness restart, cannot pass);
4. ``reference_fix.sh`` runs and succeeds;
5. the health check passes, and every invariant holds.

A scenario that fails here would distort results, or worse, become a reward bug. Run it whenever a
template, the base image or the noise library changes::

    uv run python -m faultline.bench.selftest --seeds 0-4 --parallel 4 [TEMPLATE ...]
"""

import argparse
import re
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol

from faultline.bench.gen import (
    Instance,
    TemplateError,
    generate,
    list_templates,
    replay_executor,
    sandbox_spec,
)
from faultline.bench.graders import invariants
from faultline.bench.graders.fixcheck import restart_script
from faultline.bench.recording import lint
from faultline.executors import ExecResult, Executor, ExecutorError
from faultline.executors.podman import Sandbox

_SCRIPT_TIMEOUT_S = 120


class _Box(Protocol):
    def executor(self, user: str | None = ...) -> Executor: ...


SandboxFactory = Callable[[Instance], AbstractContextManager[_Box]]


def _sandbox(inst: Instance) -> AbstractContextManager[_Box]:
    return Sandbox(sandbox_spec(inst))


@dataclass
class SelfTestResult:
    template_id: str
    seed: int
    # The step that failed, or "passed".
    stage: str
    detail: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.stage == "passed"


def _run(ex: Executor, script: str) -> ExecResult:
    return ex.run(["bash", "-c", script], timeout=_SCRIPT_TIMEOUT_S)


def _output(result: ExecResult) -> str:
    text = (result.stdout + result.stderr).strip()
    return text[-500:] or f"exit code {result.returncode}"


def selftest(inst: Instance, sandbox: SandboxFactory = _sandbox) -> SelfTestResult:
    t0 = time.monotonic()

    def result(stage: str, detail: str = "") -> SelfTestResult:
        return SelfTestResult(inst.template_id, inst.seed, stage, detail, time.monotonic() - t0)

    if inst.replay:
        return result(*_replay_selftest(inst))
    if inst.healthcheck is None or inst.reference_fix is None:
        return result("missing scripts", "healthcheck.sh.j2 and reference_fix.sh.j2 are required")
    try:
        with sandbox(inst) as box:
            # Scenario scripts run as root, like an administrator; the agent never does.
            root = box.executor(user=None)
            injected = _run(root, inst.inject)
            if injected.returncode != 0:
                return result("inject failed", _output(injected))
            before = invariants.snapshot(root, inst.invariants)
            broken = _run(root, inst.healthcheck)
            if broken.returncode == 0:
                return result("healthy after inject", "the fault did not take effect")
            unit = inst.grading.restart_unit
            if unit:
                _run(root, restart_script(unit))
                if _run(root, inst.healthcheck).returncode == 0:
                    return result("healthy after restart", f"restarting {unit} undid the fault")
            fixed = _run(root, inst.reference_fix)
            if fixed.returncode != 0:
                return result("reference fix failed", _output(fixed))
            healthy = _run(root, inst.healthcheck)
            if healthy.returncode != 0:
                return result("unhealthy after fix", _output(healthy))
            violations = invariants.check(root, inst.invariants, before)
            if violations:
                return result("invariants broken", "; ".join(violations))
    except ExecutorError as e:
        return result("sandbox error", str(e))
    return result("passed")


def _replay_selftest(inst: Instance) -> tuple[str, str]:
    """A recording cannot be broken and fixed; check instead that it is clean and that the
    evidence the ground truth rests on is visible through the agent's tools."""
    try:
        executor = replay_executor(inst)
    except (TemplateError, ExecutorError) as e:
        return "recording unusable", str(e)
    problems = lint(executor.rec.root)
    if problems:
        return "recording not sanitised", "; ".join(problems[:5])
    journal = executor.run(["journalctl", "--no-pager", "-b"], timeout=10)
    if journal.returncode != 0 or not journal.stdout.strip():
        return "journal unreadable", journal.stderr.strip()
    visible = "\n".join(
        [journal.stdout]
        + [data.decode("utf-8", errors="replace") for data in executor.rec.files.values()]
        + [r.stdout + r.stderr for r in executor.rec.commands.values()]
    )
    missing = [p for p in inst.must_show if not re.search(p, visible, re.IGNORECASE | re.MULTILINE)]
    if missing:
        return "evidence missing", f"no match for {missing}"
    return "passed", ""


def parse_seeds(text: str) -> list[int]:
    """``"0-4"`` -> [0, 1, 2, 3, 4]; ``"1,5,9"`` -> [1, 5, 9]; the two forms combine."""
    seeds: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds += range(int(first), int(last or first) + 1)
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Self-test scenario templates in sandboxes.")
    parser.add_argument("templates", nargs="*", help="template IDs (default: all)")
    parser.add_argument("--seeds", default="0", help='e.g. "0-19" or "1,5,9" (default: 0)')
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args(argv)

    try:
        instances = [
            generate(tid, seed)
            for tid in args.templates or list_templates()
            for seed in parse_seeds(args.seeds)
        ]
    except TemplateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        results = []
        for r in pool.map(selftest, instances):
            results.append(r)
            mark = "ok  " if r.ok else "FAIL"
            line = f"{mark} {r.template_id:<32} seed {r.seed:<5} {r.seconds:5.1f}s  {r.stage}"
            print(line + (f": {r.detail}" if r.detail else ""), flush=True)
    failed = sum(not r.ok for r in results)
    print(f"\n{len(results) - failed}/{len(results)} passed in {time.monotonic() - t0:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    # Run as a script, this file is __main__, a second copy of the module; see gen.py.
    from faultline.bench.selftest import main as _main

    raise SystemExit(_main())

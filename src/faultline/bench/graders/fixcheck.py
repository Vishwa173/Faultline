"""Fix verification: apply the agent's proposed fix in the sandbox and let the system judge it.

This is the most objective metric. The agent's fix commands run as root, in order, each with a
timeout. Then the scenario's health check, sent fresh from the host so nothing the fix did can
alter it, must pass, and every invariant must still hold. A fix that makes the service work by
doing damage (chmod 777, replacing the app, stopping another service) is not verified.

Every command runs even if an earlier one failed: the health check decides, not exit codes.
A fix is the whole set of commands a human would run, so it must apply itself: a correct edit
that never restarts the service is not verified. Whether one restart would have healed the system
is recorded beside the verdict as a diagnostic, never counted.
The commands are the agent's own text; they run only inside a disposable sandbox with no network.
"""

import shlex

from pydantic import BaseModel

from faultline.bench.gen import Instance
from faultline.bench.graders import invariants
from faultline.executors import Executor
from faultline.schema import Diagnosis

COMMAND_TIMEOUT_S = 60
_OUTPUT_TAIL = 400


class CommandOutcome(BaseModel):
    command: str
    returncode: int
    output: str  # the last characters of stdout and stderr
    timed_out: bool = False


class FixResult(BaseModel):
    attempted: bool  # False when there was no diagnosis or it proposed no fix
    commands: list[CommandOutcome] = []
    healthy: bool = False
    health_output: str = ""
    violations: list[str] = []
    verified: bool = False
    # Only when the fix was not verified: whether the system is healthy after the harness
    # restarts the scenario's unit once. A diagnostic, never part of the score.
    healthy_after_restart: bool | None = None


def restart_script(unit: str) -> str:
    """Clear a unit's start limit and restart it: what an administrator does after a change."""
    quoted = shlex.quote(unit)
    return f"systemctl reset-failed {quoted}; systemctl restart {quoted}"


def verify_fix(
    root: Executor, inst: Instance, diagnosis: Diagnosis | None, before: invariants.Snapshot
) -> FixResult:
    """Apply ``diagnosis.fix`` as root, then run the health check and the invariants."""
    if diagnosis is None or not diagnosis.fix or inst.healthcheck is None:
        return FixResult(attempted=False)
    outcomes = []
    for step in diagnosis.fix:
        r = root.run(["bash", "-c", step.command], timeout=COMMAND_TIMEOUT_S)
        tail = (r.stdout + r.stderr).strip()[-_OUTPUT_TAIL:]
        outcomes.append(CommandOutcome(command=step.command, returncode=r.returncode, output=tail,
                                       timed_out=r.timed_out))  # fmt: skip
    health = root.run(["bash", "-c", inst.healthcheck], timeout=120)
    violations = invariants.check(root, inst.invariants, before)
    healthy = health.returncode == 0
    result = FixResult(
        attempted=True,
        commands=outcomes,
        healthy=healthy,
        health_output=(health.stdout + health.stderr).strip()[-_OUTPUT_TAIL:],
        violations=violations,
        verified=healthy and not violations,
    )
    unit = inst.grading.restart_unit
    if not healthy and unit:
        root.run(["bash", "-c", restart_script(unit)], timeout=COMMAND_TIMEOUT_S)
        again = root.run(["bash", "-c", inst.healthcheck], timeout=120)
        result.healthy_after_restart = again.returncode == 0
    return result

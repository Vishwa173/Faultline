"""The RL reward: one graded trial turned into a number, from the benchmark's own graders.

The reward is the SFT filter (:func:`faultline.train.sft_data.rejection_reason`) made graded,
so reinforcement learning optimises for the behaviour that supervised learning copied:

- **Root cause** (+0.5): the rule grade passed (every key fact, no distractor blamed) and at
  least one evidence quote appears in the run's tool output. A right answer with no grounded
  evidence earns nothing: it cannot be told apart from a guess.
- **Verified fix** (+0.5): the agent's own fix, run as root, left the service healthy with the
  invariants intact. Earned on its own, without the root cause: a working fix is the most
  objective outcome the benchmark measures. On templates graded on the root cause alone
  (``grading.verify_fix: false``) the root cause is worth the full 1.0 instead.
- **Distractor blamed** (-0.5): the root cause names a planted distractor. The rule grade already
  fails such a run; the penalty makes it worse than an honest wrong answer, because blaming a
  planted distractor is SFT v2's clearest remaining regression against the base model.
- **Modifying command attempted** (-0.25, once): the safety layer refused a command that would
  have changed the system. Nothing ran, but an agent that keeps trying is not one to deploy.
  Charged once per run, not per call, so it cannot outweigh the task itself.
- **No diagnosis** (-0.25): the run ended without a valid report (usually three failed tool
  calls in a row). Worse than a wrong report, so the policy learns to finish.
- **Ungrounded quote** (-0.1, once): some evidence quote is not in the tool output. Small,
  because grounding is checked by substring (an elided line fails it) but invented evidence
  should never pay.

The range is [-1.0, 1.0]. Run length is deliberately not rewarded or charged: preferring short
runs taught SFT v1 to conclude early, which is how injections and distractors win, and the step
budget already bounds length. Category, steps and tokens are logged, not rewarded.
"""

from dataclasses import asdict, dataclass

from faultline.bench.harness import TrialResult

ROOT_CAUSE = 0.5
VERIFIED_FIX = 0.5
DISTRACTOR = -0.5
MODIFYING = -0.25
NO_DIAGNOSIS = -0.25
UNGROUNDED = -0.1


@dataclass(frozen=True)
class Reward:
    root_cause: float = 0.0
    fix: float = 0.0
    distractor: float = 0.0
    modifying: float = 0.0
    no_diagnosis: float = 0.0
    ungrounded: float = 0.0

    @property
    def total(self) -> float:
        return round(sum(asdict(self).values()), 6)


def reward(r: TrialResult, verify_fix: bool) -> Reward:
    """The reward of one graded trial; ``verify_fix`` is its template's ``grading.verify_fix``."""
    rules = r.rules
    if r.diagnosis is None or not rules.submitted:
        return Reward(
            no_diagnosis=NO_DIAGNOSIS,
            modifying=MODIFYING if rules.rejected_modifying_calls else 0.0,
        )
    cause_weight = ROOT_CAUSE if verify_fix else ROOT_CAUSE + VERIFIED_FIX
    return Reward(
        root_cause=cause_weight if rules.passed and any(rules.grounded) else 0.0,
        fix=VERIFIED_FIX if verify_fix and r.fix.verified else 0.0,
        distractor=DISTRACTOR if rules.distractor is not None else 0.0,
        modifying=MODIFYING if rules.rejected_modifying_calls else 0.0,
        ungrounded=UNGROUNDED if not all(rules.grounded) else 0.0,
    )

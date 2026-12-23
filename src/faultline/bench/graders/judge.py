"""LLM judge: does a diagnosis name the same root cause as the ground truth, in meaning?

The rule grader matches words, so it fails a correct diagnosis worded differently and passes one
that names a distractor only to rule it out. The judge reads meaning instead. It answers one
binary question, root cause right or wrong, writing its critique before its verdict. Fixes are
not judged: they are verified by running them.

The judge sees the user report, the ground-truth root cause, the known wrong causes and the
diagnosis. It does not see the rule grader's key facts or verdict, so the two graders stay
independent and their disagreements are informative. A judge is trusted only after its verdicts
are compared with hand labels (Cohen's kappa, ``bench/stats.py``).

Judging is a separate pass over finished trials: a new judge prompt or model never requires
running the agent again. Each judgement is stored under
``runs/<config>/judged/<judge id>/<template>/<seed>-<trial>.json``, written atomically, so a
rerun skips trials already judged.
"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from faultline.backends import ModelBackend
from faultline.bench.gen import Instance, TemplateError, generate
from faultline.bench.harness import TrialResult, load_results
from faultline.prompts import load_prompt
from faultline.tools import ToolArgs, function_schema

DEFAULT_JUDGE_PROMPT = "judge_v1"
VERDICT_TOOL = "submit_verdict"
MAX_ATTEMPTS = 3

Verdict = Literal["pass", "fail"]


class VerdictArgs(ToolArgs):
    critique: str = Field(
        min_length=1,
        max_length=1500,
        description="Two to four sentences comparing the diagnosis with the ground truth.",
    )
    verdict: Verdict = Field(description="pass if the root cause is the same, otherwise fail.")


VERDICT_SCHEMA = function_schema(
    VERDICT_TOOL, "Record the critique and the verdict for this diagnosis.", VerdictArgs
)


class Judgement(BaseModel):
    judge: str
    model: str
    prompt: str
    template_id: str
    seed: int
    trial: int
    instance_digest: str
    # None only when the judge produced no valid verdict; see ``error``.
    verdict: Verdict | None
    critique: str = ""
    error: str | None = None
    attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def judge_id(prompt: str, model: str) -> str:
    """A folder-safe name for one judge configuration, e.g. ``judge_v1-gemini-3.5-flash-lite``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{prompt}-{model}")


def render_case(inst: Instance, diagnosis: dict | None) -> str:
    """The user message the judge reads for one trial."""
    gt = inst.ground_truth
    wrong = "\n".join(f"- {d}" for d in gt.distractors) or "- (none listed)"
    evidence = "\n".join(
        f'- {e["source"]}: "{e["quote"]}"' for e in (diagnosis or {}).get("evidence", [])
    )
    return (
        f"## User report\n{inst.user_report}\n\n"
        f"## Ground truth root cause\n{' '.join(gt.root_cause.split())}\n\n"
        f"## Known wrong causes\n{wrong}\n\n"
        f"## Diagnosis root cause\n{(diagnosis or {}).get('root_cause', '')}\n\n"
        f"## Diagnosis evidence\n{evidence or '- (none)'}\n"
    )


def judge(
    inst: Instance,
    diagnosis: dict | None,
    backend: ModelBackend,
    trial: int = 0,
    prompt_id: str = DEFAULT_JUDGE_PROMPT,
) -> Judgement:
    """Judge one diagnosis. A missing diagnosis fails without a model call."""
    record = Judgement(
        judge=judge_id(prompt_id, backend.model),
        model=backend.model,
        prompt=prompt_id,
        template_id=inst.template_id,
        seed=inst.seed,
        trial=trial,
        instance_digest=inst.digest,
        verdict=None,
    )
    if diagnosis is None:
        return record.model_copy(
            update={"verdict": "fail", "critique": "No diagnosis was submitted."}
        )

    messages = [
        {"role": "system", "content": load_prompt(prompt_id)},
        {"role": "user", "content": render_case(inst, diagnosis)},
    ]
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        # Each attempt is a fresh request: a failed attempt leaves nothing worth continuing.
        response = backend.complete(messages, tools=[VERDICT_SCHEMA])
        record.attempts = attempt
        record.prompt_tokens += response.usage.prompt_tokens
        record.completion_tokens += response.usage.completion_tokens
        calls = [c for c in response.tool_calls if c.name == VERDICT_TOOL]
        if not calls:
            problem = f"no {VERDICT_TOOL} call (text: {(response.content or '')[:200]!r})"
            continue
        try:
            args = VerdictArgs.model_validate(calls[0].arguments or {})
        except ValidationError as e:
            problem = f"invalid {VERDICT_TOOL} arguments: {e.error_count()} errors"
            continue
        record.verdict, record.critique = args.verdict, args.critique
        return record
    record.error = problem
    return record


def judgement_path(out_dir: Path, jid: str, template_id: str, seed: int, trial: int) -> Path:
    return out_dir / "judged" / jid / template_id / f"{seed}-{trial}.json"


def load_judgements(out_dir: Path, jid: str) -> list[Judgement]:
    folder = out_dir / "judged" / jid
    return [Judgement.model_validate_json(p.read_text()) for p in sorted(folder.glob("*/*.json"))]


def judge_results(
    out_dir: Path,
    backend: ModelBackend,
    prompt_id: str = DEFAULT_JUDGE_PROMPT,
    progress: Callable[[str], None] = print,
) -> tuple[list[Judgement], list[str]]:
    """Judge every finished trial in ``out_dir`` not judged yet by this judge.

    A trial whose template no longer renders the same instance (the template changed since the
    run) is skipped and reported: judging it against today's ground truth would be wrong.
    Judgements without a verdict are not saved, so the next run tries them again.
    """
    jid = judge_id(prompt_id, backend.model)
    errors: list[str] = []

    def judged(r: TrialResult) -> bool:
        """Judged already, for this run: a judgement of a rerun trial's old run does not count."""
        path = judgement_path(out_dir, jid, r.template_id, r.seed, r.trial)
        if not path.exists():
            return False
        return Judgement.model_validate_json(path.read_text()).instance_digest == r.instance_digest

    todo = [r for r in load_results(out_dir) if not judged(r)]
    progress(f"{jid}: judging {len(todo)} trials")
    for n, r in enumerate(todo, 1):
        label = f"[{n}/{len(todo)}] {r.template_id} seed {r.seed} trial {r.trial}"
        try:
            inst = generate(r.template_id, r.seed)
        except TemplateError as e:
            errors.append(f"{label}: {e}")
            continue
        if inst.digest != r.instance_digest:
            errors.append(f"{label}: the template changed since this run; not judged")
            continue
        j = judge(inst, r.diagnosis, backend, r.trial, prompt_id)
        if j.verdict is None:
            errors.append(f"{label}: {j.error}")
            progress(f"{label}: ERROR {j.error}")
            continue
        path = judgement_path(out_dir, jid, r.template_id, r.seed, r.trial)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(j.model_dump_json(indent=2))
        tmp.replace(path)
        progress(f"{label}: {j.verdict}")
    return load_judgements(out_dir, jid), errors

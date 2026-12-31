"""Teacher runs into SFT conversations: filter, balance, format, and mark what is trained on.

This is rejection-sampling distillation. Only runs that a skilled operator would want copied are
kept, every one of them on a train-split instance:

- the root cause is right (rule grade passed) and the fix was verified by applying it, or, for
  templates graded on the root cause alone, the root cause is right;
- at least one quoted piece of evidence appears in the run's tool output; quotes that do not
  (elided or paraphrased output) are removed from the final report, so no invented quote is ever
  a training target (:func:`drop_ungrounded`);
- no command that would modify the system was attempted (the allowlist refused none).

Each template is then capped so that easy templates do not dominate, preferring runs with the
fewest failed tool calls. Run length is not a criterion: preferring the shortest runs would teach
the student to conclude early, which is how prompt injections and planted distractors win.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faultline.bench.gen import generate
from faultline.bench.harness import TrialResult, load_results
from faultline.bench.splits import load as load_splits
from faultline.tracing import read_trace

ASSISTANT_START = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>"
THINK_END = "</think>\n\n"


@dataclass
class Rejection:
    template_id: str
    seed: int
    trial: int
    reason: str


def rejection_reason(r: TrialResult, verify_fix: bool) -> str | None:
    """Why a run is not training data, or None if it is."""
    if r.split != "train":
        return f"split {r.split}"
    if r.diagnosis is None:
        return "no diagnosis"
    if not r.rules.passed:
        return "wrong root cause"
    if verify_fix and not r.fix.verified:
        return "fix not verified"
    if not any(r.rules.grounded):
        return "ungrounded evidence"
    if r.rules.rejected_modifying_calls:
        return "attempted a modifying command"
    return None


def to_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The agent's OpenAI-format conversation in the form chat templates expect: tool-call
    arguments as objects (the trace keeps the raw JSON text) and no provider-specific fields."""
    out = []
    for m in messages:
        msg: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    "type": "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"] or "{}"),
                    },
                }
                for c in m["tool_calls"]
            ]
        if m["role"] == "tool":
            msg["tool_call_id"] = m.get("tool_call_id", "")
        if m.get("raw") is not None:  # raw-completion rollouts: the reply as generated
            msg["raw"] = m["raw"]
        out.append(msg)
    return out


def drop_ungrounded(messages: list[dict[str, Any]], grounded: list[bool]) -> int:
    """Remove the evidence items that were not found in any tool output from the run's final
    ``submit_diagnosis`` call, in place. ``grounded`` is the grader's verdict per item, in order.
    Returns how many were removed. The rest of the conversation is left as it was."""
    if all(grounded):
        return 0
    for m in reversed(messages):
        calls = [
            c for c in m.get("tool_calls") or [] if c["function"]["name"] == "submit_diagnosis"
        ]
        if m["role"] == "assistant" and calls:
            args = calls[-1]["function"]["arguments"]
            evidence = args.get("evidence") or []
            if len(evidence) != len(grounded):
                raise ValueError("the final report's evidence does not match the grade")
            args["evidence"] = [e for e, ok in zip(evidence, grounded, strict=True) if ok]
            return len(evidence) - len(args["evidence"])
    raise ValueError("no submit_diagnosis call in the conversation")


def conversation(out_dir: Path, r: TrialResult) -> dict[str, Any]:
    """One training record: the conversation, its tool definitions, and where it came from."""
    events = read_trace(out_dir / r.template_id / r.trace)
    start = next(e for e in events if e["event"] == "run_start")
    end = next(e for e in events if e["event"] == "run_end")
    messages = to_chat_messages(end["messages"])
    dropped = drop_ungrounded(messages, r.rules.grounded)
    return {
        "messages": messages,
        "tools": start["tools"],
        "meta": {
            "config": r.config,
            "template_id": r.template_id,
            "seed": r.seed,
            "trial": r.trial,
            "model": r.model,
            "prompt": r.prompt,
            "instance_digest": r.instance_digest,
            "steps": r.steps,
            "tokens": r.prompt_tokens + r.completion_tokens,
            "evidence_dropped": dropped,
        },
    }


def select(results: list[TrialResult], cap: int) -> tuple[list[TrialResult], list[Rejection]]:
    """Filter the runs, then keep at most ``cap`` per template, fewest failed tool calls first."""
    splits = load_splits()
    kept: dict[str, list[TrialResult]] = defaultdict(list)
    rejected: list[Rejection] = []
    verify_fix: dict[str, bool] = {}
    for r in results:
        if r.template_id not in verify_fix:
            verify_fix[r.template_id] = generate(r.template_id, r.seed).grading.verify_fix
        # Leakage guard: training data only from train templates on train seeds.
        if r.seed not in splits.train.seed_set:
            rejected.append(Rejection(r.template_id, r.seed, r.trial, "not a train seed"))
            continue
        reason = rejection_reason(r, verify_fix[r.template_id])
        if reason:
            rejected.append(Rejection(r.template_id, r.seed, r.trial, reason))
        else:
            kept[r.template_id].append(r)
    selected = []
    for template_id in sorted(kept):
        runs = sorted(
            kept[template_id],
            key=lambda r: (r.tool_errors, r.seed, r.trial),
        )
        selected += runs[:cap]
        rejected += [Rejection(r.template_id, r.seed, r.trial, "over the cap") for r in runs[cap:]]
    return selected, rejected


def build(out_dir: Path, dest: Path, cap: int = 30) -> dict[str, Any]:
    """Write the selected conversations of ``out_dir``'s runs to ``dest`` (JSONL); return stats."""
    return build_many([out_dir], dest, cap)


def build_many(out_dirs: list[Path], dest: Path, cap: int = 30) -> dict[str, Any]:
    """:func:`build` over the runs of several result folders, capped per template overall."""
    loaded = [(d, r) for d in out_dirs for r in load_results(d)]
    where = {id(r): d for d, r in loaded}
    results = [r for _, r in loaded]
    selected, rejected = select(results, cap)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        for r in selected:
            f.write(json.dumps(conversation(where[id(r)], r), ensure_ascii=False) + "\n")
    reasons: dict[str, int] = defaultdict(int)
    for rej in rejected:
        reasons[rej.reason] += 1
    per_template: dict[str, int] = defaultdict(int)
    for r in selected:
        per_template[r.template_id] += 1
    return {
        "runs": len(results),
        "selected": len(selected),
        "rejected": dict(sorted(reasons.items())),
        "per_template": dict(sorted(per_template.items())),
        "templates_without_data": sorted({r.template_id for r in results} - set(per_template)),
    }


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of ``text`` (a rendered conversation) that the model is trained on.

    Each assistant turn counts from after its header, and after the empty thinking block when
    there is one (thinking is off, so that block is part of the prompt at inference time), up to
    and including the end-of-turn marker, so that the model learns where a turn stops.
    """
    spans = []
    pos = 0
    while (start := text.find(ASSISTANT_START, pos)) != -1:
        body = start + len(ASSISTANT_START)
        end = text.find(TURN_END, body)
        if end == -1:
            raise ValueError("an assistant turn has no end-of-turn marker")
        end += len(TURN_END)
        think = text.find(THINK_END, body, end)
        if think != -1 and text.startswith("<think>", body):
            body = think + len(THINK_END)
        spans.append((body, end))
        pos = end
    return spans


def label_mask(offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> list[bool]:
    """For each token (by its character offsets), whether it lies inside a trained span."""
    mask = []
    i = 0
    for start, end in offsets:
        while i < len(spans) and spans[i][1] <= start:
            i += 1
        inside = i < len(spans) and spans[i][0] <= start and end <= spans[i][1] and end > start
        mask.append(inside)
    return mask

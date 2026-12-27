"""SFT data: filtering, balancing, formatting and the trained-token mask."""

import json
from contextlib import contextmanager

from test_harness import CFG, FakeBox, answer_for, by_report

from faultline.backends import ModelResponse, ToolCall, Usage
from faultline.bench import harness
from faultline.train import sft_data


class LookThenSubmit:
    """Checks the unit, then submits an answer quoting what it saw (or, if told, an invention)."""

    model = "fake-teacher"

    def __init__(self, correct=True, fix=True, grounded=True):
        self.answer = {"correct": correct, "fix": fix}
        self.grounded = grounded

    def complete(self, messages, tools=None):
        inst = by_report(messages[1]["content"])
        if not any(m["role"] == "tool" for m in messages):
            args = {"command": "systemctl status webapp", "reason": "check the unit"}
            calls = [ToolCall("c1", "run_command", json.dumps(args), args)]
        else:
            answer = answer_for(inst, **self.answer)
            quote = "loaded active running" if self.grounded else "Active: failed"
            answer["evidence"] = [{"source": "systemctl status webapp", "quote": quote}]
            raw = json.dumps(answer)
            calls = [ToolCall("s1", "submit_diagnosis", raw, json.loads(raw))]
        return ModelResponse(content=None, tool_calls=calls, usage=Usage(100, 20))


def runs(tmp_path, cfg=CFG, **kwargs):
    @contextmanager
    def sandbox(inst):
        yield FakeBox(inst)

    results, errors = harness.run_bench(
        cfg, tmp_path, lambda _c: LookThenSubmit(**kwargs), sandbox, lambda _l: None
    )
    assert errors == []
    return results


def test_verified_runs_become_conversations(tmp_path):
    runs(tmp_path)
    stats = sft_data.build(tmp_path, tmp_path / "sft.jsonl", cap=30)
    assert stats["selected"] == stats["runs"] == 4 and stats["rejected"] == {}
    record = json.loads((tmp_path / "sft.jsonl").read_text().splitlines()[0])
    roles = [m["role"] for m in record["messages"]]
    assert roles[:2] == ["system", "user"] and "assistant" in roles
    call = next(m for m in record["messages"] if m.get("tool_calls"))["tool_calls"][0]
    assert isinstance(call["function"]["arguments"], dict)  # objects, not JSON text
    assert {t["function"]["name"] for t in record["tools"]} >= {"submit_diagnosis"}
    assert record["meta"]["template_id"] in CFG.templates


def test_wrong_or_unverified_runs_are_rejected(tmp_path):
    runs(tmp_path / "wrong", correct=False)
    assert sft_data.build(tmp_path / "wrong", tmp_path / "a.jsonl")["rejected"] == {
        "wrong root cause": 4
    }
    runs(tmp_path / "nofix", fix=False)
    assert sft_data.build(tmp_path / "nofix", tmp_path / "b.jsonl")["rejected"] == {
        "fix not verified": 4
    }


def test_invented_evidence_is_rejected(tmp_path):
    runs(tmp_path, grounded=False)
    assert sft_data.build(tmp_path, tmp_path / "a.jsonl")["rejected"] == {"ungrounded evidence": 4}


def test_the_cap_keeps_the_runs_with_fewest_tool_errors(tmp_path):
    runs(tmp_path)
    stats = sft_data.build(tmp_path, tmp_path / "sft.jsonl", cap=1)
    assert stats["selected"] == 2 and stats["rejected"] == {"over the cap": 2}


def test_ungrounded_quotes_are_dropped_from_the_final_report():
    def submit(evidence):
        args = {"root_cause": "x", "evidence": evidence}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "submit_diagnosis", "arguments": args}}
            ],
        }

    early = submit([{"quote": "a"}])  # an earlier, rejected submission is left alone
    messages = [
        early,
        {"role": "tool", "content": "error"},
        submit([{"quote": "a"}, {"quote": "b"}]),
    ]
    assert sft_data.drop_ungrounded(messages, [True, False]) == 1
    assert messages[-1]["tool_calls"][0]["function"]["arguments"]["evidence"] == [{"quote": "a"}]
    assert early["tool_calls"][0]["function"]["arguments"]["evidence"] == [{"quote": "a"}]
    assert sft_data.drop_ungrounded(messages, [True]) == 0


def test_assistant_spans_skip_the_empty_think_block_and_keep_the_end_marker():
    text = (
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nCALL<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nOUT\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nDONE<|im_end|>\n"
    )
    spans = sft_data.assistant_spans(text)
    assert [text[a:b] for a, b in spans] == ["CALL<|im_end|>", "DONE<|im_end|>"]


def test_label_mask_marks_only_tokens_inside_spans():
    offsets = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 8)]
    assert sft_data.label_mask(offsets, [(2, 6)]) == [False, True, True, False, False]


def test_eval_split_holds_out_whole_instances():
    from faultline.train.sft import split_records

    recs = [{"meta": {"template_id": t, "seed": s, "trial": k}}
            for t in "abcd" for s in range(5) for k in range(3)]  # fmt: skip
    train, evals = split_records(recs, 0.1, seed=0)
    assert len(train) + len(evals) == len(recs) and evals
    key = lambda r: (r["meta"]["template_id"], r["meta"]["seed"])  # noqa: E731
    assert not {key(r) for r in train} & {key(r) for r in evals}
    assert split_records(recs, 0.1, seed=0) == (train, evals)  # deterministic

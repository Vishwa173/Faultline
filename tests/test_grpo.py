"""GRPO: advantages, prompt sampling, batch building, run records and the step loop."""

import json
import random
from pathlib import Path

import httpx
import pytest
from test_agent import FakeExecutor
from test_llamacpp import Server, call
from test_reward import trial

from faultline.agent import AgentConfig, run_agent
from faultline.backends.llamacpp import LlamaCppBackend
from faultline.bench.harness import BenchConfig
from faultline.gym.protocol import PlanResponse, TrialRef
from faultline.tools import default_tools
from faultline.tracing import Tracer
from faultline.train import grpo
from faultline.train.grpo import Rollout, build_batch, sample_prompts
from faultline.train.reward import reward

TEMPLATES = ["svc-execstart-typo", "perm-acl-deny"]
BENCH = BenchConfig(name="rl-test", split="train", templates=TEMPLATES, seeds="100-103", trials=2)


def test_advantages_are_centred_on_the_group_mean():
    assert grpo.advantages([1.0, 0.0, 0.5, 0.5]) == [0.5, -0.5, 0.0, 0.0]
    assert sum(grpo.advantages([0.3, -0.25, 1.0])) == pytest.approx(0)


def test_prompts_are_fresh_and_spread_over_templates():
    rng, used = random.Random(0), set()
    first = sample_prompts(TEMPLATES, [1, 2, 3], 2, rng, used)
    assert sorted(t for t, _ in first) == sorted(TEMPLATES)  # one per template
    rest = sample_prompts(TEMPLATES, [1, 2, 3], 4, rng, used)
    assert len(set(first + rest)) == 6  # never an instance twice
    with pytest.raises(ValueError, match="every instance"):
        sample_prompts(TEMPLATES, [1, 2, 3], 1, rng, used)


def rollout(template, seed, g, verified=None, cause=True, error=None):
    ref = TrialRef(template_id=template, seed=seed, trial=g)
    if error:
        return Rollout(ref, error=error)
    r = trial(key_facts=(cause,), verified=bool(verified))
    return Rollout(ref, r, reward(r, verify_fix=True), {"messages": [], "tools": [], "g": g})


def test_batch_skips_flat_and_broken_groups():
    rollouts = [
        # varied: right cause + fix (1.0), right cause only (0.5): both get an advantage
        rollout("a", 1, 0, verified=True), rollout("a", 1, 1, verified=False),
        # flat: both 0.5, nothing to learn
        rollout("b", 1, 0), rollout("b", 1, 1),
        # one run errored, one left: nothing to compare it with
        rollout("c", 1, 0), rollout("c", 1, 1, error="GymError: tunnel"),
    ]  # fmt: skip
    batch, groups = build_batch(rollouts)
    assert groups == {"groups": 3, "flat_groups": 1, "small_groups": 1}
    assert [(rec["g"], adv) for rec, adv in batch] == [(0, 0.25), (1, -0.25)]


def test_runs_with_zero_advantage_are_left_out():
    rollouts = [rollout("a", 1, 0, verified=True), rollout("a", 1, 1, cause=False),
                rollout("a", 1, 2, verified=False, cause=True),  # 0.5, the mean
                ]  # fmt: skip
    batch, _ = build_batch(rollouts)
    assert sorted(adv for _, adv in batch) == [-0.5, 0.5]


def test_the_update_record_keeps_each_reply_as_generated(tmp_path):
    reply = "Look.\n\n" + call("run_command", reason="see", command="id")
    final = call("submit_diagnosis", root_cause="x", category="systemd", evidence="[]",
                 fix="[]", verify="v", confidence="low")  # fmt: skip
    model = LlamaCppBackend("p", transport=httpx.MockTransport(Server(reply, final)))
    trace = tmp_path / "t.jsonl"
    with Tracer(trace, run_id="r") as tracer:
        run_agent("down", model, default_tools(), FakeExecutor(), AgentConfig(max_steps=4),
                  tracer)  # fmt: skip
    record = grpo.record_from_trace(trace)
    raws = [m.get("raw") for m in record["messages"] if m["role"] == "assistant"]
    assert raws[0] == reply and record["tools"]


class FakePolicy:
    def __init__(self):
        self.batches = []

    def update(self, batch):
        self.batches.append(batch)
        return {"updated": True, "conversations": len(batch)}

    def save(self, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "adapter_model.safetensors").write_text(str(len(self.batches)))


def test_the_loop_serves_the_latest_adapter_and_logs_every_step(tmp_path):
    served, seen = [], []

    def fake_rollouts(refs):
        seen.extend((r.template_id, r.seed) for r in refs)
        # trial 0 solves it, trial 1 does not: every group varies
        return [rollout(r.template_id, r.seed, r.trial, verified=r.trial == 0) for r in refs]

    cfg = grpo.GRPOConfig(out_dir=str(tmp_path), steps=3, prompts_per_step=2, save_every=2)
    policy = FakePolicy()
    history = grpo.train(cfg, BENCH, fake_rollouts, policy, served.append, log=lambda _m: None)
    assert served == [None, tmp_path / "adapter", tmp_path / "adapter"]
    assert [len(b) for b in policy.batches] == [4, 4, 4]  # 2 prompts x G=2, all non-zero
    assert len(set(seen)) == 6 and len(seen) == 12  # fresh instances, G runs each
    lines = (tmp_path / "steps.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2, 3]
    assert history[0]["reward"] == 0.75 and history[0]["verified_fix"] == 0.5
    assert {p.name for p in tmp_path.glob("adapter-step*")} == {"adapter-step2", "adapter-step3"}


def test_a_step_with_nothing_to_learn_does_not_update(tmp_path):
    def flat(refs):
        return [rollout(r.template_id, r.seed, r.trial, verified=True) for r in refs]

    cfg = grpo.GRPOConfig(out_dir=str(tmp_path), steps=1, prompts_per_step=2)
    policy = FakePolicy()
    history = grpo.train(cfg, BENCH, flat, policy, lambda _a: None, log=lambda _m: None)
    assert policy.batches == [] and history[0]["update"] == {"updated": False, "conversations": 0}
    assert not (tmp_path / "adapter").exists()


def test_used_instances_are_those_with_any_finished_trial():
    found = [type("I", (), {"template_id": t, "seed": s}) for t in TEMPLATES for s in (100, 101)]
    pending = [
        TrialRef(template_id="perm-acl-deny", seed=100, trial=0),
        TrialRef(template_id="perm-acl-deny", seed=100, trial=1),  # untouched
        TrialRef(template_id="perm-acl-deny", seed=101, trial=1),  # trial 0 already ran
        TrialRef(template_id="svc-execstart-typo", seed=100, trial=0),
        TrialRef(template_id="svc-execstart-typo", seed=100, trial=1),
    ]
    plan = PlanResponse(trials=pending, done=3)
    used = grpo.used_instances(plan, trials=2, found=found)
    assert used == {("perm-acl-deny", 101), ("svc-execstart-typo", 101)}


def test_a_resumed_run_serves_its_adapter_numbers_on_and_skips_used(tmp_path):
    served, seen = [], []

    def fake_rollouts(refs):
        seen.extend((r.template_id, r.seed) for r in refs)
        return [rollout(r.template_id, r.seed, r.trial, verified=r.trial == 0) for r in refs]

    start = tmp_path / "pilot-adapter"
    cfg = grpo.GRPOConfig(
        out_dir=str(tmp_path / "out"), steps=2, prompts_per_step=2, save_every=100,
        init_adapter=str(start), first_step=11,
    )  # fmt: skip
    used = {(t, s) for t in TEMPLATES for s in (100, 101)}
    history = grpo.train(cfg, BENCH, fake_rollouts, FakePolicy(), served.append,
                         log=lambda _m: None, used=used)  # fmt: skip
    assert served[0] == start
    assert [h["step"] for h in history] == [11, 12]
    assert not used & set(seen) and len(set(seen)) == 4
    assert {p.name for p in (tmp_path / "out").glob("adapter-step*")} == {"adapter-step12"}

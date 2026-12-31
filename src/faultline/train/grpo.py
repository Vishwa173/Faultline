"""GRPO on the agent: sample groups of runs through the Gym, score them, push the policy.

Each step takes ``prompts_per_step`` fresh (template, seed) instances and runs the current
policy ``G`` times on each (G is the bench config's ``trials``), through the same Gym and graders
as the benchmark. Each run's reward (:mod:`faultline.train.reward`) minus its group's mean is
its advantage. The update is the SFT loss over the run's own tokens, weighted by that advantage:

    loss = sum_i A_i * NLL_i / (assistant tokens in the batch)

which is the on-policy policy gradient. Choices, each against a common alternative:

- **One gradient step per batch.** The policy that sampled the batch is the policy being
  updated, so the PPO-style importance ratio is 1 and clipping has nothing to clip.
- **Token-level normalisation** (DAPO): every assistant token in the batch weighs the same.
  Dividing each run by its own length would favour short wrong runs and long right ones.
- **Advantages are centred, not divided by the group's standard deviation** (Dr. GRPO): the
  division up-weights groups that almost all agree, i.e. instances that are nearly always or
  nearly never solved.
- **No KL penalty.** The update is a LoRA of rank 16 on top of SFT v2, which bounds how far the
  policy can move, and every checkpoint is measured on dev before it is kept.
- **Groups whose runs all scored the same are skipped**: their advantages are all zero.

Run length is not rewarded (see :mod:`faultline.train.reward`). The policy samples through
llama.cpp from a Q4_K_M copy of the weights while the update runs on a 4-bit NF4 copy; that
mismatch is small and ignored here, like the re-tokenisation of the generated text.
"""

import json
import random
import shutil
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from faultline.bench.gen import generate
from faultline.bench.harness import BenchConfig, TrialResult, instances
from faultline.gym.protocol import PlanResponse, TrialRef
from faultline.tracing import read_trace
from faultline.train.reward import Reward, reward
from faultline.train.sft_data import to_chat_messages

# Layers of the RL adapter. Not the linear-attention projections (in_proj_*, out_proj):
# llama.cpp cannot convert a LoRA on them for Qwen3.5 (llama.cpp issue 21125), and the policy
# is served by llama.cpp during rollouts.
RL_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class GRPOConfig:
    bench: str = "bench/configs/rl-sft-v2.yaml"  # templates, seeds, G (trials), temperature
    merged: str = "checkpoints/sft-v2-merged"  # SFT v2 folded into fp16 weights: the RL base
    out_dir: str = "checkpoints/grpo"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_targets: list[str] = field(default_factory=lambda: list(RL_TARGETS))
    lr: float = 1e-5
    max_grad_norm: float = 1.0
    steps: int = 10
    prompts_per_step: int = 8
    max_len: int = 12288
    save_every: int = 5
    seed: int = 0
    init_adapter: str | None = None  # resume: train this RL adapter further, not a fresh one
    first_step: int = 1  # resume: the number of the first step, after the earlier run's last


@dataclass
class Rollout:
    ref: TrialRef
    result: TrialResult | None = None
    reward: Reward | None = None
    record: dict[str, Any] | None = None  # the conversation, as SFT data records it
    error: str | None = None


def advantages(rewards: list[float]) -> list[float]:
    """Each reward minus its group's mean."""
    mean = statistics.fmean(rewards)
    return [round(r - mean, 6) for r in rewards]


def sample_prompts(
    templates: list[str], seeds: list[int], n: int, rng: random.Random, used: set
) -> list[tuple[str, int]]:
    """``n`` instances never used before, spread evenly over the templates (round robin in a
    random order), so each step sees as many different faults as it can."""
    order = templates[:]
    rng.shuffle(order)
    picked: list[tuple[str, int]] = []
    while len(picked) < n:
        progress = False
        for t in order:
            free = [s for s in seeds if (t, s) not in used]
            if not free:
                continue
            key = (t, rng.choice(free))
            used.add(key)
            picked.append(key)
            progress = True
            if len(picked) == n:
                break
        if not progress:
            raise ValueError("every instance of the RL config has been used")
    return picked


def used_instances(plan: PlanResponse, trials: int, found: list) -> set[tuple[str, int]]:
    """Instances the Gym already holds a result for, from its plan of unfinished trials: an
    instance is free only while all of its ``trials`` runs are unfinished (the Gym refuses to
    run a trial twice, so an earlier run's instances must not be sampled again)."""
    pending: dict[tuple[str, int], int] = {}
    for ref in plan.trials:
        key = (ref.template_id, ref.seed)
        pending[key] = pending.get(key, 0) + 1
    keys = {(i.template_id, i.seed) for i in found}
    return {k for k in keys if pending.get(k, 0) < trials}


def record_from_trace(trace: Path) -> dict[str, Any]:
    """A run's conversation for the update: the agent's messages with each reply exactly as
    generated (``raw``), and the tools it saw. Unlike SFT data, nothing is edited: the update
    must score the tokens the policy actually produced."""
    events = read_trace(trace)
    start = next(e for e in events if e["event"] == "run_start")
    end = next(e for e in events if e["event"] == "run_end")
    return {"messages": to_chat_messages(end["messages"]), "tools": start["tools"]}


def build_batch(rollouts: list[Rollout]) -> tuple[list[tuple[dict[str, Any], float]], dict]:
    """The (conversation, advantage) pairs of a step, and counts of what was left out."""
    groups: dict[tuple[str, int], list[Rollout]] = {}
    for r in rollouts:
        groups.setdefault((r.ref.template_id, r.ref.seed), []).append(r)
    batch, flat, small = [], 0, 0
    for runs in groups.values():
        ok = [r for r in runs if r.reward is not None and r.record is not None]
        if len(ok) < 2:
            small += 1  # infrastructure errors left fewer than two runs to compare
            continue
        totals = [r.reward.total for r in ok]  # type: ignore[union-attr]
        if max(totals) == min(totals):
            flat += 1
            continue
        for r, a in zip(ok, advantages(totals), strict=True):
            if a != 0:
                batch.append((r.record, a))
    return batch, {"groups": len(groups), "flat_groups": flat, "small_groups": small}


def step_stats(rollouts: list[Rollout]) -> dict[str, Any]:
    done = [r for r in rollouts if r.reward is not None and r.result is not None]
    if not done:
        return {"rollouts": len(rollouts), "errors": len(rollouts)}
    rewards = [r.reward for r in done]
    results = [r.result for r in done]
    components = {k: round(statistics.fmean(asdict(w)[k] for w in rewards), 4)
                  for k in asdict(rewards[0])}  # fmt: skip
    return {
        "rollouts": len(rollouts),
        "errors": len(rollouts) - len(done),
        "reward": round(statistics.fmean(w.total for w in rewards), 4),
        "components": components,
        "root_cause": round(statistics.fmean(r.rules.passed for r in results), 4),
        "verified_fix": round(statistics.fmean(r.fix.verified for r in results), 4),
        "distractor": sum(r.rules.distractor is not None for r in results),
        "no_diagnosis": sum(r.diagnosis is None for r in results),
        "steps": statistics.median(r.steps for r in results),
    }


class Policy:
    """The trainable policy: the RL base in 4-bit NF4 with a fresh LoRA, or an earlier run's
    (``init_adapter``). Needs a GPU."""

    def __init__(self, cfg: GRPOConfig):
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

        from faultline.train.sft import register_chunked_attention

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.merged)
        model = AutoModelForImageTextToText.from_pretrained(
            cfg.merged,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
            dtype=torch.float16,
            attn_implementation=register_chunked_attention(),
            device_map="balanced",  # as in SFT: activations of long runs need both T4s
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        if cfg.init_adapter:
            from peft import PeftModel

            # Adam's moments start again from zero: they were not saved with the adapter.
            self.model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
        else:
            self.model = get_peft_model(
                model,
                LoraConfig(
                    r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    # No dropout: it would make the policy scored differ from the one sampled.
                    lora_dropout=0.0,
                    target_modules=cfg.lora_targets,
                    exclude_modules=r".*(visual|vision).*",
                    task_type="CAUSAL_LM",
                ),
            )
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.params = params
        self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda")

    def update(self, batch: list[tuple[dict[str, Any], float]]) -> dict[str, Any]:
        import torch

        from faultline.train.sft import assistant_nll, encode

        started = time.monotonic()
        encoded = []
        for record, adv in batch:
            record = {**record, "meta": {}}
            enc = encode(self.tokenizer, record, self.cfg.max_len)
            if enc is not None:
                encoded.append((enc, adv))
        trained = sum(sum(x != -100 for x in e["labels"]) for e, _ in encoded)
        if not encoded or trained == 0:
            return {"updated": False, "conversations": 0}
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        weighted = 0.0
        for enc, adv in encoded:
            ids = torch.tensor([enc["input_ids"]])
            labels = torch.tensor([enc["labels"]])
            nll, _ = assistant_nll(self.model, ids, labels)
            loss = adv * nll / trained
            self.scaler.scale(loss).backward()
            weighted += float(loss.detach())
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return {
            "updated": True,
            "conversations": len(encoded),
            "dropped_over_max_len": len(batch) - len(encoded),
            "trained_tokens": trained,
            "loss": round(weighted, 6),
            "grad_norm": round(float(norm), 4),
            "minutes": round((time.monotonic() - started) / 60, 2),
            "peak_gib": [
                round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                for i in range(torch.cuda.device_count())
            ],  # fmt: skip
        }

    def save(self, dest: Path) -> None:
        self.model.save_pretrained(dest)
        self.tokenizer.save_pretrained(dest)


RolloutFn = Callable[[list[TrialRef]], list[Rollout]]


def remote_rollouts(
    run_trial: Callable[[TrialRef], TrialResult], trace_dir: Path, parallel: int
) -> RolloutFn:
    """Rollouts through the Gym: ``run_trial`` runs one trial and returns its graded result
    (``faultline.gym.client.run_remote_trial`` bound to the client, config and policy)."""
    verify: dict[str, bool] = {}

    def one(ref: TrialRef) -> Rollout:
        try:
            result = run_trial(ref)
            if ref.template_id not in verify:
                verify[ref.template_id] = generate(ref.template_id, ref.seed).grading.verify_fix
            record = record_from_trace(
                trace_dir / ref.template_id / f"{ref.seed}-{ref.trial}.jsonl"
            )
            return Rollout(ref, result, reward(result, verify[ref.template_id]), record)
        except Exception as e:  # an infrastructure failure: the run is left out of its group
            return Rollout(ref, error=f"{type(e).__name__}: {e}")

    def run(refs: list[TrialRef]) -> list[Rollout]:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            return list(pool.map(one, refs))

    return run


def train(
    cfg: GRPOConfig,
    bench: BenchConfig,
    rollout: RolloutFn,
    policy: Any,
    serve: Callable[[Path | None], None],
    log: Callable[[str], None] = print,
    used: set[tuple[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Run ``cfg.steps`` GRPO steps. ``serve(adapter)`` makes the rollout server sample from the
    base plus that adapter (None: the base alone, i.e. SFT v2). ``used`` holds instances not to
    sample (see :func:`used_instances`). Returns one record per step, also appended to
    ``out_dir/steps.jsonl``."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    found = instances(bench)
    templates = sorted({i.template_id for i in found})
    seeds = sorted({i.seed for i in found})
    rng = random.Random(cfg.seed)
    used = set(used or ())
    history = []
    adapter = Path(cfg.init_adapter) if cfg.init_adapter else None
    last = cfg.first_step + cfg.steps - 1
    for step in range(cfg.first_step, last + 1):
        t0 = time.monotonic()
        serve(adapter)
        prompts = sample_prompts(templates, seeds, cfg.prompts_per_step, rng, used)
        refs = [TrialRef(template_id=t, seed=s, trial=g) for t, s in prompts
                for g in range(bench.trials)]  # fmt: skip
        rollouts = rollout(refs)
        t1 = time.monotonic()
        batch, groups = build_batch(rollouts)
        update = policy.update(batch) if batch else {"updated": False, "conversations": 0}
        if update.get("updated"):
            adapter = out / "adapter"
            policy.save(adapter)
            if step % cfg.save_every == 0 or step == last:
                shutil.copytree(adapter, out / f"adapter-step{step}", dirs_exist_ok=True)
        rec = {
            "step": step,
            "prompts": [f"{t}/{s}" for t, s in prompts],
            **step_stats(rollouts),
            **groups,
            "update": update,
            "rollout_minutes": round((t1 - t0) / 60, 2),
            "step_minutes": round((time.monotonic() - t0) / 60, 2),
            "errors_seen": [r.error for r in rollouts if r.error][:3],
        }
        history.append(rec)
        with (out / "steps.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(json.dumps({k: rec[k] for k in rec if k not in ("prompts", "components")}))
    return history

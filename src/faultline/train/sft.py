"""Supervised fine-tuning of the student on teacher conversations: QLoRA, assistant tokens only.

Runs on one Kaggle T4 (16 GB, no bf16): the base model is loaded in 4-bit NF4 with fp16
compute, LoRA adapters are trained on every linear layer of the language model, and the loss
covers only what the assistant wrote (see :func:`faultline.train.sft_data.assistant_spans`).
Tool output, the system prompt and the user's report are context, not targets.

A plain ``transformers.Trainer`` with our own labels is used instead of TRL's assistant-only
loss, which depends on generation markers that the Qwen3.5 chat template does not have.
"""

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from faultline.train.render import render as render_ollama
from faultline.train.sft_data import assistant_spans, label_mask

IGNORE = -100


@dataclass
class SFTConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    data: str = "data/sft/train.jsonl"
    out_dir: str = "checkpoints/sft"
    max_len: int = 12288  # the agent's context budget (12000) plus the last reply
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lr: float = 1e-4
    epochs: float = 2.0
    grad_accum: int = 16  # conversations per optimizer step
    warmup_ratio: float = 0.03
    eval_fraction: float = 0.05  # held-out conversations, by template-seed, for the eval loss
    load_best: bool = False  # keep the epoch with the lowest eval loss, not the last one
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def render(record: dict[str, Any]) -> str:
    """The conversation as the model sees it when served: Ollama's renderer, thinking off.

    Not the Hugging Face chat template, which writes tool definitions, tool-call arguments and
    past assistant turns differently from Ollama (see :mod:`faultline.train.render`); training
    on it would teach the model a prompt format that serving never sends.
    """
    return render_ollama(record["messages"], record["tools"], think_before_assistant=True)


def encode(tokenizer, record: dict[str, Any], max_len: int) -> dict[str, list[int]] | None:
    """Token ids and labels, with every token outside an assistant turn ignored. Returns None
    for a conversation longer than ``max_len``: it is dropped, not truncated, since cutting it
    would train on a run that never reaches its diagnosis."""
    text = render(record)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    mask = label_mask(enc["offset_mapping"], assistant_spans(text))
    labels = [t if m else IGNORE for t, m in zip(ids, mask, strict=True)]
    if all(x == IGNORE for x in labels):
        raise ValueError(f"no assistant tokens in {record['meta']}")
    return {"input_ids": ids, "labels": labels}


def split_records(records: list[dict[str, Any]], fraction: float, seed: int):
    """Hold out whole instances (template, seed), so that no eval conversation shares an
    instance with a training one."""
    keys = sorted({(r["meta"]["template_id"], r["meta"]["seed"]) for r in records})
    random.Random(seed).shuffle(keys)
    held = set(keys[: max(1, math.ceil(len(keys) * fraction))]) if fraction > 0 else set()
    train = [r for r in records if (r["meta"]["template_id"], r["meta"]["seed"]) not in held]
    evals = [r for r in records if (r["meta"]["template_id"], r["meta"]["seed"]) in held]
    return train, evals


def lora_targets(model) -> list[str]:
    """Names of the language model's linear layers (attention, linear attention and MLP); the
    vision tower and the output head are left frozen."""
    import torch.nn as nn

    names = set()
    for name, module in model.named_modules():
        if "visual" in name or "vision" in name or name.endswith("lm_head"):
            continue
        if isinstance(module, nn.Linear) or type(module).__name__ == "Linear4bit":
            names.add(name.rsplit(".", 1)[-1])
    return sorted(names)


def chunked_causal_attention(query, key, value, scale=None, chunk: int = 1024):
    """Causal attention computed 'chunk' queries at a time, each chunk checkpointed.

    On a T4 (no flash attention) with grouped-query heads of size 256, PyTorch's SDPA falls
    back to its math kernel and builds the full L x L score matrix: 4.9 GB for one 9.7k-token
    conversation, more than the card has. Here each chunk of queries attends only to the keys
    it may see, and is recomputed in the backward pass, so memory is bounded by one chunk
    whatever kernel SDPA picks. Shapes are (batch, heads, length, dim), heads already repeated.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    length = query.shape[2]
    outs = []
    for start in range(0, length, chunk):
        end = min(length, start + chunk)
        # Row r of this chunk is query start + r: it sees keys 0 .. start + r.
        mask = torch.ones(end - start, end, dtype=torch.bool, device=query.device).tril(start)
        outs.append(
            checkpoint(
                F.scaled_dot_product_attention,
                query[:, :, start:end],
                key[:, :, :end],
                value[:, :, :end],
                mask,
                scale=scale,
                use_reentrant=False,
            )
        )
    return torch.cat(outs, dim=2)


def register_chunked_attention() -> str:
    """Register :func:`chunked_causal_attention` with transformers; returns its name. Calls
    with a mask (padding) or a single query (generation) use the standard SDPA path."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    def forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if attention_mask is not None or query.shape[2] == 1 or dropout:
            return sdpa_attention_forward(
                module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                **kwargs,
            )  # fmt: skip
        n_rep = query.shape[1] // key.shape[1]
        out = chunked_causal_attention(
            query, repeat_kv(key, n_rep), repeat_kv(value, n_rep), scale=scaling
        )
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("chunked_sdpa", forward)
    return "chunked_sdpa"


def assistant_nll(model, ids, labels) -> tuple[Any, int]:
    """Summed next-token loss over the assistant tokens of one conversation, and their count.

    ``model`` is the PEFT model, ``ids`` and ``labels`` are (1, L) tensors with every token
    outside an assistant turn labelled ``IGNORE``. Shared by SFT and the GRPO step.

    The body and the head are called separately, not through ``logits_to_keep``: with the model
    split across GPUs, accelerate moves every input (positions included) to the first GPU, while
    the final hidden states are on the last one. Calling them directly also skips the fp16
    autocast that the Trainer wraps around ``model(...)``, so it is applied here.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    targets = labels[0, 1:]
    keep = (targets != IGNORE).nonzero(as_tuple=True)[0]  # position p predicts p + 1
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.float16):
        hidden = base.model(input_ids=ids, use_cache=False)[0][0]
    selected = hidden[keep.to(hidden.device)]
    wanted = targets[keep].to(base.lm_head.weight.device)

    def head_loss(h, t):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = base.lm_head(h)
        return torch.nn.functional.cross_entropy(logits.float(), t, reduction="sum")

    # The vocabulary has ~248k entries: even only the trained positions make a large logits
    # block (3,200 positions x 248k is 3 GB in fp32), so the head and the loss run in
    # checkpointed chunks, each chunk's logits dropped and recomputed in the backward pass.
    total = sum(
        checkpoint(head_loss, selected[i : i + 512], wanted[i : i + 512], use_reentrant=False)
        for i in range(0, len(keep), 512)
    )
    return total, len(keep)


def train(cfg: SFTConfig) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    records = [json.loads(line) for line in Path(cfg.data).read_text().splitlines() if line]
    train_recs, eval_recs = split_records(records, cfg.eval_fraction, cfg.seed)

    def encode_all(recs):
        encoded = [encode(tokenizer, r, cfg.max_len) for r in recs]
        return [e for e in encoded if e is not None], sum(e is None for e in encoded)

    train_set, dropped_train = encode_all(train_recs)
    eval_set, dropped_eval = encode_all(eval_recs)

    model = AutoModelForImageTextToText.from_pretrained(
        cfg.base_model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=torch.float16,
        attn_implementation=register_chunked_attention(),
        # Layers split evenly across every visible GPU (Kaggle gives two T4s): one T4 ran out
        # of memory on a 5.5k-token conversation. "auto" would put the whole 4-bit model on
        # GPU 0 because it fits there, leaving no room for activations.
        device_map="balanced",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    print(
        json.dumps(
            {
                "gpus": torch.cuda.device_count(),
                "devices": sorted({str(d) for d in getattr(model, "hf_device_map", {}).values()}),
                "allocated_gib": [
                    round(torch.cuda.memory_allocated(i) / 2**30, 2)
                    for i in range(torch.cuda.device_count())
                ],
                "attn": model.config._attn_implementation,
                "checkpointing": model.is_gradient_checkpointing,
            }
        ),
        flush=True,
    )
    targets = lora_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=targets,
            exclude_modules=r".*(visual|vision).*",
            task_type="CAUSAL_LM",
        ),
    )

    def collate(batch):
        # One conversation per step, so there is no padding and no attention mask: without a
        # mask, SDPA can take its memory-efficient causal kernel instead of materialising an
        # L x L mask (a 10k-token conversation makes that hundreds of MB per layer).
        assert len(batch) == 1, "the trainer packs one conversation per micro-batch"
        return {
            "input_ids": torch.tensor([batch[0]["input_ids"]]),
            "labels": torch.tensor([batch[0]["labels"]]),
        }

    class AssistantLossTrainer(Trainer):
        """Next-token loss computed only where it counts. The vocabulary has ~248k entries, so
        logits for every position of a 10k-token conversation would take ~10 GB in fp32; the
        head projects only the positions that predict an assistant token."""

        step_log: list[dict[str, Any]] = []

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            ids, labels = inputs["input_ids"], inputs["labels"]
            started = time.monotonic()
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            total, trained = assistant_nll(model, ids, labels)
            loss = total / trained
            out = {"logits": None}
            if model.training:
                self.step_log.append(
                    {
                        "tokens": ids.shape[1],
                        "trained": trained,
                        "forward_s": round(time.monotonic() - started, 1),
                        "peak_gib": [
                            round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                            for i in range(torch.cuda.device_count())
                        ],
                    }
                )
                if len(self.step_log) <= 3 or len(self.step_log) % 20 == 0:
                    print(json.dumps(self.step_log[-1]), flush=True)
            return (loss, out) if return_outputs else loss

    args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup_ratio,  # transformers 5: a float below 1 is a ratio of steps
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        eval_strategy="epoch" if eval_set else "no",
        save_strategy="epoch",
        save_total_limit=2,  # the best checkpoint is always kept when load_best is set
        load_best_model_at_end=cfg.load_best and bool(eval_set),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=cfg.seed,
        remove_unused_columns=False,
        prediction_loss_only=True,
    )
    trainer = AssistantLossTrainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=eval_set or None,
        data_collator=collate,
    )
    started = time.monotonic()
    result = trainer.train()
    train_s = time.monotonic() - started
    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    stats = {
        "config": asdict(cfg),
        "lora_targets": targets,
        "conversations": {"train": len(train_set), "eval": len(eval_set)},
        "dropped_over_max_len": {"train": dropped_train, "eval": dropped_eval},
        "trained_tokens": sum(sum(x != IGNORE for x in e["labels"]) for e in train_set),
        "train_loss": result.training_loss,
        "train_minutes": round(train_s / 60, 1),
        "seconds_per_conversation": round(train_s / max(1, len(train_set) * cfg.epochs), 1),
        "peak_gib": [
            round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
            for i in range(torch.cuda.device_count())
        ],
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": trainer.state.log_history,
    }
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def merge(base_model: str, adapter: str, dest: str) -> None:
    """Fold the adapter into fp16 base weights, for conversion to GGUF and serving by Ollama,
    the same server the base model was measured with."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(dest, safe_serialization=True)
    AutoProcessor.from_pretrained(base_model).save_pretrained(dest)

# Faultline

**An AI agent that diagnoses Linux failures, a benchmark that grades it by repairing real systems, and an environment for training small models to do the same.**

Faultline breaks a fresh systemd container in a known way, gives the agent only the user's complaint, and lets it investigate with sandboxed, read-only tools. The agent submits a structured diagnosis — root cause, quoted evidence, fix — and the benchmark applies that fix to the machine to check that it actually works.

> **Status:** complete. Agent, benchmark, Gym and training pipeline are built. The final model, Faultline-4B (SFT v2), was distilled from Qwen3.5-35B-A3B. A GRPO stage was built and run for 20 steps, and it did not measurably improve on SFT v2 ([write-up](results/2027-01-01-rl-grpo.md)).

## Components

| | |
| --- | --- |
| **Agent** | ReAct-style loop over five tools (`system_snapshot`, `run_command`, `search_logs`, `read_file`, `submit_diagnosis`), with a command allowlist, path policy and secret redaction |
| **Faultline-Bench** | 58 parameterised fault templates across 10 categories, graded on root cause, verified fix and safety invariants |
| **Faultline-Gym** | The scenarios served over HTTP, so models on remote GPUs can be evaluated and trained against local sandboxes |
| **Faultline-4B** | Qwen3.5-4B, QLoRA fine-tuned on 328 verified runs of a 35B teacher ([`DATA_CARD.md`](DATA_CARD.md)). GGUF and adapter on [Hugging Face](https://huggingface.co/vishwa173/Faultline-4B) |

## Results

Dev split: 40 train templates, 5 unseen seeds each (200 trials per model). All models use prompt v3 and the same serving: Ollama, Q4_K_M, on Kaggle through the Gym. Intervals are 95% cluster bootstrap over templates.

| Model | Root cause | Verified fix | Median steps |
| --- | --- | --- | --- |
| Qwen3.5-4B (base) | 55% [42, 66] | 19% [12, 28] | 11 |
| SFT v1 | 52% [40, 62] | 30% [20, 41] | 11 |
| **Faultline-4B (SFT v2)** | **62% [52, 71]** | **38% [28, 49]** | 13 |

Paired by template, Faultline-4B improves on the base by **+20 pp verified fix [+10, +30]** and +7 pp root cause [−3, +18], and on SFT v1 by +8 pp fix [+2, +16] and +10 pp root cause [+1, +19]. The teacher, Qwen3.5-35B-A3B, scored 78% root cause and 28% verified fix under the older prompt v2. Under v2 the base scored 8% fix, so the teacher and the student are not directly comparable. Full tables and per-template results: [`results/`](results/) ([SFT v2](results/2026-12-31-dev-sft-v2.md), [GRPO](results/2027-01-01-rl-grpo.md)).

The LLM judge agrees with blind human labels on 30/30 trials (Cohen's κ = 1.00).

## How grading works

- **Ground truth by construction.** Each template injects a specific fault, so the true cause is known exactly.
- **Fixes are verified, not trusted.** The agent's fix runs as root in the sandbox; the service must then pass a strict health check.
- **Invariants catch shortcuts.** Fixes such as `chmod -R 777` or running the service as root make it "work" but fail the invariants.
- **Self-tested templates.** Every template is checked on multiple seeds: injection must break the service, a restart must not heal it, the reference fix must.
- **Frozen splits.** 40 train and 18 held-out test templates; dev uses train templates with unseen seeds ([`bench/splits.yaml`](bench/splits.yaml)). The harness enforces the seed ranges.

## Quick start

Requires Linux with rootless Podman, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```bash
uv sync
podman build -t faultline-fedora-systemd images/fedora-systemd
ollama pull qwen3.5:4b

uv run faultline diagnose --scenario svc-execstart-typo --seed 0   # one scenario
uv run faultline bench bench/configs/dev-qwen4b.yaml               # a benchmark run
uv run faultline report bench/configs/dev-qwen4b.yaml              # results table
```

To run Faultline-4B instead of the base model:

```bash
hf download vishwa173/Faultline-4B --local-dir faultline-4b
ollama create faultline-4b -f faultline-4b/Modelfile
uv run faultline diagnose --scenario svc-execstart-typo --seed 0 --model faultline-4b
```

## Remote evaluation

GPUs that cannot run containers (e.g. Kaggle notebooks) drive episodes on a machine that can, through Faultline-Gym:

```bash
export FAULTLINE_GYM_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(32))')
uv run faultline gym serve --port 8800              # local sandboxes, grading, results
cloudflared tunnel --url http://127.0.0.1:8800       # public HTTPS endpoint
uv run python notebooks/push_kaggle.py --server <tunnel-url> bench/configs/dev-base-qwen4b.yaml
```

The server owns everything that affects a score: it re-validates every command and file read, grades each run, and refuses clients on a different commit.

## Training

Training runs on Kaggle, with every rollout going through the Gym, so the student's data and rewards come from the same graders as the benchmark.

- **Teacher collection.** The teacher runs train-split seeds. Only runs with a correct root cause, a verified fix and grounded evidence are kept ([`DATA_CARD.md`](DATA_CARD.md)).
- **SFT** ([`train/sft.py`](src/faultline/train/sft.py)). QLoRA (NF4, r 16) with an assistant-only loss, over conversations rendered by a port of Ollama's Qwen3.5 template, so training and serving see identical tokens. The resulting GGUF is served under the same settings as the base.
- **GRPO** ([`train/grpo.py`](src/faultline/train/grpo.py), [`train/reward.py`](src/faultline/train/reward.py)). On-policy group-relative policy gradient, with rollouts served by llama.cpp and a reward built from the benchmark's graders. 20 steps gave no measurable gain ([write-up](results/2027-01-01-rl-grpo.md)).

```bash
uv run faultline sft-data bench/configs/collect-teacher-qwen35b*.yaml             # SFT data
uv run python notebooks/push_kaggle.py --train data/sft/train.jsonl                 # SFT
FAULTLINE_GYM_TOKEN=... uv run python notebooks/push_kaggle.py --server <tunnel-url> \
    --rl bench/configs/rl-sft-v2.yaml --grpo '{"steps": 10}'                          # GRPO
```

## Repository layout

```
src/faultline/         agent, tools, safety, executors, CLI
src/faultline/bench/   scenario generator, harness, graders, statistics
src/faultline/gym/     environment server and client
src/faultline/train/   SFT data, renderer, SFT, reward, GRPO
src/faultline/backends/ model backends (OpenAI-compatible incl. Ollama, Gemini, llama.cpp, local HF)
scenarios/             fault templates
bench/                 configs, frozen splits, human labels
notebooks/             Kaggle kernels (bench, SFT, GRPO) and the push script
results/               results tables
```

## Limitations

- Containers share the host kernel, so kernel, boot and SELinux faults are limited to log-replay scenarios.
- Dev results use 5 seeds per template (200 trials); per-template numbers are noisy, and intervals are over templates.
- Faultline-4B has been measured on dev (train templates, unseen seeds), not yet on the 18 held-out test templates.
- The held-out test split has no network, time or log-replay templates.
- 3 train templates have no SFT data (the teacher never produced a run that passed the filter on them); fault types the teacher cannot solve stay weak.
- GRPO was run at small scale (20 steps, 4 rollouts per instance) and left out the linear-attention layers; its null result does not rule out RL at a larger scale.

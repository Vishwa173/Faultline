# Faultline

**An AI agent that diagnoses Linux failures, a benchmark that grades it by repairing real systems, and an environment for training small models to do the same.**

Faultline breaks a fresh systemd container in a known way, gives the agent only the user's complaint, and lets it investigate with sandboxed, read-only tools. The agent submits a structured diagnosis — root cause, quoted evidence, fix — and the benchmark applies that fix to the machine to check that it actually works.

> **Status:** in active development. The agent, benchmark and remote evaluation pipeline are complete; model training (SFT, then GRPO) is planned for Feb–Mar 2027.

## Components

| | |
| --- | --- |
| **Agent** | ReAct-style loop over five tools (`system_snapshot`, `run_command`, `search_logs`, `read_file`, `submit_diagnosis`), with a command allowlist, path policy and secret redaction |
| **Faultline-Bench** | 58 parameterised fault templates across 10 categories, graded on root cause, verified fix and safety invariants |
| **Faultline-Gym** | The scenarios served over HTTP, so models on remote GPUs can be evaluated and trained against local sandboxes |
| **Faultline-4B** *(planned)* | Qwen3.5-4B fine-tuned on verified teacher runs, then with reinforcement learning |

## Results so far

Development runs on train templates (seeds 100–101). Intervals are 95% cluster bootstrap over templates.

| Model | Templates | Root cause | Verified fix |
| --- | --- | --- | --- |
| Qwen3.5-4B (base) | 39 | 51% [37, 65] | 5% [0, 12] |
| Gemini 3.5 Flash-Lite | 11 | 86% [73, 100] | 23% [0, 45] |

The LLM judge agrees with blind human labels on 30/30 trials (Cohen's κ = 1.00). Full tables: [`results/`](results/).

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

## Remote evaluation

GPUs that cannot run containers (e.g. Kaggle notebooks) drive episodes on a machine that can, through Faultline-Gym:

```bash
export FAULTLINE_GYM_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(32))')
uv run faultline gym serve --port 8800              # local sandboxes, grading, results
cloudflared tunnel --url http://127.0.0.1:8800       # public HTTPS endpoint
uv run python notebooks/push_kaggle.py --server <tunnel-url> bench/configs/dev-base-qwen4b.yaml
```

The server owns everything that affects a score: it re-validates every command and file read, grades each run, and refuses clients on a different commit.

## Repository layout

```
src/faultline/         agent, tools, safety, executors, CLI
src/faultline/bench/   scenario generator, harness, graders, statistics
src/faultline/gym/     environment server and client
scenarios/             fault templates
bench/                 configs, frozen splits, human labels
notebooks/             Kaggle runner
results/               results tables
```

## Limitations

- Containers share the host kernel, so kernel, boot and SELinux faults are limited to log-replay scenarios.
- Current results use one to two seeds per template; intervals are wide.
- The held-out test split has no network, time or log-replay templates.

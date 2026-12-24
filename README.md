# Faultline

A command-line AI agent that diagnoses Linux failures with sandboxed, read-only tools, plus:

- **Faultline-Bench**: generated fault scenarios in disposable systemd containers, with automatic grading: root cause, a fix verified by applying it, and invariants that catch fixes which only look right
- **Faultline-Gym**: the same scenarios served over HTTP, so a model on another machine (a Kaggle GPU) can be evaluated or trained against sandboxes on this one
- **Faultline-4B** (planned, Feb–Mar 2027): Qwen3.5-4B fine-tuned with SFT on verified teacher runs, then GRPO

**Status: in progress.** The agent, the benchmark and the remote evaluation path work end to end. No model has been trained yet.

## Results so far (development, train split)

From [`results/2026-12-24-dev-table-39-templates.md`](results/2026-12-24-dev-table-39-templates.md), seeds 100–101, 1 trial each, 95% cluster bootstrap intervals over templates:

| Model | Templates / trials | Root cause (rules) | Root cause (judge) | Verified fix |
| --- | --- | --- | --- | --- |
| Qwen3.5-4B (base, local) | 39 / 78 | 51% [37, 65] | 63% [49, 77] | 5% [0, 12] |
| Gemini 3.5 Flash-Lite | 11 / 22 | 86% [73, 100] | 95% [86, 100] | 23% [0, 45] |

The LLM judge (Gemini 3.5 Flash-Lite, `judge_v1`) agrees with 30 blind human labels 100% of the time (Cohen's kappa 1.00); the rule grader agrees 87% (kappa 0.69). These are development numbers on train templates; held-out test numbers come only at the end.

## How it works

```
user report ──▶ agent loop (Qwen3.5-4B / Gemini) ──tool calls──▶ allowlist + path policy ──▶ sandbox
                     ▲                                                                      │
                     └──────────── redacted, truncated output ◀─────────────────────────────┘
                     │
                     └──▶ submit_diagnosis (root cause, quoted evidence, fix, verify)
                              ──▶ graders: rules · LLM judge · fix applied as root + health check + invariants
```

- **Tools** (`src/faultline/tools/`): `system_snapshot`, `run_command`, `search_logs`, `read_file`, `submit_diagnosis`. Commands run without a shell, against an allowlist of read-only prefixes with denied flags (tested with Hypothesis, including abbreviated and bundled flag spellings). Output is redacted for secrets before the model sees it.
- **Scenarios** (`scenarios/`): 58 templates across 10 categories (systemd 15, permissions 9, filesystem 6, TLS 6, network 5, DNS 5, resources 4, scheduling 4, packages 3, time 1), each with an injection script, a health check, invariants and a reference fix. A seed renders a distinct instance (service names, ports, paths, noise). Every template is self-tested: the injection must break the service, a plain restart must not heal it, and the reference fix must.
- **Splits** (`bench/splits.yaml`, frozen before any training): train = 40 templates × seeds 0–9999 (training data, prompt development); dev = the same templates on seeds 10000–10004 (checkpoint and setting choices); test = 18 held-out templates × seeds 20000–20003 × 5 trials (final numbers only). The harness refuses any seed outside a config's split. Test has no network, log-replay or time template, so test results say nothing about those categories.

## Quick start

Requires Fedora (or any Linux with rootless Podman), [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```bash
uv sync
podman build -t faultline-fedora-systemd images/fedora-systemd
ollama pull qwen3.5:4b

# Diagnose a generated fault in a fresh sandbox
uv run faultline diagnose --scenario svc-execstart-typo --seed 0

# Run a benchmark config (resumable), then the results table
uv run faultline bench bench/configs/dev-qwen4b.yaml
uv run faultline report bench/configs/dev-qwen4b.yaml
```

## Remote runs (Kaggle GPUs, local sandboxes)

Kaggle notebooks have GPUs but cannot run Podman or systemd; the laptop can run sandboxes but has a 6 GB GPU. Faultline-Gym splits the work: the laptop serves episodes, and the notebook runs the unchanged agent loop with a remote executor.

```bash
# Laptop: a fresh token per run, the server (kept awake) and a tunnel
export FAULTLINE_GYM_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(32))')
systemd-inhibit --what=sleep:idle uv run faultline gym serve --port 8800
cloudflared tunnel --url http://127.0.0.1:8800

# Push a private kernel on two T4s that runs the configs against that server
uv run python notebooks/push_kaggle.py --server https://<name>.trycloudflare.com \
    bench/configs/dev-base-qwen4b.yaml bench/configs/dev-teacher-qwen35b.yaml
```

The server owns everything that decides a score: it opens only instances of the frozen splits (test only with `--allow-test`), rechecks every command against the allowlist and every read against the path policy, grades the run, verifies the fix and writes `runs/<config>/` exactly as a local run does. It refuses to start unless the notebook and the laptop run the same clean commit.

## Layout

```
src/faultline/      agent loop, backends, tools, safety, executors (local, Podman, log replay), CLI
src/faultline/bench generator, harness, graders (rules, fix check, invariants, judge), stats, splits
src/faultline/gym   environment server and remote client
scenarios/          fault templates
bench/              configs, frozen splits, hand labels
notebooks/          Kaggle kernel and push script
results/            results tables
```

## Limitations

- Containers share the host kernel: faults in SELinux policy, the kernel, boot or the clock need a VM or recorded logs (log-replay templates).
- Development results above use 1–2 seeds per template; the intervals are wide.
- The judge agreement is measured on 30 human labels from one configuration.

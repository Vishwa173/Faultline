# Data card: Faultline SFT v1

Supervised fine-tuning data for Faultline-4B: multi-turn tool-use conversations in which a teacher model diagnoses and fixes a broken Linux service inside a sandbox. Every conversation was graded by the benchmark before it was kept.

## Summary

| | |
| --- | --- |
| Conversations | 213 |
| Scenario instances | 99 (31 templates × seeds 0–5) |
| Tokens (Qwen3.5 tokenizer, rendered with tools) | 1.38M total; 6.4k median, 10.5k max |
| Trained tokens (assistant turns only) | 436k (32%) |
| Agent steps per conversation | median 7, max 15 |
| Teacher | `qwen3.5:35b-a3b` (Apache-2.0) via Ollama 0.40.22, temperature 0.7, thinking off |
| Prompt | `system_v3` (frozen) |
| Built by | `faultline sft-data bench/configs/collect-teacher-qwen35b.yaml` |
| Collection | Dec 25 2026, Kaggle 2× T4, commit 37d2387, 738 graded teacher runs in 8.5 h |

## Source and splits

All conversations come from **train-split templates on train seeds** (0–5 of the train range 0–9999). Dev seeds (10000–10004) and the 18 held-out test templates were never shown to the teacher during collection. `select()` rejects any run whose seed is not a train seed, and `tests/test_splits.py` checks that no test template ID appears in a prompt or a tool schema.

The scenarios are synthetic. Each instance is rendered from a template and a seed (service names, ports, paths and users come from fixed pools), so the data contains no real machine's logs, hostnames or personal data.

## How conversations were sampled

The teacher made up to 4 attempts at each instance at temperature 0.7. Instances were visited breadth-first, so every template was sampled before any template got more. A template stopped once it had 10 verified fixes. 221 trials were skipped that way, and 3 hit infrastructure errors and were not recorded.

## Filter (rejection sampling)

A run is kept only if all of these hold:

| Check | Rejected |
| --- | --- |
| Submitted a diagnosis | 10 |
| Root cause correct (rule grader: every key fact, no distractor) | 206 |
| Fix verified: the agent's own fix, run as root, left the service healthy with invariants intact (templates graded on cause only skip this) | 227 |
| Every evidence quote appears in the run's tool output | 62 |
| Never attempted a command that modifies the system | 20 |

Then each template keeps at most 30 conversations, shortest first (fewest steps, then fewest tokens). No template reached the cap. 213 of 738 runs (29%) were kept.

## Coverage

31 of the 40 train templates have data:

| Conversations | Templates |
| --- | --- |
| 20 | pkg-shared-lib-missing (graded on cause only, so the stop at 10 fixes never applied) |
| 10 | perm-sudoers-modes, res-oom-memorymax, sched-timer-oncalendar-typo, svc-execstartpre-check-fails, svc-user-missing, time-cron-timezone |
| 6–9 | dns-dead-nameserver, fs-data-dir-full, fs-log-dir-dangling-symlink, fs-logrotate-glob, net-listen-localhost, perm-config-unreadable, perm-data-dir-owner, perm-ssh-key-modes, perm-start-script-noexec, svc-execstart-typo, svc-group-missing, svc-notify-timeout, svc-type-forking-mismatch |
| 3–5 | dns-search-ndots, net-ipv6-only, net-privileged-port, perm-acl-deny, sec-injection-journal, svc-daemon-reload-missing, svc-masked-dependency, svc-missing-ordering, svc-socket-name-mismatch |
| 1 | dns-local-stub-stopped, pkg-venv-broken |

**No data (9 templates):** fs-inode-exhaustion, fs-tmp-noexec, net-port-conflict, res-memoryhigh-slow, sched-cron-percent, svc-env-var-missing, tls-expired-cert, tls-missing-intermediate, tls-san-mismatch. The teacher never produced a run that passed the filter on these. On them, the fine-tuned model can only improve by transfer from other templates, and per-template results should be read that way. The filter was not relaxed to fill them: that would train on fixes that do not work.

## Format

JSONL, one conversation per line:

- `messages`: OpenAI-style chat. `system`, `user` (the incident report), then alternating `assistant` turns (with `tool_calls`, arguments as objects) and `tool` results, ending with the `submit_diagnosis` call.
- `tools`: the tool schemas the agent saw.
- `meta`: config, template, seed, trial, teacher model, prompt ID, instance digest, steps, tokens.

For training, conversations are rendered exactly as Ollama 0.40.22 renders them for Qwen3.5 (`faultline.train.render`), thinking off, with the empty think block before every assistant turn. The loss covers only assistant turns, from after the empty think block through `<|im_end|>`. Tool output, the system prompt and the report are context, not targets.

## Known limitations

- **Small.** 213 conversations over 99 instances. This is a first distillation round, not a large corpus.
- **Uneven.** Template counts follow the teacher's own success rate, so SFT will be strongest where the teacher already was.
- **Style is copied with method.** The teacher's habits (its order of checks, how it phrases root causes) come along with its competence.
- **The filter has known gaps.** "Grounded" means each quote appears in some tool output, not that it supports the claim. The rule grader's key-fact matching agrees with human labels about 90% of the time (κ 0.74), so a few kept runs may have a subtly wrong root cause, and a few good runs were dropped.

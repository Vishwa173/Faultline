# Data card: Faultline SFT v2

Supervised fine-tuning data for Faultline-4B: multi-turn tool-use conversations in which a teacher model diagnoses and fixes a broken Linux service inside a sandbox. Every conversation was graded by the benchmark before it was kept. v2 replaces v1 (213 conversations, Dec 25); v1's card is in the git history.

## Summary

| | |
| --- | --- |
| Conversations | 328 (289 train, 39 held out for eval loss) |
| Scenario instances | 152 over 37 templates |
| Trained tokens (assistant turns only, train part) | 630k |
| Agent steps per conversation | median 8, max 15 |
| Quotes removed as ungrounded | 83, in 72 conversations |
| Teacher | `qwen3.5:35b-a3b` (Apache-2.0) via Ollama 0.40.22, temperature 0.7, thinking off |
| Prompt | `system_v3` (frozen) |
| Built by | `faultline sft-data bench/configs/collect-teacher-qwen35b.yaml bench/configs/collect-teacher-qwen35b-v2.yaml` |
| Collection 1 | Dec 25 2026, Kaggle 2× T4, commit 37d2387, 738 graded runs, all 40 train templates, seeds 0–5 × 4 trials; 270 kept |
| Collection 2 | Dec 30–31 2026, Kaggle 2× T4, commit cb9a9ee, 330 graded runs in 4.3 h, 15 templates, seeds 6–13 × 3 trials; 58 kept |

## Source and splits

All conversations come from **train-split templates on train seeds** (0–13 of the train range 0–9999). Dev seeds (10000–10004) and the 18 held-out test templates were never shown to the teacher during collection. `select()` rejects any run whose seed is not a train seed, and `tests/test_splits.py` checks that no test template ID appears in a prompt or a tool schema.

The scenarios are synthetic. Each instance is rendered from a template and a seed (service names, ports, paths and users come from fixed pools), so the data contains no real machine's logs, hostnames or personal data.

## How conversations were sampled

In both collections, instances were visited breadth-first, so every template was sampled before any template got more, and a template stopped once it had 10 verified fixes.

Collection 2 targets what v1 lacked. It samples only (a) the 11 templates with fewer than 5 conversations after collection 1 and (b) 4 adversarial templates (`sec-injection-journal`, where the journal contains a prompt injection, and the planted-distractor templates `perm-acl-deny`, `perm-ssh-key-modes`, `net-privileged-port`), on fresh seeds 6–13. SFT v1 had regressed on exactly these: it blamed distractors more often than the base model and followed the injection.

## Filter (rejection sampling)

A run is kept only if all of these hold (counts are over both collections, 1068 runs; a run is counted under its first failed check):

| Check | Rejected |
| --- | --- |
| Submitted a diagnosis | 16 |
| Root cause correct (rule grader: every key fact, no distractor) | 330 |
| Fix verified: the agent's own fix, run as root, left the service healthy with invariants intact (templates graded on cause only skip this) | 363 |
| At least one evidence quote appears in the run's tool output | 1 |
| Never attempted a command that modifies the system | 30 |

Changes from v1:

- **Ungrounded quotes are removed, not the run.** v1 rejected any run with a quote missing from the tool output (62 runs), usually an elided or paraphrased line in an otherwise correct run. v2 removes those quotes from the final report and keeps the run if at least one quote is grounded, so no invented quote is a training target.
- **The cap prefers the fewest failed tool calls, not the shortest run.** v1's "shortest first" taught early conclusions, which is how injections and distractors win. Run length is no longer a criterion.

Each template keeps at most 30 conversations. No template reached the cap. 328 of 1068 runs (31%) were kept.

## Coverage

37 of the 40 train templates have data:

| Conversations | Templates |
| --- | --- |
| 19–23 | pkg-shared-lib-missing (23, graded on cause only), sec-injection-journal (19) |
| 12–15 | perm-ssh-key-modes, net-privileged-port, perm-acl-deny |
| 10 | fs-log-dir-dangling-symlink, perm-config-unreadable, perm-sudoers-modes, res-oom-memorymax, sched-timer-oncalendar-typo, svc-daemon-reload-missing, svc-execstart-typo, svc-execstartpre-check-fails, svc-notify-timeout, svc-user-missing, time-cron-timezone |
| 6–9 | dns-dead-nameserver, net-ipv6-only, net-listen-localhost, perm-start-script-noexec, svc-socket-name-mismatch, dns-local-stub-stopped, fs-inode-exhaustion, fs-logrotate-glob, perm-data-dir-owner, svc-type-forking-mismatch, dns-search-ndots, fs-data-dir-full, pkg-venv-broken, svc-group-missing, svc-masked-dependency |
| 4–5 | res-memoryhigh-slow, svc-missing-ordering, net-port-conflict |
| 1–2 | sched-cron-percent (2), tls-missing-intermediate (1), tls-san-mismatch (1) |

**No data (3 templates):** fs-tmp-noexec, svc-env-var-missing, tls-expired-cert. On the last two the teacher usually names the root cause but never verifies a fix. On these, the fine-tuned model can only improve by transfer from other templates, and per-template results should be read that way. The filter was not relaxed to fill them: that would train on fixes that do not work.

## Format

JSONL, one conversation per line:

- `messages`: OpenAI-style chat. `system`, `user` (the incident report), then alternating `assistant` turns (with `tool_calls`, arguments as objects) and `tool` results, ending with the `submit_diagnosis` call.
- `tools`: the tool schemas the agent saw.
- `meta`: config, template, seed, trial, teacher model, prompt ID, instance digest, steps, tokens, and the number of quotes removed as ungrounded.

For training, conversations are rendered exactly as Ollama 0.40.22 renders them for Qwen3.5 (`faultline.train.render`), thinking off, with the empty think block before every assistant turn. The loss covers only assistant turns, from after the empty think block through `<|im_end|>`. Tool output, the system prompt and the report are context, not targets.

## Known limitations

- **Small.** 328 conversations over 152 instances.
- **Uneven.** Template counts follow the teacher's own success rate, so SFT is strongest where the teacher already was. Collection 2 narrowed this gap but did not close it: 6 templates have 2 or fewer conversations.
- **Weighted toward the adversarial templates.** Collection 2 deliberately sampled 4 of them: 33 of its 58 kept runs come from those 4, and only 25 from the 11 thin templates it was meant to fill.
- **Style is copied with method.** The teacher's habits (its order of checks, how it phrases root causes) come along with its competence.
- **The filter has known gaps.** "Grounded" means a quote appears in some tool output, not that it supports the claim. The rule grader's key-fact matching agrees with human labels about 90% of the time (κ 0.74), so a few kept runs may have a subtly wrong root cause, and a few good runs were dropped.

# First results table (Dec 23, 2026, Day 14)

Development runs on the train split, seeds 100-101, one trial each, prompt `system_v2`, 15-step
budget. qwen3.5:4b runs locally through Ollama (thinking off); Gemini 3.5 Flash-Lite runs on the
free tier with minimal reasoning and covers the first 5 templates only (one daily slice so far).
Not a final evaluation: 10 templates, and the test split is untouched.

Grader checks on dev-qwen4b (20 blind hand labels): judge vs human 100% (kappa 1.00), rules vs
human 90% (kappa 0.74); both rule disagreements are net-port-conflict, where the diagnosis names
the squatting process but not its unit.

Regenerate: `faultline report bench/configs/dev-qwen4b.yaml bench/configs/dev-gemini-flash-lite.yaml`

| Config | Model | Templates / trials | Root cause (rules) | Root cause (judge) | Category | Verified fix | Fixed after one restart | Steps | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-qwen4b | qwen3.5:4b | 10 / 20 | 70% [45, 95] | 80% [60, 100] | 70% [45, 95] | 0% [0, 31] | 40% [15, 70] | 13 | 61.4k |
| dev-gemini-flash-lite | gemini-3.5-flash-lite | 5 / 10 | 90% [70, 100] | 100% [48, 100] | 80% [40, 100] | 30% [0, 70] | 70% [30, 100] | 8 | 30.2k |

Rates are means of per-template rates with 95% cluster bootstrap intervals over templates (10,000 resamples; exact Clopper-Pearson bound when every template scores 0 or 1). Root cause (rules): submitted, every key fact named, no distractor blamed. Category is scored on its own. Verified fix: the agent's own fix commands, run as root, leave the service healthy with the invariants intact. Fixed after one restart: diagnostic only, the harness restarts the unit once when the fix was not verified. Steps and tokens (prompt + completion) are medians per trial.
Judge: judge_v1-gemini-3.5-flash-lite; a row shows it only when every trial is judged.
**dev-gemini-flash-lite is judged by its own model:** read its judge column with self-preference in mind; the rule column is the one to compare.

Per template: root cause (rules) passes / trials, then verified fixes.

| Template | dev-qwen4b | dev-gemini-flash-lite |
| --- | --- | --- |
| net-port-conflict | 0/2 · fix 0/2 | 1/2 · fix 1/2 |
| perm-data-dir-owner | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| perm-start-script-noexec | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| res-oom-memorymax | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| svc-daemon-reload-missing | 1/2 · fix 0/2 | 2/2 · fix 2/2 |
| svc-env-var-missing | 2/2 · fix 0/2 | – |
| svc-execstart-typo | 2/2 · fix 0/2 | – |
| svc-masked-dependency | 0/2 · fix 0/2 | – |
| svc-notify-timeout | 1/2 · fix 0/2 | – |
| svc-user-missing | 2/2 · fix 0/2 | – |

Paired by template against dev-qwen4b (templates both configs ran; an interval that excludes 0 is unlikely to be resampling noise).

| Config | Shared templates | Root cause (rules) | Verified fix |
| --- | --- | --- | --- |
| dev-gemini-flash-lite − dev-qwen4b | 5 | +20 pp [+0, +40] | +30 pp [+0, +70] |

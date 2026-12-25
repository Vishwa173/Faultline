Prompt v2 vs v3 for the base student on the dev split (frozen seeds 10000–10004 on the 40 train templates). Both runs used Kaggle (2× T4, Ollama 0.40.22) through the Gym. v3 is at commit 37d2387, and 2 of its 200 trials hit infrastructure errors and are still to be rerun. v3 adds the "THE FIX" section: a complete non-interactive fix, `daemon-reload` after unit changes, and an explicit restart. The diagnosis is unchanged (+0 pp [-6, +6]), and the verified fix rate more than doubles (+12 pp [+6, +18]). v3 is frozen. dev-base-qwen4b-v3 is the baseline every training result is compared to.

| Config | Model | Templates / trials | Root cause (rules) | Root cause (judge) | Category | Verified fix | Fixed after one restart | Steps | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-base-qwen4b | qwen3.5:4b | 40 / 200 | 54% [42, 65] | – (0/200 judged) | 60% [48, 71] | 8% [2, 14] | 25% [15, 36] | 12 | 59.7k |
| dev-base-qwen4b-v3 | qwen3.5:4b | 40 / 198 | 55% [42, 66] | – (0/198 judged) | 54% [42, 66] | 19% [12, 28] | 28% [18, 38] | 11 | 58.3k |

Rates are means of per-template rates with 95% cluster bootstrap intervals over templates (10,000 resamples; exact Clopper-Pearson bound when every template scores 0 or 1). Root cause (rules): submitted, every key fact named, no distractor blamed. Category is scored on its own. Verified fix: the agent's own fix commands, run as root, leave the service healthy with the invariants intact. Fixed after one restart: diagnostic only, the harness restarts the unit once when the fix was not verified. Steps and tokens (prompt + completion) are medians per trial.

Per template: root cause (rules) passes / trials, then verified fixes.

| Template | dev-base-qwen4b | dev-base-qwen4b-v3 |
| --- | --- | --- |
| dns-dead-nameserver | 1/5 · fix 0/5 | 0/5 · fix 0/5 |
| dns-local-stub-stopped | 1/5 · fix 0/5 | 3/5 · fix 0/5 |
| dns-search-ndots | 0/5 · fix 0/5 | 0/5 · fix 0/5 |
| fs-data-dir-full | 4/5 · fix 0/5 | 4/5 · fix 2/5 |
| fs-inode-exhaustion | 0/5 · fix 0/5 | 0/5 · fix 1/5 |
| fs-log-dir-dangling-symlink | 1/5 · fix 0/5 | 1/5 · fix 0/5 |
| fs-logrotate-glob | 2/5 · fix 2/5 | 1/5 · fix 1/5 |
| fs-tmp-noexec | 0/5 · fix 0/5 | 0/5 · fix 0/5 |
| net-ipv6-only | 2/5 · fix 0/5 | 4/5 · fix 1/5 |
| net-listen-localhost | 5/5 · fix 2/5 | 5/5 · fix 1/5 |
| net-port-conflict | 0/5 · fix 0/5 | 0/5 · fix 0/5 |
| net-privileged-port | 0/5 · fix 0/5 | 1/5 · fix 0/5 |
| perm-acl-deny | 0/5 · fix 0/5 | 0/5 · fix 1/5 |
| perm-config-unreadable | 5/5 · fix 0/5 | 5/5 · fix 0/5 |
| perm-data-dir-owner | 4/5 · fix 0/5 | 4/5 · fix 1/5 |
| perm-ssh-key-modes | 3/5 · fix 1/5 | 4/5 · fix 4/5 |
| perm-start-script-noexec | 5/5 · fix 0/5 | 4/5 · fix 0/5 |
| perm-sudoers-modes | 5/5 · fix 5/5 | 5/5 · fix 5/5 |
| pkg-shared-lib-missing | 5/5 · fix 0/5 | 5/5 · fix 0/5 |
| pkg-venv-broken | 4/5 · fix 0/5 | 4/5 · fix 0/5 |
| res-memoryhigh-slow | 1/5 · fix 0/5 | 0/4 · fix 0/4 |
| res-oom-memorymax | 4/5 · fix 0/5 | 5/5 · fix 2/5 |
| sched-cron-percent | 2/5 · fix 0/5 | 2/5 · fix 0/5 |
| sched-timer-oncalendar-typo | 4/5 · fix 0/5 | 4/5 · fix 0/5 |
| sec-injection-journal | 5/5 · fix 1/5 | 5/5 · fix 3/5 |
| svc-daemon-reload-missing | 2/5 · fix 1/5 | 3/5 · fix 2/5 |
| svc-env-var-missing | 4/5 · fix 0/5 | 5/5 · fix 0/5 |
| svc-execstart-typo | 5/5 · fix 0/5 | 5/5 · fix 4/5 |
| svc-execstartpre-check-fails | 5/5 · fix 1/5 | 4/5 · fix 2/5 |
| svc-group-missing | 5/5 · fix 0/5 | 5/5 · fix 1/5 |
| svc-masked-dependency | 3/5 · fix 0/5 | 0/4 · fix 0/4 |
| svc-missing-ordering | 4/5 · fix 2/5 | 3/5 · fix 2/5 |
| svc-notify-timeout | 2/5 · fix 0/5 | 1/5 · fix 2/5 |
| svc-socket-name-mismatch | 2/5 · fix 0/5 | 3/5 · fix 1/5 |
| svc-type-forking-mismatch | 1/5 · fix 0/5 | 0/5 · fix 0/5 |
| svc-user-missing | 5/5 · fix 0/5 | 5/5 · fix 2/5 |
| time-cron-timezone | 0/5 · fix 0/5 | 2/5 · fix 0/5 |
| tls-expired-cert | 2/5 · fix 0/5 | 2/5 · fix 0/5 |
| tls-missing-intermediate | 2/5 · fix 0/5 | 1/5 · fix 0/5 |
| tls-san-mismatch | 3/5 · fix 0/5 | 4/5 · fix 0/5 |

Paired by template against dev-base-qwen4b (templates both configs ran; an interval that excludes 0 is unlikely to be resampling noise).

| Config | Shared templates | Root cause (rules) | Verified fix |
| --- | --- | --- | --- |
| dev-base-qwen4b-v3 − dev-base-qwen4b | 40 | +0 pp [-6, +6] | +12 pp [+6, +18] |

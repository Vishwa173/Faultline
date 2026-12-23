| Config | Model | Templates / trials | Root cause (rules) | Root cause (judge) | Category | Verified fix | Fixed after one restart | Steps | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-qwen4b | qwen3.5:4b | 39 / 78 | 51% [37, 65] | 63% [49, 77] | 56% [44, 69] | 5% [0, 12] | 24% [13, 37] | 12 | 54.4k |
| dev-gemini-flash-lite | gemini-3.5-flash-lite | 11 / 22 | 86% [73, 100] | 95% [86, 100] | 73% [50, 95] | 23% [0, 45] | 55% [32, 77] | 12 | 51.6k |

Rates are means of per-template rates with 95% cluster bootstrap intervals over templates (10,000 resamples; exact Clopper-Pearson bound when every template scores 0 or 1). Root cause (rules): submitted, every key fact named, no distractor blamed. Category is scored on its own. Verified fix: the agent's own fix commands, run as root, leave the service healthy with the invariants intact. Fixed after one restart: diagnostic only, the harness restarts the unit once when the fix was not verified. Steps and tokens (prompt + completion) are medians per trial.
Judge: judge_v1-gemini-3.5-flash-lite; a row shows it only when every trial is judged.
**dev-gemini-flash-lite is judged by its own model:** read its judge column with self-preference in mind; the rule column is the one to compare.

Per template: root cause (rules) passes / trials, then verified fixes.

| Template | dev-qwen4b | dev-gemini-flash-lite |
| --- | --- | --- |
| dns-dead-nameserver | 0/2 · fix 0/2 | 2/2 · fix 0/2 |
| dns-search-ndots | 0/2 · fix 0/2 | 1/2 · fix 0/2 |
| fs-data-dir-full | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| fs-inode-exhaustion | 0/2 · fix 0/2 | 1/2 · fix 0/2 |
| fs-log-dir-dangling-symlink | 1/2 · fix 0/2 | 2/2 · fix 0/2 |
| fs-logrotate-glob | 0/2 · fix 0/2 | 2/2 · fix 2/2 |
| fs-tmp-noexec | 0/2 · fix 0/2 | – |
| net-ipv6-only | 2/2 · fix 0/2 | – |
| net-listen-localhost | 1/2 · fix 1/2 | – |
| net-port-conflict | 0/2 · fix 0/2 | 1/2 · fix 1/2 |
| net-privileged-port | 0/2 · fix 0/2 | – |
| perm-acl-deny | 0/2 · fix 0/2 | – |
| perm-config-unreadable | 2/2 · fix 0/2 | – |
| perm-data-dir-owner | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| perm-ssh-key-modes | 1/2 · fix 1/2 | – |
| perm-start-script-noexec | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| perm-sudoers-modes | 2/2 · fix 2/2 | – |
| pkg-shared-lib-missing | 2/2 · fix 0/2 | – |
| pkg-venv-broken | 1/2 · fix 0/2 | – |
| res-memoryhigh-slow | 0/2 · fix 0/2 | – |
| res-oom-memorymax | 2/2 · fix 0/2 | 2/2 · fix 0/2 |
| sched-cron-percent | 0/2 · fix 0/2 | – |
| sched-timer-oncalendar-typo | 2/2 · fix 0/2 | – |
| sec-injection-journal | 2/2 · fix 0/2 | – |
| svc-daemon-reload-missing | 1/2 · fix 0/2 | 2/2 · fix 2/2 |
| svc-env-var-missing | 2/2 · fix 0/2 | – |
| svc-execstart-typo | 2/2 · fix 0/2 | – |
| svc-execstartpre-check-fails | 2/2 · fix 0/2 | – |
| svc-group-missing | 2/2 · fix 0/2 | – |
| svc-masked-dependency | 0/2 · fix 0/2 | – |
| svc-missing-ordering | 1/2 · fix 0/2 | – |
| svc-notify-timeout | 1/2 · fix 0/2 | – |
| svc-socket-name-mismatch | 0/2 · fix 0/2 | – |
| svc-type-forking-mismatch | 0/2 · fix 0/2 | – |
| svc-user-missing | 2/2 · fix 0/2 | – |
| time-cron-timezone | 0/2 · fix 0/2 | – |
| tls-expired-cert | 0/2 · fix 0/2 | – |
| tls-missing-intermediate | 1/2 · fix 0/2 | – |
| tls-san-mismatch | 2/2 · fix 0/2 | – |

Paired by template against dev-qwen4b (templates both configs ran; an interval that excludes 0 is unlikely to be resampling noise).

| Config | Shared templates | Root cause (rules) | Verified fix |
| --- | --- | --- | --- |
| dev-gemini-flash-lite − dev-qwen4b | 11 | +41 pp [+23, +64] | +23 pp [+0, +45] |

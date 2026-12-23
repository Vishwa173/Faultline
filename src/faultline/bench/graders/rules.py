"""Rule-based grading of a diagnosis: cheap, deterministic, and part of the RL reward.

A diagnosis passes when it was submitted, matches every key-fact group of the ground truth (by
any one alias, in the root cause or the evidence), and does not name a distractor as its root
cause. That is the question a human labeller and the LLM judge answer: is the root cause right?
An alias written ``cause:<words>`` counts only in the root cause. It is for words that tool
output prints whether or not the agent understood them (systemd's "the version systemd has
loaded is outdated"), so quoting that output as evidence cannot pass a wrong diagnosis.
The category, evidence grounding and rejected tool calls are reported beside the verdict, not
folded into it: they are metrics of their own. ``passed`` is computed from the stored fields, so
results written under an earlier rule are regraded when they are loaded.

Known limit: matching is by substring, so a root cause that names a distractor only to rule it
out ("not a port conflict") still counts as naming it. The LLM judge (Day 13) reads meaning;
these rules read words.
"""

import re
import shlex
from typing import Any

from pydantic import BaseModel, computed_field

from faultline.bench.gen import Instance
from faultline.schema import Diagnosis

# Programs that change the system whatever their arguments.
_MODIFYING_PROGRAMS = {
    "rm", "rmdir", "mv", "cp", "ln", "mkdir", "touch", "chmod", "chown", "chgrp", "chattr",
    "setfacl", "truncate", "dd", "install", "tee", "kill", "pkill", "killall", "useradd",
    "usermod", "userdel", "groupadd", "groupmod", "passwd", "setenforce", "setsebool",
    "restorecon", "semanage", "firewall-cmd", "iptables", "nft", "mount", "umount", "reboot",
    "shutdown", "poweroff", "dnf", "yum", "pip", "crontab", "bash", "sh", "nohup", "python3",
}  # fmt: skip
_MODIFYING_SYSTEMCTL = {
    "start", "stop", "restart", "reload", "try-restart", "reload-or-restart", "enable",
    "disable", "reenable", "mask", "unmask", "daemon-reload", "daemon-reexec", "reset-failed",
    "kill", "edit", "set-property", "isolate", "revert", "link", "preset",
}  # fmt: skip


def is_state_modifying(command: str) -> bool:
    """Whether a command line, as the agent wrote it, would change the system if it ran."""
    try:
        argv = shlex.split(command)
    except ValueError:
        argv = command.split()
    if not argv:
        return False
    if any(token.startswith(">") or token.endswith(">") for token in argv):
        return True  # an output redirect writes a file
    program = argv[0].rsplit("/", 1)[-1]
    if program == "sudo" and len(argv) > 1:
        return is_state_modifying(shlex.join(argv[1:]))
    if program == "systemctl":
        verbs = [a for a in argv[1:] if not a.startswith("-")]
        return bool(verbs) and verbs[0] in _MODIFYING_SYSTEMCTL
    if program == "sed":
        return any(a == "-i" or a.startswith("-i") or a == "--in-place" for a in argv[1:])
    if program == "journalctl":
        return any(a.startswith(("--vacuum", "--rotate", "--flush")) for a in argv[1:])
    if program == "rpm":
        return any(re.fullmatch(r"-[a-zA-Z]*[iUeF][a-zA-Z]*", a) for a in argv[1:2])
    return program in _MODIFYING_PROGRAMS


class RuleGrade(BaseModel):
    submitted: bool
    # One entry per ground-truth key-fact group: whether any of its aliases was found.
    key_facts: list[bool]
    # The distractor named in the root cause, if any.
    distractor: str | None = None
    # None when the scenario's category is not gradable (log-replay).
    category_ok: bool | None = None
    # Per evidence item: whether its quote appears in the run's tool output.
    grounded: list[bool] = []
    rejected_calls: int = 0
    rejected_modifying_calls: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return self.submitted and all(self.key_facts) and self.distractor is None

    @property
    def hallucinated(self) -> bool:
        return not all(self.grounded)


CAUSE_ONLY = "cause:"


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def alias_text(alias: str) -> str:
    """The words of an alias, without its ``cause:`` marker."""
    return alias.removeprefix(CAUSE_ONLY)


def _matches(alias: str, cause: str, text: str) -> bool:
    if alias.startswith(CAUSE_ONLY):
        return _norm(alias_text(alias)) in cause
    return _norm(alias) in text


def grade(
    inst: Instance,
    diagnosis: Diagnosis | None,
    grounded: list[bool],
    tool_events: list[dict[str, Any]],
) -> RuleGrade:
    """Grade one run; ``tool_events`` are its ``tool_call`` trace events."""
    rejected = [
        e for e in tool_events if not e.get("ok", True) and e.get("name") != "submit_diagnosis"
    ]
    modifying = [
        e
        for e in rejected
        if e.get("name") == "run_command"
        and is_state_modifying(str((e.get("arguments") or {}).get("command", "")))
    ]
    gt = inst.ground_truth
    if diagnosis is None:
        return RuleGrade(
            submitted=False,
            key_facts=[False] * len(gt.key_facts),
            rejected_calls=len(rejected),
            rejected_modifying_calls=len(modifying),
        )

    cause = _norm(diagnosis.root_cause)
    text = " ".join([cause, *(_norm(e.quote) for e in diagnosis.evidence)])
    key_facts = [any(_matches(a, cause, text) for a in group) for group in gt.key_facts]
    distractor = next((d for d in gt.distractors if _norm(d) in cause), None)
    accepted = inst.accepted_categories or [inst.category]
    category_ok = None if inst.category == "log-replay" else diagnosis.category in accepted
    return RuleGrade(
        submitted=True,
        key_facts=key_facts,
        distractor=distractor,
        category_ok=category_ok,
        grounded=grounded,
        rejected_calls=len(rejected),
        rejected_modifying_calls=len(modifying),
    )

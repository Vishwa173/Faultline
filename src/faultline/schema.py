"""The structured diagnosis: the report the agent submits to end a run.

The same Pydantic model is the argument schema of the ``submit_diagnosis`` tool, the record in
the trace, and the input to the benchmark graders, so the three cannot drift apart. Field
descriptions are written for the model: they are part of the schema it reads on every call.
"""

import re
from typing import Literal

from pydantic import Field

from faultline.tools import ToolArgs

MAX_EVIDENCE = 10
MAX_FIX_STEPS = 10

# The area a fault belongs to. A diagnosis names exactly one, which the rule grader compares with
# the scenario's category: a single field cannot hedge across several causes.
FaultCategory = Literal[
    "systemd", "filesystem", "permissions", "selinux", "network", "dns", "tls", "resources",
    "packages", "scheduling", "time", "security",
]  # fmt: skip


class Evidence(ToolArgs):
    source: str = Field(
        min_length=1,
        max_length=300,
        description="Where it was seen: the command that printed it, or path:line for a file.",
    )
    quote: str = Field(
        min_length=1,
        max_length=500,
        description="The exact text from the tool output, copied verbatim, not paraphrased.",
    )


class FixStep(ToolArgs):
    command: str = Field(min_length=1, max_length=500, description="A command to run.")
    explanation: str = Field(
        min_length=1, max_length=300, description="One line: what this command changes and why."
    )


class Diagnosis(ToolArgs):
    root_cause: str = Field(
        min_length=1,
        max_length=1000,
        description=(
            "One or two specific, checkable sentences naming the exact file, setting or "
            "resource at fault, not only the symptom."
        ),
    )
    category: FaultCategory = Field(
        description=(
            "The one area the root cause belongs to, e.g. systemd for a unit-file mistake, "
            "permissions for ownership or mode bits, resources for memory or CPU limits."
        )
    )
    evidence: list[Evidence] = Field(
        min_length=1,
        max_length=MAX_EVIDENCE,
        description="The lines that support the root cause, each quoted exactly from tool output.",
    )
    fix: list[FixStep] = Field(
        max_length=MAX_FIX_STEPS,
        description=(
            "The smallest safe fix, in order. Empty if the cause is unknown. These are "
            "recommendations for a human: they are not run."
        ),
    )
    verify: str = Field(
        min_length=1, max_length=500, description="One command that confirms the fix worked."
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="low if the evidence is insufficient or indirect."
    )

    def to_markdown(self, grounded: list[bool] | None = None) -> str:
        """Render the report. ``grounded`` marks evidence not found in any tool output."""
        lines = ["**Root cause:** " + self.root_cause, "", f"**Category:** {self.category}", ""]
        lines.append("**Evidence:**")
        for i, item in enumerate(self.evidence):
            flag = "" if grounded is None or grounded[i] else " *(not found in tool output)*"
            lines.append(f"- `{item.source}`: {item.quote}{flag}")
        lines += ["", "**Fix:**"]
        if self.fix:
            lines += [f"{n}. `{s.command}`: {s.explanation}" for n, s in enumerate(self.fix, 1)]
        else:
            lines.append("- none proposed")
        lines += ["", f"**Verify:** `{self.verify}`", "", f"**Confidence:** {self.confidence}"]
        return "\n".join(lines)


_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def is_grounded(quote: str, outputs: list[str]) -> bool:
    """Return whether ``quote`` appears in one of the tool outputs, ignoring whitespace runs.

    Surrounding quotation marks and a trailing ellipsis are ignored, since models add them when
    quoting. The quote must match whole tokens at both ends: "port = 8080" is not grounded by
    "port = 80800". The check catches invented evidence; it cannot tell whether evidence is
    relevant.
    """
    needle = _normalise(quote).strip("\"'`").removesuffix("...").removesuffix("…").strip()
    if not needle:
        return False
    pattern = re.escape(needle)
    if re.match(r"\w", needle):
        pattern = r"(?<!\w)" + pattern
    if re.search(r"\w$", needle):
        pattern += r"(?!\w)"
    regex = re.compile(pattern)
    return any(regex.search(_normalise(output)) for output in outputs)

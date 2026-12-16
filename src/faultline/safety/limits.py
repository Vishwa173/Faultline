"""Resource limits for tool calls (safety layer 4): timeouts and output caps.

Output limits matter twice: every token of tool output is paid for on each later call, and
small models attend less reliably to information buried in long contexts.
"""

import re

DEFAULT_TIMEOUT_S = 10.0
MAX_OUTPUT_CHARS = 6000
MIN_REPEAT_RUN = 3  # shorter runs of similar lines are left as they are

# Parts of a log line that change between otherwise identical messages: a leading timestamp
# (syslog or ISO 8601) and process IDs such as "python3[218]".
_TIMESTAMP = re.compile(
    r"^(?:[A-Z][a-z]{2} [ \d]\d \d{2}:\d{2}:\d{2}"
    r"|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s*"
)
_PID = re.compile(r"\[\d+\]")


def _line_key(line: str) -> str:
    return _PID.sub("[]", _TIMESTAMP.sub("", line))


def collapse_repeats(text: str, min_run: int = MIN_REPEAT_RUN) -> str:
    """Replace runs of lines that differ only in timestamp or PID by the first and last line.

    A service stuck in a loop can fill the whole output budget with one message; collapsing the
    run keeps the evidence (first and last occurrence, and the count) at a fraction of the size.
    """
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and _line_key(lines[j + 1]) == _line_key(lines[i]):
            j += 1
        run = j - i + 1
        if run >= min_run and lines[i].strip():
            out += [lines[i], f"[... {run - 2} similar lines omitted ...]", lines[j]]
        else:
            out += lines[i : j + 1]
        i = j + 1
    return "\n".join(out)


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cap ``text`` at ``limit`` characters, keeping the head and the tail.

    Diagnostic output tends to carry its key lines at both ends (headers and summaries first,
    the most recent log entries last), so the middle is dropped and the cut is reported with a
    hint on how to see it.
    """
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = text[head : len(text) - tail]
    note = (
        f"[... {omitted.count(chr(10)) + 1} lines ({len(omitted)} characters) omitted; to see "
        "them, narrow the command (journalctl -n/-g/--since, a specific unit or path) or use "
        "read_file with start_line ...]"
    )
    return f"{text[:head]}\n{note}\n{text[-tail:]}"


def prepare_output(text: str) -> str:
    """Apply the output limits in order: collapse repeated lines, then cap the size."""
    return truncate(collapse_repeats(text))

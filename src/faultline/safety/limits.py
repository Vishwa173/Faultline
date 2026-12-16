"""Resource limits for tool calls (safety layer 4): timeouts and output caps."""

DEFAULT_TIMEOUT_S = 10.0
MAX_OUTPUT_CHARS = 6000


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cap ``text`` at ``limit`` characters, keeping the head and the tail.

    Diagnostic output tends to carry its key lines at both ends (headers and summaries first,
    the most recent log entries last), so the middle is dropped and the cut is reported.
    """
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return (
        f"{text[:head]}\n"
        f"[... {omitted} characters omitted; narrow the command to see them ...]\n"
        f"{text[-tail:]}"
    )

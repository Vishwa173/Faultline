"""Secret redaction for tool output (safety layer 5, the "private data" leg of the trifecta).

Every tool result passes through ``redact`` before the model or the trace sees it, so secrets in
logs and configuration never reach the model, the trace files, or training data built from them.
Each secret is replaced by a labelled marker, so the model still knows a value was present.
Redaction is best effort and pattern-based: it complements the path policy, which keeps the
most sensitive files from being read at all.
"""

import re

_PEM_PRIVATE_KEY = re.compile(
    # An unterminated block (e.g. cut by a byte limit) is redacted to the end of the text.
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)

# Tokens with a recognisable shape, whatever their context.
_TOKENS: list[tuple[str, re.Pattern[str]]] = [
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("api-key", re.compile(r"\bsk-(?:[A-Za-z0-9_-]{3,}-)?[A-Za-z0-9_-]{20,}")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("password-hash", re.compile(r"\$(?:1|2[aby]|5|6|y|7)\$[^\s:]{8,}")),
]

# "Authorization: Bearer <token>" and similar headers.
_AUTH_HEADER = re.compile(r"(?i)(\bauthorization\s*[:=]\s*(?:bearer|basic|token)\s+)[^\s\"']+")

# Credentials embedded in URLs: scheme://user:password@host.
_URL_CREDENTIALS = re.compile(r"([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^/\s@]+(@)", re.IGNORECASE)

# key = value or key: value, where the key names a secret (DB_PASSWORD=..., "api_key": "...").
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(\b[\w.-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|credentials?)"
    r"[\w.-]*[\"']?\s*[:=]\s*)(\"[^\"\n]*\"|'[^'\n]*'|[^\s,;\"']+)"
)


def _marker(kind: str) -> str:
    return f"[REDACTED:{kind}]"


def redact(text: str) -> tuple[str, int]:
    """Return the text with secrets replaced by markers, and the number of replacements."""
    count = 0

    def sub(pattern: re.Pattern[str], replacement, value: str) -> str:
        nonlocal count
        value, n = pattern.subn(replacement, value)
        count += n
        return value

    text = sub(_PEM_PRIVATE_KEY, _marker("private-key"), text)
    for kind, pattern in _TOKENS:
        text = sub(pattern, _marker(kind), text)
    text = sub(_AUTH_HEADER, lambda m: m.group(1) + _marker("token"), text)
    text = sub(_URL_CREDENTIALS, lambda m: m.group(1) + _marker("password") + m.group(2), text)

    def assignment(m: re.Match[str]) -> str:
        nonlocal count
        value = m.group(2).strip("\"'")
        if not value or value.startswith("[REDACTED"):
            return m.group(0)  # empty, or already redacted by an earlier pattern
        count += 1
        return m.group(1) + _marker("secret")

    text = _SECRET_ASSIGNMENT.sub(assignment, text)
    return text, count

"""Versioned system prompts.

A prompt is part of the interface a trained model learns, so each version is an immutable file:
change a prompt by adding a new version, never by editing an old one. Every trace records the
prompt ID it ran with.
"""

import re
from functools import cache
from pathlib import Path

DEFAULT_PROMPT_ID = "system_v2"


@cache
def load_prompt(prompt_id: str = DEFAULT_PROMPT_ID) -> str:
    path = Path(__file__).parent / f"{prompt_id}.md"
    if not re.fullmatch(r"[a-z0-9_]+", prompt_id) or not path.is_file():
        raise ValueError(f"unknown prompt {prompt_id!r}")
    return path.read_text().strip()

"""Snapshot test for the tool schemas the model sees.

The schemas are part of the interface a trained model learns, so any change must be deliberate.
After an intended change, regenerate the snapshot and review the diff:

    FAULTLINE_UPDATE_SNAPSHOTS=1 uv run pytest tests/test_tool_schemas.py
"""

import json
import os
from pathlib import Path

from faultline.tools import ToolArgs, _strip_titles, default_tools

SNAPSHOT = Path(__file__).parent / "snapshots" / "tool_schemas.json"


def test_tool_schemas_match_snapshot():
    # Key order is part of the text the model reads, so the comparison is on the serialised form.
    current = json.dumps([t.schema for t in default_tools().values()], indent=2) + "\n"
    if os.environ.get("FAULTLINE_UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.write_text(current)
    assert SNAPSHOT.exists(), "snapshot missing; run with FAULTLINE_UPDATE_SNAPSHOTS=1"
    assert current == SNAPSHOT.read_text(), "tool schemas changed; see this module's docstring"


def test_strip_titles_keeps_an_argument_named_title():
    class Args(ToolArgs):
        title: str

    schema = _strip_titles(Args.model_json_schema())
    assert "title" not in schema
    assert schema["properties"]["title"] == {"type": "string"}


def test_schemas_are_self_contained():
    """Nested models are inlined: no $ref pointers for the model or the server to resolve."""
    text = json.dumps([t.schema for t in default_tools().values()])
    assert "$ref" not in text and "$defs" not in text

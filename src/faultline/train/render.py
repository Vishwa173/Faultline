"""The prompt exactly as Ollama 0.40.22 renders it for Qwen3.5, so training sees what serving sends.

A port of Ollama's ``model/renderers/qwen35.go`` (renderer ``qwen3.5``, thinking off) and of the
Go JSON encoding it uses for tool definitions and tool-call arguments. It differs from the
Hugging Face chat template in three ways that change tokens:

- tool definitions are Go's JSON: fields in Go struct order (parameters: ``type``, ``required``,
  ``properties``), schema keys Ollama does not model sorted and appended, and ``<``, ``>``, ``&``
  escaped as ``\\u003c`` etc.;
- past assistant turns carry no empty ``<think>`` block;
- tool-call arguments that are objects or lists are compact Go JSON (sorted keys), booleans
  ``true``/``false``.

``tests/test_render.py`` pins the output. It was checked against live Ollama 0.40.22
(qwen3.5:4b) by prompt token count, in two samples of teacher conversations: 79 checks at
their first, middle and last assistant turns, all equal.
"""

import json
import math
from typing import Any

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"

TOOL_POSTAMBLE = """
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""  # noqa: E501

# Struct fields Ollama models, in its struct order (api/types.go); other keys go to Extra.
_PARAMS_KEYS = ["type", "$defs", "items", "required", "properties"]
_PROPERTY_KEYS = ["anyOf", "type", "items", "description", "enum", "properties", "required"]


def _go_string(s: str, escape_html: bool = True) -> str:
    """A JSON string as Go's encoding/json writes it."""
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20:
            out.append(f"\\u{o:04x}")
        elif escape_html and ch in "<>&":
            out.append(f"\\u{o:04x}")
        elif o in (0x2028, 0x2029):
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _go_number(x: float | int) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if math.isfinite(x) and x == int(x) and abs(x) < 1e21:
        return str(int(x))
    return json.dumps(x)


def _go_any(x: Any) -> str:
    """Compact Go JSON of a decoded ``any`` value: map keys sorted, HTML escaped."""
    if x is None:
        return "null"
    if isinstance(x, bool | int | float):
        return _go_number(x)
    if isinstance(x, str):
        return _go_string(x)
    if isinstance(x, list):
        return "[" + ",".join(_go_any(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ",".join(f"{_go_string(k)}:{_go_any(x[k])}" for k in sorted(x)) + "}"
    raise TypeError(f"cannot encode {type(x).__name__}")


def _with_extra(fields: list[str], extra: dict[str, Any]) -> str:
    parts = fields + [f"{_go_string(k)}:{_go_any(extra[k])}" for k in sorted(extra)]
    return "{" + ",".join(parts) + "}"


def _property(p: dict[str, Any]) -> str:
    fields = []
    if p.get("anyOf"):
        fields.append('"anyOf":[' + ",".join(_property(a) for a in p["anyOf"]) + "]")
    t = p.get("type")
    if t:
        types = [t] if isinstance(t, str) else t
        fields.append('"type":' + (_go_string(types[0]) if len(types) == 1 else _go_any(types)))
    if p.get("items") is not None:
        fields.append('"items":' + _go_any(p["items"]))
    if p.get("description"):
        fields.append('"description":' + _go_string(p["description"]))
    if p.get("enum"):
        fields.append('"enum":' + _go_any(p["enum"]))
    if p.get("properties") is not None:
        fields.append('"properties":' + _properties(p["properties"]))
    if p.get("required"):
        fields.append('"required":' + _go_any(p["required"]))
    extra = {k: v for k, v in p.items() if k.lower() not in {x.lower() for x in _PROPERTY_KEYS}}
    return _with_extra(fields, extra)


def _properties(props: dict[str, Any] | None) -> str:
    if props is None:
        return "null"
    return "{" + ",".join(f"{_go_string(k)}:{_property(v)}" for k, v in props.items()) + "}"


def _parameters(p: dict[str, Any]) -> str:
    fields = ['"type":' + _go_string(p.get("type", ""))]
    if p.get("$defs") is not None:
        fields.append('"$defs":' + _go_any(p["$defs"]))
    if p.get("items") is not None:
        fields.append('"items":' + _go_any(p["items"]))
    if p.get("required"):
        fields.append('"required":' + _go_any(p["required"]))
    fields.append('"properties":' + _properties(p.get("properties")))
    extra = {k: v for k, v in p.items() if k.lower() not in {x.lower() for x in _PARAMS_KEYS}}
    return _with_extra(fields, extra)


def _add_spaces(compact: str) -> str:
    """Ollama's AddJSONSpaces: a space after every ':' and ',' outside strings."""
    out, in_str, esc = [], False, False
    for c in compact:
        out.append(c)
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in ":,":
            out.append(" ")
    return "".join(out)


def tool_json(tool: dict[str, Any]) -> str:
    """One tool definition as it appears in Ollama's system turn."""
    fn = tool["function"]
    fn_fields = ['"name":' + _go_string(fn["name"])]
    if fn.get("description"):
        fn_fields.append('"description":' + _go_string(fn["description"]))
    fn_fields.append('"parameters":' + _parameters(fn.get("parameters") or {}))
    fields = ['"type":' + _go_string(tool.get("type", "function"))]
    if tool.get("items") is not None:
        fields.append('"items":' + _go_any(tool["items"]))
    fields.append('"function":{' + ",".join(fn_fields) + "}")
    return _add_spaces("{" + ",".join(fields) + "}")


def _argument(value: Any) -> str:
    """Ollama's formatToolCallArgument."""
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    if isinstance(value, dict | list):
        return _go_any(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return _go_number(value)


def _arguments(call: dict[str, Any]) -> dict[str, Any]:
    args = call["function"].get("arguments") or {}
    return json.loads(args) if isinstance(args, str) else args


def render(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    think_before_assistant: bool = False,
    add_generation_prompt: bool = False,
) -> str:
    """Render a conversation as Ollama's ``qwen3.5`` renderer does with thinking off.

    ``think_before_assistant`` puts the empty think block in front of every assistant turn, as
    Ollama does only for the turn being generated. Training uses it, so that each trained turn
    starts right where generation starts. The one difference from serving that remains is in
    the history: past assistant turns keep their empty think block (about 4 tokens each), where
    Ollama drops it. Removing it would need one sequence per assistant turn, about ten times
    the training tokens.
    """
    sb = []
    system = messages[0] if messages and messages[0]["role"] == "system" else None
    if tools:
        sb.append(f"{IM_START}system\n# Tools\n\nYou have access to the following functions:")
        sb.append("\n\n<tools>")
        for tool in tools:
            sb.append("\n" + tool_json(tool))
        sb.append(TOOL_POSTAMBLE)
        if system and (content := (system.get("content") or "").strip()):
            sb.append("\n\n" + content)
        sb.append(IM_END + "\n")
    elif system:
        sb.append(f"{IM_START}system\n{(system.get('content') or '').strip()}{IM_END}\n")

    for i, m in enumerate(messages):
        role = m["role"]
        content = (m.get("content") or "").strip()
        if role == "user" or (role == "system" and i != 0):
            sb.append(f"{IM_START}{role}\n{content}{IM_END}\n")
        elif role == "assistant" and m.get("raw") is not None:
            # The reply as generated (raw-completion rollouts): what the model saw and wrote.
            head = f"{IM_START}assistant\n" + (EMPTY_THINK if think_before_assistant else "")
            sb.append(head + m["raw"] + IM_END + "\n")
        elif role == "assistant":
            if "</think>" in content:  # Ollama strips tagged reasoning from past turns
                content = content.split("</think>", 1)[1].lstrip("\n")
            head = f"{IM_START}assistant\n" + (EMPTY_THINK if think_before_assistant else "")
            sb.append(head + content)
            for j, call in enumerate(m.get("tool_calls") or []):
                if j == 0:
                    if content.strip():
                        sb.append("\n\n")
                else:
                    sb.append("\n")
                sb.append(f"<tool_call>\n<function={call['function']['name']}>\n")
                for name, value in _arguments(call).items():
                    sb.append(f"<parameter={name}>\n{_argument(value)}\n</parameter>\n")
                sb.append("</function>\n</tool_call>")
            sb.append(IM_END + "\n")
        elif role == "tool":
            if i == 0 or messages[i - 1]["role"] != "tool":
                sb.append(f"{IM_START}user")
            sb.append(f"\n<tool_response>\n{content}\n</tool_response>")
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                sb.append(IM_END + "\n")
    if add_generation_prompt:
        sb.append(f"{IM_START}assistant\n{EMPTY_THINK}")
    return "".join(sb)

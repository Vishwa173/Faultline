"""Agent tools. Each tool validates its own arguments and enforces its own safety checks.

A tool declares its arguments as a Pydantic model. The same model produces the JSON schema the
model sees and validates the arguments the model sends, so the two cannot drift apart.
"""

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

from faultline.executors import ExecResult, Executor


class ToolError(Exception):
    """A tool call failed in a way the model can correct. The message is returned to it."""


class ToolArgs(BaseModel):
    """Base class for tool arguments. Unknown arguments are ignored."""

    model_config = ConfigDict(str_strip_whitespace=True)


def _strip_titles(schema: Any) -> Any:
    """Remove the "title" keys Pydantic adds: the model does not need them, and every token of
    the schema is sent on every call."""
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if key == "properties":
            # Keys here are argument names, one of which could itself be "title".
            cleaned[key] = {name: _strip_titles(prop) for name, prop in value.items()}
        else:
            cleaned[key] = _strip_titles(value)
    return cleaned


def _inline_refs(schema: Any, defs: dict[str, Any] | None = None) -> Any:
    """Replace ``$ref`` pointers with the definitions they name and drop ``$defs``.

    Pydantic places nested models in ``$defs``; small models and some servers handle references
    poorly, so the schema the model reads is fully expanded.
    """
    if defs is None and isinstance(schema, dict):
        defs = schema.get("$defs", {})
    if isinstance(schema, list):
        return [_inline_refs(item, defs) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return _inline_refs(defs[name], defs)  # type: ignore[index]
    return {k: _inline_refs(v, defs) for k, v in schema.items() if k != "$defs"}


def format_validation_errors(error: ValidationError) -> str:
    problems = []
    for e in error.errors(include_url=False):
        location = ".".join(str(part) for part in e["loc"]) or "arguments"
        problems.append(f"{location}: {e['msg']}")
    return "invalid arguments: " + "; ".join(problems)


def function_schema(name: str, description: str, args: type[BaseModel]) -> dict[str, Any]:
    """A tool definition in the OpenAI function-calling format, built from a Pydantic model."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _strip_titles(_inline_refs(args.model_json_schema())),
        },
    }


class Tool[A: ToolArgs]:
    name: ClassVar[str]
    description: ClassVar[str]
    Args: type[A]

    @property
    def schema(self) -> dict[str, Any]:
        """The tool definition in the OpenAI function-calling format."""
        return function_schema(self.name, self.description, self.Args)

    def run(self, args: dict[str, Any], executor: Executor) -> str:
        try:
            parsed = self.Args.model_validate(args)
        except ValidationError as e:
            raise ToolError(format_validation_errors(e)) from None
        return self.execute(parsed, executor)

    def execute(self, args: A, executor: Executor) -> str:
        raise NotImplementedError


def format_result(result: ExecResult, timeout: float) -> str:
    """Render a command result for the model: stdout, then stderr, then any abnormal exit."""
    parts = []
    if result.stdout.strip():
        parts.append(result.stdout.rstrip())
    if result.stderr.strip():
        parts.append(f"[stderr]\n{result.stderr.rstrip()}")
    if result.timed_out:
        parts.append(f"[timed out after {timeout:g}s; output may be partial]")
    elif result.returncode != 0:
        parts.append(f"[exit code {result.returncode}]")
    return "\n".join(parts) or f"(no output, exit code {result.returncode})"


def default_tools() -> dict[str, Tool]:
    from faultline.tools.read_file import ReadFile
    from faultline.tools.run_command import RunCommand
    from faultline.tools.search_logs import SearchLogs
    from faultline.tools.snapshot import SystemSnapshot
    from faultline.tools.submit import SubmitDiagnosis

    tools: list[Tool] = [
        SystemSnapshot(),
        RunCommand(),
        SearchLogs(),
        ReadFile(),
        SubmitDiagnosis(),
    ]
    return {t.name: t for t in tools}

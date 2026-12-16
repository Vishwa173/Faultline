"""Agent tools. Each tool validates its own arguments and enforces its own safety checks.

A tool declares its arguments as a Pydantic model. The same model produces the JSON schema the
model sees and validates the arguments the model sends, so the two cannot drift apart.
"""

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

from faultline.executors import Executor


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


def _format_errors(error: ValidationError) -> str:
    problems = []
    for e in error.errors(include_url=False):
        location = ".".join(str(part) for part in e["loc"]) or "arguments"
        problems.append(f"{location}: {e['msg']}")
    return "invalid arguments: " + "; ".join(problems)


class Tool[A: ToolArgs]:
    name: ClassVar[str]
    description: ClassVar[str]
    Args: type[A]

    @property
    def schema(self) -> dict[str, Any]:
        """The tool definition in the OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _strip_titles(self.Args.model_json_schema()),
            },
        }

    def run(self, args: dict[str, Any], executor: Executor) -> str:
        try:
            parsed = self.Args.model_validate(args)
        except ValidationError as e:
            raise ToolError(_format_errors(e)) from None
        return self.execute(parsed, executor)

    def execute(self, args: A, executor: Executor) -> str:
        raise NotImplementedError


def default_tools() -> dict[str, Tool]:
    from faultline.tools.read_file import ReadFile
    from faultline.tools.run_command import RunCommand

    tools: list[Tool] = [RunCommand(), ReadFile()]
    return {t.name: t for t in tools}

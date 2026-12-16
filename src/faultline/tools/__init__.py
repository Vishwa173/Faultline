"""Agent tools. Each tool validates its own arguments and enforces its own safety checks."""

from typing import Any, ClassVar

from faultline.executors import Executor


class ToolError(Exception):
    """A tool call failed in a way the model can correct. The message is returned to it."""


class Tool:
    name: ClassVar[str]
    description: ClassVar[str]
    parameters: ClassVar[dict[str, Any]]

    @property
    def schema(self) -> dict[str, Any]:
        """The tool definition in the OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, args: dict[str, Any], executor: Executor) -> str:
        raise NotImplementedError


def get_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"missing required string argument {key!r}")
    return value


def get_int(args: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = args.get(key, default)
    if value is None:
        return default
    # Models sometimes send numbers as strings; accept "50" but not "fifty".
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"argument {key!r} must be an integer")
    if not lo <= value <= hi:
        raise ToolError(f"argument {key!r} must be between {lo} and {hi}")
    return value


def default_tools() -> dict[str, Tool]:
    from faultline.tools.read_file import ReadFile
    from faultline.tools.run_command import RunCommand

    tools: list[Tool] = [RunCommand(), ReadFile()]
    return {t.name: t for t in tools}

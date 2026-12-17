"""The tool that ends a run: the model submits its structured diagnosis.

A run ends only when the model calls this tool with a valid report, never because a reply happens
to contain no tool call. A plain-text reply is therefore never mistaken for the answer, and an
answer written next to further tool calls cannot be lost.
"""

from typing import Any

from pydantic import ValidationError

from faultline.executors import Executor
from faultline.schema import Diagnosis
from faultline.tools import Tool, ToolError, format_validation_errors

SUBMIT_TOOL = "submit_diagnosis"
SUBMITTED = "Diagnosis recorded. The run is over."


class SubmitDiagnosis(Tool[Diagnosis]):
    name = SUBMIT_TOOL
    description = (
        "Submit the final diagnosis and end the run. Call it once, on its own, when one "
        "hypothesis is supported by direct evidence, or when the budget runs out (then with "
        "confidence low). Other tool calls in the same turn are not run. Invalid reports are "
        "returned with the errors to correct."
    )
    Args = Diagnosis

    def parse(self, arguments: dict[str, Any] | None) -> Diagnosis:
        """Validate a submission. Raises ``ToolError`` with a message the model can act on."""
        if arguments is None:
            raise ToolError("arguments are not a JSON object")
        try:
            return Diagnosis.model_validate(arguments)
        except ValidationError as e:
            raise ToolError(format_validation_errors(e)) from None

    def execute(self, args: Diagnosis, executor: Executor) -> str:
        return SUBMITTED

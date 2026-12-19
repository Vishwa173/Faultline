import pytest
from pydantic import ValidationError

from faultline.schema import Diagnosis, is_grounded
from faultline.tools import ToolError
from faultline.tools.submit import SubmitDiagnosis


def valid(**changes) -> dict:
    args = {
        "root_cause": "  /etc/webapp/webapp.conf sets port = 80800, outside 0-65535.  ",
        "category": "systemd",
        "evidence": [{"source": "/etc/webapp/webapp.conf:2", "quote": "port = 80800"}],
        "fix": [{"command": "sed -i 's/80800/8080/' /etc/webapp/webapp.conf", "explanation": "x"}],
        "verify": "systemctl is-active webapp",
        "confidence": "high",
    }
    return args | changes


def test_valid_diagnosis_is_parsed_and_stripped():
    d = Diagnosis.model_validate(valid())
    assert d.root_cause.startswith("/etc/webapp/webapp.conf")
    assert d.evidence[0].quote == "port = 80800"


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": "certain"},
        {"evidence": []},
        {"root_cause": "   "},
        {"verify": ""},
        {"fix": [{"command": "x"}]},
        {"evidence": [{"source": "s", "quote": "q"}] * 11},
    ],
)
def test_invalid_diagnosis_is_rejected(changes):
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(valid(**changes))


def test_fix_may_be_empty_when_the_cause_is_unknown():
    d = Diagnosis.model_validate(valid(fix=[], confidence="low"))
    assert "none proposed" in d.to_markdown()


def test_submit_parse_reports_every_problem_in_one_message():
    with pytest.raises(ToolError) as e:
        SubmitDiagnosis().parse(valid(confidence="certain", evidence=[]))
    message = str(e.value)
    assert message.startswith("invalid arguments: ")
    assert "evidence" in message and "confidence" in message


def test_submit_parse_rejects_arguments_that_are_not_an_object():
    with pytest.raises(ToolError, match="not a JSON object"):
        SubmitDiagnosis().parse(None)


def test_markdown_lists_every_section_and_marks_ungrounded_evidence():
    d = Diagnosis.model_validate(valid())
    text = d.to_markdown(grounded=[False])
    for heading in ("**Root cause:**", "**Evidence:**", "**Fix:**", "**Verify:**", "high"):
        assert heading in text
    assert "*(not found in tool output)*" in text
    assert "not found" not in d.to_markdown(grounded=[True])


@pytest.mark.parametrize(
    "quote",
    [
        "port = 80800",
        "port  =\n80800",  # whitespace differs
        '"port = 80800"',  # quoted
        "2| port = 80800",  # read_file line prefix included
        "invalid literal for int() with base 10: ...",  # trailing ellipsis
    ],
)
def test_grounded_quotes(quote):
    outputs = [
        "/etc/webapp/webapp.conf: lines 1-3 of 3\n1| [server]\n2| port = 80800",
        "ValueError: invalid literal for int() with base 10: 'x'",
    ]
    assert is_grounded(quote, outputs)


@pytest.mark.parametrize("quote", ["port = 8080 ", "Port = 80800", "", "...", "listen 80"])
def test_ungrounded_quotes(quote):
    assert not is_grounded(quote, ["2| port = 80800"])

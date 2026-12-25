"""The Ollama ``qwen3.5`` renderer port: exact strings for each rule that changes tokens."""

from faultline.train.render import EMPTY_THINK, render, tool_json
from faultline.train.sft import render as sft_render
from faultline.train.sft_data import assistant_spans

TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file <safely> & quickly",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "absolute path"},
                "max_lines": {"type": "integer", "minimum": 1, "maximum": 500},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


def call(name, arguments):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


def test_tool_json_uses_go_field_order_escaping_and_sorted_extras():
    assert tool_json(TOOL) == (
        '{"type": "function", "function": {"name": "read_file", '
        '"description": "Read a file \\u003csafely\\u003e \\u0026 quickly", '
        '"parameters": {"type": "object", "required": ["path"], "properties": {'
        '"path": {"type": "string", "description": "absolute path"}, '
        '"max_lines": {"type": "integer", "maximum": 500, "minimum": 1}}, '
        '"additionalProperties": false}}}'
    )


def test_spaces_are_not_added_inside_strings():
    tool = {"type": "function", "function": {"name": "f", "description": "a:b, c"}}
    assert '"description": "a:b, c"' in tool_json(tool)


def test_system_turn_holds_tools_then_the_system_prompt():
    text = render([{"role": "system", "content": "  Be careful.\n"}], [TOOL])
    assert text.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following")
    assert "\n<tools>\n" + tool_json(TOOL) + "\n</tools>\n" in text
    assert text.endswith("</IMPORTANT>\n\nBe careful.<|im_end|>\n")


def test_without_tools_the_system_turn_is_plain():
    assert render([{"role": "system", "content": "hi"}], []) == "<|im_start|>system\nhi<|im_end|>\n"


def test_past_assistant_turns_have_no_think_block_unless_asked():
    msgs = [
        {"role": "user", "content": "why?"},
        {"role": "assistant", "content": "Because."},
    ]
    assert render(msgs, []) == (
        "<|im_start|>user\nwhy?<|im_end|>\n<|im_start|>assistant\nBecause.<|im_end|>\n"
    )
    assert render(msgs, [], think_before_assistant=True).endswith(
        "<|im_start|>assistant\n" + EMPTY_THINK + "Because.<|im_end|>\n"
    )


def test_generation_prompt_carries_the_empty_think_block():
    text = render([{"role": "user", "content": "q"}], [], add_generation_prompt=True)
    assert text.endswith("<|im_start|>assistant\n" + EMPTY_THINK)


def test_tagged_reasoning_is_stripped_from_past_turns():
    msgs = [{"role": "assistant", "content": "<think>\nhmm\n</think>\n\nAnswer."}]
    assert render(msgs, []) == "<|im_start|>assistant\nAnswer.<|im_end|>\n"


def test_tool_call_arguments_strings_raw_objects_compact_go_json():
    args = '{"command": "ls -la /etc/", "opts": {"b": true, "a": [1, 2.0]}, "n": 3}'
    msgs = [{"role": "assistant", "content": "Checking.", "tool_calls": [call("run", args)]}]
    assert render(msgs, []) == (
        "<|im_start|>assistant\nChecking.\n\n<tool_call>\n<function=run>\n"
        "<parameter=command>\nls -la /etc/\n</parameter>\n"
        '<parameter=opts>\n{"a":[1,2],"b":true}\n</parameter>\n'
        "<parameter=n>\n3\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n"
    )


def test_calls_without_text_and_several_calls():
    msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call("a", {"x": False}), call("b", {"y": None})],
        }
    ]
    assert render(msgs, []) == (
        "<|im_start|>assistant\n<tool_call>\n<function=a>\n<parameter=x>\nfalse\n</parameter>\n"
        "</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=y>\nnull\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>\n"
    )


def test_consecutive_tool_results_share_one_user_turn():
    msgs = [
        {"role": "tool", "content": "one"},
        {"role": "tool", "content": " two "},
        {"role": "user", "content": "next"},
    ]
    assert render(msgs, []) == (
        "<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n"
        "</tool_response><|im_end|>\n<|im_start|>user\nnext<|im_end|>\n"
    )


def test_training_text_trains_only_what_the_model_generates():
    record = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "broken"},
            {"role": "assistant", "content": "", "tool_calls": [call("read_file", {"path": "/x"})]},
            {"role": "tool", "content": "data"},
            {"role": "assistant", "content": "Done."},
        ],
        "tools": [TOOL],
    }
    text = sft_render(record)
    trained = [text[a:b] for a, b in assistant_spans(text)]
    assert trained == [
        "<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n</function>\n"
        "</tool_call><|im_end|>",
        "Done.<|im_end|>",
    ]
    # The first trained turn follows exactly the prompt Ollama sends when generating it; later
    # ones differ from it only by the empty think block kept in past assistant turns.
    first = render(record["messages"][:2], [TOOL], add_generation_prompt=True)
    assert text.startswith(first)
    later = render(record["messages"][:4], [TOOL], add_generation_prompt=True)
    head = text[: text.rindex("<|im_start|>assistant\n")] + "<|im_start|>assistant\n"
    assert head.replace(EMPTY_THINK, "") + EMPTY_THINK == later

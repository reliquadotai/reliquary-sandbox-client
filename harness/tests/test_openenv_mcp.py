"""openenv-mcp@1: an MCP env server's own tools shown as functions, each call sent as the env's `step` action.

2026-12-14: on 30 designworld tasks x 4, Qwen3.5-9B's first call fit the env in 49/120 under openenv-step@1 (step as
an open object), 62/120 under @2 (step with the action schema as parameters: the model still wrapped its call in the
action's own `arguments`), and 120/120 with the env's tools shown as functions.
"""

from __future__ import annotations

import json
import os

import pytest
from reliquary_harness.spec import (
    OPENENV_MCP_V1,
    OPENENV_MCP_VL_V1,
    OPENENV_STEP_V1,
    get_spec,
    mcp_tool_specs,
)

TOOLS = [
    {"name": "view_reference", "description": "Show the target design.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "add_text", "description": "Add a text box.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["text"],
                     "properties": {"text": {"type": "string"}, "x": {"anyOf": [{"type": "number"}, {"type": "integer"}]},
                                    "font": {"$ref": "#/$defs/Font"}},
                     "$defs": {"Font": {"type": "string"}}}},
]


def test_the_mcp_harness_shows_the_envs_tools_as_functions():
    assert get_spec("openenv-mcp", "1") is OPENENV_MCP_V1 and OPENENV_MCP_V1.family == "openenv"
    shown = OPENENV_MCP_V1.tool_specs(("step",), parameters=TOOLS)
    assert [t["function"]["name"] for t in shown] == ["view_reference", "add_text"]
    add = shown[1]["function"]
    assert add["description"] == "Add a text box." and add["parameters"]["required"] == ["text"]
    assert add["parameters"]["properties"]["font"] == {"type": "string"} and "$defs" not in add["parameters"]
    assert OPENENV_MCP_V1.tool_set(("step",)) == ("step",)
    assert "tools" in OPENENV_MCP_V1.system_prompt_for(("step",))
    assert OPENENV_MCP_VL_V1.observation["images"] and OPENENV_MCP_VL_V1.actions["mode"] == "mcp"
    assert OPENENV_MCP_V1.digest != OPENENV_STEP_V1.digest


@pytest.mark.parametrize("tools", [None, [], [{"name": "a"}], [TOOLS[0], TOOLS[0]],
                                   [{"name": "step", "inputSchema": {"type": "object"}}],
                                   [{"name": "a b", "inputSchema": {"type": "object"}}]])
def test_the_mcp_harness_needs_named_tools_with_object_schemas(tools):
    with pytest.raises(ValueError, match="MCP tools"):
        mcp_tool_specs(tools)


TOKENIZER = os.environ.get("RELIQUARY_TEST_QWEN35_TOKENIZER")


@pytest.mark.skipif(not TOKENIZER, reason="set RELIQUARY_TEST_QWEN35_TOKENIZER to a Qwen3.5 tokenizer directory")
def test_a_call_to_an_env_tool_runs_as_its_step_action():
    from reliquary_harness.qwen import load_turn_renderer

    r = load_turn_renderer(TOKENIZER, tools=("step",), spec=OPENENV_MCP_V1, tool_parameters=TOOLS)
    prompt = r.initial_ids("Recreate the design.")
    text = ("<think>\nLook first.\n</think>\n\n<tool_call>\n<function=add_text>\n<parameter=text>\nHello\n</parameter>\n"
            "<parameter=x>\n10\n</parameter>\n</function>\n</tool_call><|im_end|>")
    ids = r._tokenizer.encode(text, add_special_tokens=False)
    ((name, arguments),) = r.tool_calls(ids, prompt)
    assert name == "step"
    assert json.loads(arguments) == {"type": "call_tool", "tool_name": "add_text",
                                     "arguments": {"text": "Hello", "x": 10}}
    other = r._tokenizer.encode("<tool_call>\n<function=view_reference>\n</function>\n</tool_call><|im_end|>",
                                add_special_tokens=False)
    assert [json.loads(a) for _, a in r.tool_calls(other, prompt)] == [
        {"type": "call_tool", "tool_name": "view_reference", "arguments": {}}]
    unknown = r._tokenizer.encode("<tool_call>\n<function=rm_rf>\n</function>\n</tool_call><|im_end|>",
                                  add_special_tokens=False)
    # A tool the env does not have still goes to the env, which answers it with its own error.
    assert [json.loads(a)["tool_name"] for _, a in r.tool_calls(unknown, prompt)] == ["rm_rf"]


def test_mcp_vl_v2_shows_the_images_an_mcp_tool_returns():
    # designworld's view_reference/view_canvas answer MCP ImageContent ({"type","data","mimeType","annotations"}):
    # under openenv-mcp-vl@1 it is text (~15-60k tokens of base64 per call), under @2 an image.
    from reliquary_harness.images import split_images
    from reliquary_harness.spec import OPENENV_MCP_VL_V2

    assert get_spec("openenv-mcp-vl", "2") is OPENENV_MCP_VL_V2
    assert OPENENV_MCP_VL_V2.digest != OPENENV_MCP_VL_V1.digest
    image = {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png", "annotations": None}
    text = json.dumps({"observation": {"result": {"content": [{"type": "text", "text": "canvas"}, image]}},
                      "reward": 0, "done": False})
    stripped, images = split_images(text, mcp=True)
    assert images == ["data:image/png;base64,iVBORw0KGgo="] and "<image 1>" in stripped and "iVBOR" not in stripped
    assert split_images(text) == (text, [])  # @1 reads it as text, as before


def test_an_mcp_image_of_another_shape_stays_text():
    from reliquary_harness.images import split_images

    for odd in ({"type": "image", "data": "QQ==", "mimeType": "text/plain"},
                {"type": "image", "data": "QQ==", "mimeType": "image/png", "extra": 1},
                {"type": "image", "data": 3, "mimeType": "image/png"}):
        text = json.dumps({"content": [odd]})
        assert split_images(text, mcp=True) == (text, [])

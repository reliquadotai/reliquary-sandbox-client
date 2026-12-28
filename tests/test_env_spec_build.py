"""The env spec (`reliquary-env/1`) built from a frozen task line (gateway at open, envhub at order time)."""

import copy
import json

import pytest
from reliquary_harness.spec import BASH_TOOL, EDIT_TOOL, STEP_TOOL_V2, task_parameters

from reliquary_sandbox.env_spec import ENV_SPEC_FORMAT, check_env_spec
from reliquary_sandbox.env_spec_build import build_env_spec, build_env_spec_explained

PIXEL = "data:image/png;base64,iVBORw0KGgo="

MCP_TOOLS = [
    {"name": "view_reference", "description": "Show the target design.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "add_text", "description": "Add a text box.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["text"],
                     "properties": {"text": {"type": "string"},
                                    "font": {"$ref": "#/$defs/Font"}},
                     "$defs": {"Font": {"type": "string"}}}},
]

ACTION_SCHEMA = {"type": "object", "required": ["amount"],
                 "properties": {"amount": {"type": "integer"}, "how": {"$ref": "#/$defs/How"}},
                 "$defs": {"How": {"type": "string", "enum": ["add", "sub"]}}}


def openenv(**fields):
    body = {"format": "openenv", "key": "seed-4", "index": 0, "workdir": "/app",
            "command": ["python", "-m", "uvicorn", "counter_app:app"], "port": 9000,
            "reset": {"seed": 4}, "observation_sha256": "0" * 64,
            "messages": [{"role": "user", "content": "reach 10"}], "content_sha256": "1" * 64}
    body.update(fields)
    return body


def designworld():
    return openenv(key="dw-3", mcp_tools=MCP_TOOLS, messages=[
        {"role": "user", "content": f"Recreate this poster:\n{PIXEL}\nThen stop."}])


def harbor(**fields):
    body = {"format": "harbor", "key": "fix-bug", "index": 0, "name": "fix-bug",
            "messages": [{"role": "user", "content": "Fix the bug in /app."}], "workdir": "/app",
            "content_sha256": "d" * 64}
    body.update(fields)
    return body


def test_an_mcp_task_offers_its_tools_routed_through_mcp():
    spec, routes = build_env_spec(designworld())
    assert check_env_spec(spec) is spec
    assert spec["format"] == ENV_SPEC_FORMAT and spec["instructions"] == ""
    assert spec["functions"] == [
        {"name": "view_reference", "description": "Show the target design.",
         "parameters": task_parameters(MCP_TOOLS[0]["inputSchema"])},
        {"name": "add_text", "description": "Add a text box.",
         "parameters": task_parameters(MCP_TOOLS[1]["inputSchema"])},
    ]
    assert "$ref" not in str(spec["functions"])
    assert routes == {"view_reference": "mcp", "add_text": "mcp"}


def test_a_step_task_offers_step_with_its_inlined_action_schema():
    spec, routes = build_env_spec(openenv(action_schema=ACTION_SCHEMA))
    (step,) = spec["functions"]
    assert step == {"name": "step", "description": STEP_TOOL_V2["function"]["description"],
                    "parameters": task_parameters(ACTION_SCHEMA)}
    assert step["parameters"]["properties"]["how"] == {"type": "string", "enum": ["add", "sub"]}
    assert routes == {"step": "step"}
    assert spec["first_message"] == [{"type": "text", "text": "reach 10"}]
    assert spec["modalities"] == ["text"]

    spec, routes = build_env_spec(openenv())  # no action schema: the open object
    assert spec["functions"] == [{"name": "step", "description": STEP_TOOL_V2["function"]["description"],
                                  "parameters": STEP_TOOL_V2["function"]["parameters"]}]
    assert routes == {"step": "step"}


def test_a_harbor_task_offers_bash_and_edit_routed_through_exec():
    spec, routes = build_env_spec(harbor())
    assert check_env_spec(spec) is spec
    assert spec["functions"] == [BASH_TOOL["function"], EDIT_TOOL["function"]]
    assert routes == {"bash": "exec", "edit": "exec"}
    assert spec["first_message"] == [{"type": "text", "text": "Fix the bug in /app."}]

    spec, routes = build_env_spec(harbor(), tools=("bash",))  # legacy tools without edit
    assert spec["functions"] == [BASH_TOOL["function"]] and routes == {"bash": "exec"}

    verifiers = {k: v for k, v in harbor().items() if k != "format"}  # a verifiers declaration
    spec, routes = build_env_spec(verifiers)
    assert [f["name"] for f in spec["functions"]] == ["bash", "edit"]
    assert routes == {"bash": "exec", "edit": "exec"}


def test_the_prompts_data_uris_become_image_blocks_in_the_first_message():
    spec, _ = build_env_spec(designworld())
    assert spec["first_message"] == [{"type": "text", "text": "Recreate this poster:\n"},
                                     {"type": "image", "data": PIXEL},
                                     {"type": "text", "text": "\nThen stop."}]
    assert spec["modalities"] == ["image", "text"]


@pytest.mark.parametrize("messages", [
    None,
    [],
    [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
    [{"role": "system", "content": "a"}],
    [{"role": "user", "content": [{"type": "text", "text": "a"}]}],
    [{"role": "user", "content": ""}],
])
def test_a_task_without_one_user_turn_has_no_env_spec(messages):
    task = harbor(messages=messages)
    if messages is None:
        del task["messages"]
    assert build_env_spec(task) is None


def test_a_task_whose_schemas_do_not_read_has_no_env_spec():
    assert build_env_spec(openenv(action_schema={"type": "string"})) is None
    bad = copy.deepcopy(MCP_TOOLS)
    bad[1]["name"] = "view_reference"
    assert build_env_spec(openenv(mcp_tools=bad)) is None


def _fanning_schema(fan: int, levels: int) -> dict:
    """A small schema whose `$ref`s inline to fan**levels copies of the leaf."""
    defs = {"L0": {"type": "string"}}
    for level in range(1, levels + 1):
        defs[f"L{level}"] = {"anyOf": [{"$ref": f"#/$defs/L{level - 1}"} for _ in range(fan)]}
    return {"type": "object", "properties": {"x": {"$ref": f"#/$defs/L{levels}"}}, "$defs": defs}


def test_an_exponentially_expanding_schema_is_refused_before_it_is_inlined(monkeypatch):
    import time

    from reliquary_harness import spec as harness_spec

    calls = []
    monkeypatch.setattr(harness_spec, "_inline", lambda *a, **k: calls.append(1) or {})
    schema = _fanning_schema(fan=10, levels=12)  # 10**12 leaves: never finishes if inlined
    assert len(json.dumps(schema)) < 4096
    start = time.monotonic()
    assert build_env_spec(openenv(action_schema=schema)) is None
    tools = [{"name": "blow", "description": "", "inputSchema": schema}]
    built, reason = build_env_spec_explained(openenv(mcp_tools=tools))
    assert built is None and "bytes" in reason
    assert time.monotonic() - start < 2 and calls == []


def test_a_modest_expansion_still_builds():
    spec, _ = build_env_spec(openenv(action_schema=_fanning_schema(fan=2, levels=4)))
    assert "$ref" not in json.dumps(spec)


def test_the_size_budget_is_shared_by_all_mcp_tools(monkeypatch):
    from reliquary_sandbox import env_spec_build

    monkeypatch.setattr(env_spec_build, "MAX_ENV_SPEC_BYTES", 20_000)
    schema = _fanning_schema(fan=2, levels=9)  # ~ 512 leaves of ~17 bytes: under the cap alone
    one = [{"name": "t0", "description": "", "inputSchema": schema}]
    assert build_env_spec(openenv(mcp_tools=one)) is not None
    many = [{"name": f"t{i}", "description": "", "inputSchema": schema} for i in range(4)]
    assert build_env_spec(openenv(mcp_tools=many)) is None


def test_a_recursive_ref_has_no_env_spec():
    schema = {"type": "object", "properties": {"n": {"$ref": "#/$defs/Node"}},
              "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}}}
    built, reason = build_env_spec_explained(openenv(action_schema=schema))
    assert built is None and "recursive" in reason


def test_any_exception_while_building_gives_no_env_spec(monkeypatch):
    from reliquary_sandbox import env_spec_build

    def boom(_text):
        raise MemoryError("synthetic")

    monkeypatch.setattr(env_spec_build, "blocks_from_text", boom)
    built, reason = build_env_spec_explained(harbor())
    assert built is None and "MemoryError" in reason

    deep: dict = {"type": "string"}
    for _ in range(5000):
        deep = {"anyOf": [deep]}
    monkeypatch.undo()
    assert build_env_spec(openenv(action_schema={"type": "object", "properties": {"d": deep}})) is None


def test_too_many_mcp_tools_is_refused_up_front():
    tools = [{"name": f"t{i}", "description": "", "inputSchema": {"type": "object"}} for i in range(257)]
    built, reason = build_env_spec_explained(openenv(mcp_tools=tools))
    assert built is None and "256" in reason


def test_the_reason_names_why_a_task_has_no_env_spec():
    built, reason = build_env_spec_explained(harbor(messages=[]))
    assert built is None and "one user turn" in reason
    built, reason = build_env_spec_explained(harbor())
    assert built is not None and reason is None


# -- control tools: tools that would switch the episode's task are never offered -----------------------------------

def _tool(name):
    return {"name": name, "description": "", "inputSchema": {"type": "object", "properties": {}}}


def test_a_designworld_shaped_version_offers_no_start_task():
    from reliquary_sandbox.env_spec_build import DEFAULT_CONTROL_TOOLS

    tools = [_tool("start_task"), _tool("get_task")] + MCP_TOOLS
    spec, routes = build_env_spec(openenv(mcp_tools=tools))
    names = [f["name"] for f in spec["functions"]]
    assert names == ["get_task", "view_reference", "add_text"]
    assert "start_task" not in routes and "start_task" in DEFAULT_CONTROL_TOOLS


def test_every_default_control_tool_is_dropped():
    from reliquary_sandbox.control_tools import DEFAULT_CONTROL_TOOLS

    assert DEFAULT_CONTROL_TOOLS == ("start_task", "reset", "reset_task", "load_task", "set_task", "select_task",
                                     "new_task", "next_task")
    spec, routes = build_env_spec(openenv(mcp_tools=[_tool(n) for n in DEFAULT_CONTROL_TOOLS] + MCP_TOOLS))
    assert sorted(routes) == ["add_text", "view_reference"]


def test_a_version_declaring_its_control_tools_replaces_the_default():
    tools = [_tool("switch_level"), _tool("start_task")] + MCP_TOOLS
    spec, routes = build_env_spec(openenv(mcp_tools=tools), control_tools=["switch_level"])
    assert sorted(routes) == ["add_text", "start_task", "view_reference"]
    spec, routes = build_env_spec(openenv(mcp_tools=tools), control_tools=[])
    assert "switch_level" in routes and "start_task" in routes


def test_control_tools_are_dropped_before_the_tool_count():
    tools = [_tool(f"t{i}") for i in range(256)] + [_tool("start_task")]
    built, reason = build_env_spec_explained(openenv(mcp_tools=tools))
    assert built is not None, reason


def test_a_version_whose_tools_are_all_control_tools_has_no_env_spec():
    built, reason = build_env_spec_explained(openenv(mcp_tools=[_tool("start_task")]))
    assert built is None and reason


def test_bad_control_tools_give_no_env_spec_never_raise():
    for bad in ("start_task", [1], [""], ["x" * 129]):
        built, reason = build_env_spec_explained(openenv(mcp_tools=MCP_TOOLS), control_tools=bad)
        assert built is None and "control_tools" in reason


def test_control_tools_do_not_touch_a_step_or_shell_task():
    assert build_env_spec(openenv(action_schema=ACTION_SCHEMA), control_tools=["step"])[1] == {"step": "step"}
    assert sorted(build_env_spec(harbor(), control_tools=["bash"])[1]) == ["bash", "edit"]


CHECK = {"name": "check", "description": "Tells how close the answer is.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
                        "additionalProperties": False}}


def verifiers_task(**fields):
    return {k: v for k, v in harbor(**fields).items() if k != "format"}


def test_a_verifiers_task_offers_its_own_tools_routed_to_the_task():
    spec, routes = build_env_spec(verifiers_task(tools=[CHECK]))
    assert [f["name"] for f in spec["functions"]] == ["bash", "edit", "check"]
    assert spec["functions"][2] == CHECK
    assert routes == {"bash": "exec", "edit": "exec", "check": "task"}
    assert build_env_spec(verifiers_task(tools=[]))[1] == {"bash": "exec", "edit": "exec"}


@pytest.mark.parametrize("tools, reason", [
    ([{**CHECK, "name": "bash"}], "as another function"),
    ([{**CHECK, "extra": 1}], "{name, description, parameters}"),
    ([CHECK, CHECK], "as another function"),
    ([{**CHECK, "name": "a b"}], "env spec does not read"),
    ({"check": CHECK}, "not a list"),
    ([CHECK] * 255, "not a list of at most 256"),
])
def test_tools_a_session_cannot_offer_give_no_env_spec(tools, reason):
    built, why = build_env_spec_explained(verifiers_task(tools=tools))
    assert built is None and reason in why, why


def test_only_a_verifiers_task_declares_tools():
    built, why = build_env_spec_explained(harbor(tools=[CHECK]))
    assert built is None and "only a verifiers task" in why

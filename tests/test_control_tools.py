"""Control tools: an env's tools that switch or reset its task, never offered to nor run for the agent."""

import pytest

from reliquary_sandbox.control_tools import (
    DEFAULT_CONTROL_TOOLS,
    check_control_tools,
    control_call,
    without_control_tools,
)
from reliquary_sandbox.episode_task import SandboxTask


def test_check_control_tools():
    assert check_control_tools(None) is None
    assert check_control_tools([]) == ()
    assert check_control_tools(["switch_level", "start_task"]) == ("switch_level", "start_task")
    for bad in ("start_task", [1], [""], ["a", "a"], ["x" * 129], [f"t{i}" for i in range(65)], {"a": 1}):
        with pytest.raises(ValueError, match="control_tools"):
            check_control_tools(bad)


def test_a_call_tool_action_naming_a_control_tool_is_a_control_call():
    assert control_call({"type": "call_tool", "tool_name": "start_task", "arguments": {}}) == "start_task"
    assert control_call({"type": "call_tool", "tool_name": "view_canvas", "arguments": {}}) is None
    assert control_call({"type": "call_tool", "tool_name": "switch_level"}, ["switch_level"]) == "switch_level"
    assert control_call({"type": "call_tool", "tool_name": "start_task"}, ["switch_level"]) is None
    assert control_call({"type": "list_tools"}) is None
    assert control_call({"amount": 3}) is None
    assert control_call("start_task") is None


def test_without_control_tools_keeps_the_others_in_order():
    tools = [{"name": "a"}, {"name": "start_task"}, {"name": "b"}, "junk"]
    assert without_control_tools(tools) == [{"name": "a"}, {"name": "b"}, "junk"]
    assert without_control_tools(tools, ["a"]) == [{"name": "start_task"}, {"name": "b"}, "junk"]
    assert without_control_tools(None) is None


def test_a_sandbox_task_refuses_the_default_control_tools_unless_told():
    def noop(*_):
        return None

    task = SandboxTask(image="r@sha256:" + "0" * 64, workdir="/app", tools=("step",), prepare=noop, extract=noop,
                       grade=noop)
    assert task.control_tools == DEFAULT_CONTROL_TOOLS

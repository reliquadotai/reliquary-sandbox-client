"""Control tools: an env's tools that switch or reset its task (an MCP env's `start_task`).

Grading scores whatever task the env holds at the end, so an agent that loads another task would pick what it is
graded on. A version names its control tools (its record's `control_tools`); one that names none gets
`DEFAULT_CONTROL_TOOLS`. They are never offered (`env_spec_build`, a legacy job's `mcp_tools`) and the gateway
refuses any call to one before it reaches the env. Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["DEFAULT_CONTROL_TOOLS", "MAX_CONTROL_TOOLS", "check_control_tools", "control_call", "control_set",
           "without_control_tools"]

DEFAULT_CONTROL_TOOLS: tuple[str, ...] = (
    "start_task", "reset", "reset_task", "load_task", "set_task", "select_task", "new_task", "next_task")
MAX_CONTROL_TOOLS = 64
MAX_NAME_CHARS = 128


def check_control_tools(value: Any) -> tuple[str, ...] | None:
    """A version's declared `control_tools` (None: not declared), or ValueError."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("control_tools is a list of tool names")
    if len(value) > MAX_CONTROL_TOOLS:
        raise ValueError(f"control_tools names at most {MAX_CONTROL_TOOLS} tools")
    if not all(isinstance(name, str) and 0 < len(name) <= MAX_NAME_CHARS for name in value):
        raise ValueError(f"control_tools are names of 1 to {MAX_NAME_CHARS} characters")
    if len(set(value)) != len(value):
        raise ValueError("control_tools names each tool once")
    return tuple(value)


def control_set(control_tools: Iterable[str] | None = None) -> frozenset[str]:
    """The names refused: the version's, or the default when it declares none."""
    return frozenset(DEFAULT_CONTROL_TOOLS if control_tools is None else control_tools)


def without_control_tools(mcp_tools: Any, control_tools: Iterable[str] | None = None) -> Any:
    """`mcp_tools` (an env's tools/list) without its control tools; anything else unchanged."""
    if not isinstance(mcp_tools, (list, tuple)):
        return mcp_tools
    refused = control_set(control_tools)
    return [t for t in mcp_tools if not (isinstance(t, Mapping) and t.get("name") in refused)]


def control_call(action: Any, control_tools: Iterable[str] | None = None) -> str | None:
    """The control tool a `step` action calls (an MCP `call_tool` action naming one), else None."""
    if not isinstance(action, Mapping) or action.get("type") != "call_tool":
        return None
    name = action.get("tool_name")
    return name if isinstance(name, str) and name in control_set(control_tools) else None

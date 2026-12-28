"""The env spec (`reliquary-env/1`) of a frozen task line, and how the gateway runs each function.

A `reliquary-tools/3` session signs the spec in record 0; the routes stay with the gateway:

* an OpenEnv task with `mcp_tools`: one function per MCP tool, routed `mcp`, but for its control tools
  (`control_tools`: the version's, else `DEFAULT_CONTROL_TOOLS`), never offered;
* an OpenEnv task without: one `step` function (the task's `action_schema` as its parameters, else an
  open object), routed `step`;
* a Harbor or verifiers task: `bash`, and `edit` when its legacy tools have it, routed `exec`; a verifiers task's
  own tools (its declaration's `tools`, methods marked `@vf.tool`) after them, routed `task`.

The first message is the task's one user turn, its inline images cut out as image blocks.

The gateway builds it at open; envhub runs the same build at order time to decide whether a version
can be played native. Needs `reliquary_harness` (no dependencies of its own), imported when it runs.
Schemas are customer input: their inlined size is bounded before any `$ref` is inlined, and any
error gives no spec.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Iterable, Mapping
from typing import Any

from .control_tools import DEFAULT_CONTROL_TOOLS, check_control_tools, without_control_tools
from .env_spec import (
    ENV_SPEC_FORMAT,
    MAX_ENV_SPEC_BYTES,
    MAX_FUNCTIONS,
    blocks_from_text,
    check_env_spec,
)

__all__ = ["DEFAULT_CONTROL_TOOLS", "build_env_spec", "build_env_spec_explained"]

log = logging.getLogger(__name__)

Built = tuple[dict, dict[str, str]]


class _NoSpec(Exception):
    pass


class _Inlined:
    """Upper bound on the JSON bytes of schemas once their `$ref`s are inlined (as
    `reliquary_harness.spec._inline` does), shared across schemas, computed without inlining:
    each `$defs` entry is sized once."""

    def __init__(self, budget: int):
        self.budget = budget
        self.total = 0

    def add(self, schema: Any) -> None:
        defs = (schema.get("$defs") or schema.get("definitions") or {}) if isinstance(schema, Mapping) else {}
        self.total += self._size(schema, defs if isinstance(defs, Mapping) else {}, {}, set())
        self._check(self.total)

    def _check(self, size: int) -> None:
        if size > self.budget:
            raise _NoSpec(f"its schemas inline to more than {self.budget} bytes")

    def _size(self, node: Any, defs: Mapping, memo: dict[str, int], active: set[str]) -> int:
        if isinstance(node, Mapping):
            size = 2
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/") and ref[len("#/$defs/"):] in defs:
                name = ref[len("#/$defs/"):]
                if name in active:
                    raise _NoSpec(f"its schema has a recursive $ref ({name})")
                if name not in memo:
                    active.add(name)
                    memo[name] = self._size(defs[name], defs, memo, active)
                    active.discard(name)
                size += memo[name]
            for key, value in node.items():
                if key in ("$ref", "$defs", "definitions"):
                    continue
                size += len(json.dumps(str(key))) + 2 + self._size(value, defs, memo, active)
                self._check(size)
            return size
        if isinstance(node, list):
            size = 2
            for value in node:
                size += 1 + self._size(value, defs, memo, active)
                self._check(size)
            return size
        return len(json.dumps(node, ensure_ascii=False, default=str))


def _prompt(declared: Mapping) -> str:
    turns = declared.get("messages")
    if not isinstance(turns, list) or len(turns) != 1:
        raise _NoSpec("the task has no one user turn")
    turn = turns[0]
    if not isinstance(turn, Mapping) or turn.get("role") != "user" or not isinstance(turn.get("content"), str):
        raise _NoSpec("the task has no one user turn with string content")
    return turn["content"]


def _functions(declared: Mapping, tools: Iterable[str], control_tools: Iterable[str] | None
               ) -> tuple[list[dict[str, Any]], dict[str, str]]:
    from reliquary_harness.spec import (
        BASH_TOOL,
        EDIT_TOOL,
        STEP_TOOL_V2,
        mcp_tool_specs,
        task_parameters,
    )

    if declared.get("format") == "openenv":
        bound = _Inlined(MAX_ENV_SPEC_BYTES)
        mcp_tools = declared.get("mcp_tools")
        if mcp_tools:
            mcp_tools = without_control_tools(mcp_tools, control_tools)
            if isinstance(mcp_tools, (list, tuple)):
                if len(mcp_tools) > MAX_FUNCTIONS:
                    raise _NoSpec(f"the env has more than {MAX_FUNCTIONS} MCP tools")
                for tool in mcp_tools:
                    if isinstance(tool, Mapping) and isinstance(tool.get("inputSchema"), Mapping):
                        bound.add(tool["inputSchema"])
            functions = [dict(spec["function"]) for spec in mcp_tool_specs(mcp_tools)]
            return functions, {f["name"]: "mcp" for f in functions}
        schema = declared.get("action_schema")
        step = copy.deepcopy(STEP_TOOL_V2["function"])
        if schema:
            bound.add(schema)
            step["parameters"] = task_parameters(schema)
        return [step], {"step": "step"}
    offered = [BASH_TOOL] + ([EDIT_TOOL] if "edit" in set(tools) else [])
    functions = [copy.deepcopy(tool["function"]) for tool in offered]
    routes = {f["name"]: "exec" for f in functions}
    own = declared.get("tools")
    if own:
        if declared.get("format") not in (None, "verifiers"):
            raise _NoSpec("only a verifiers task declares its own tools")
        if not isinstance(own, list) or len(own) + len(functions) > MAX_FUNCTIONS:
            raise _NoSpec(f"its tools are not a list of at most {MAX_FUNCTIONS} functions")
        bound = _Inlined(MAX_ENV_SPEC_BYTES)
        for tool in own:
            if not isinstance(tool, Mapping) or set(tool) != {"name", "description", "parameters"}:
                raise _NoSpec("a declared tool is {name, description, parameters}")
            if tool["name"] in routes:
                raise _NoSpec(f"a declared tool is named {tool['name']!r}, as another function")
            bound.add(tool["parameters"])
            functions.append({"name": tool["name"], "description": tool["description"],
                              "parameters": copy.deepcopy(tool["parameters"])})
            routes[tool["name"]] = "task"
    return functions, routes


def build_env_spec_explained(declared: Mapping, *, tools: Iterable[str] = ("bash", "edit"),
                             control_tools: Iterable[str] | None = None) -> tuple[Built | None, str | None]:
    """(`build_env_spec`'s result, None) or (None, why the task has no env spec). Never raises."""
    try:
        try:
            control_tools = check_control_tools(control_tools)
        except ValueError as exc:
            raise _NoSpec(f"its version's {exc}") from None
        text = _prompt(declared)
        functions, routes = _functions(declared, tools, control_tools)
        first = blocks_from_text(text)
        spec = {"format": ENV_SPEC_FORMAT, "instructions": "", "functions": functions,
                "first_message": first, "modalities": sorted({block["type"] for block in first})}
        check_env_spec(spec)
    except _NoSpec as exc:
        return None, str(exc)
    except ValueError as exc:  # EnvSpecError is one
        return None, f"its env spec does not read: {exc}"
    except BaseException as exc:  # customer input: a legacy resolve must never fail on it
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None, f"building its env spec failed: {type(exc).__name__}: {exc}"[:500]
    return (spec, routes), None


def build_env_spec(declared: Mapping, *, tools: Iterable[str] = ("bash", "edit"),
                   control_tools: Iterable[str] | None = None) -> Built | None:
    """(env spec, {function: route}) for a frozen task line; None when the task has no single user turn
    with string content, or its schemas do not make a valid spec (a /3 open is then refused).
    `tools`: the task's legacy tools (`SandboxTask.tools`), which decide whether a shell task has `edit`;
    `control_tools`: its version's (None: `DEFAULT_CONTROL_TOOLS`), dropped from an MCP env's functions."""
    built, reason = build_env_spec_explained(declared, tools=tools, control_tools=control_tools)
    if built is None:
        log.debug("no env spec: %s", reason)
    return built

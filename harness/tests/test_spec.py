from __future__ import annotations

import dataclasses
import json

import pytest
from reliquary_harness import spec as spec_module
from reliquary_harness.spec import BASH_TOOL, EDIT_TOOL, canonical_json, digest_refusal
from reliquary_harness.spec import BASH_VF_B2E4E81 as SPEC
from reliquary_harness.variant import variant, variant_count, variant_index


def test_tool_sets_are_bash_or_bash_and_edit_in_any_order():
    assert SPEC.tool_specs(("bash",)) == (BASH_TOOL,)
    assert SPEC.tool_specs(["edit", "bash", "edit"]) == (BASH_TOOL, EDIT_TOOL)
    for refused in [(), ("edit",), ("bash", "search")]:
        with pytest.raises(ValueError, match="the bash harness offers bash or bash and edit"):
            SPEC.tool_specs(refused)


def test_the_canonical_spec_is_sorted_compact_utf8():
    data = canonical_json(SPEC.to_dict())
    assert data == json.dumps(json.loads(data), sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False).encode()
    assert len(SPEC.spec_sha256()) == len(SPEC.digest) == 64


def test_the_digest_moves_with_the_spec_and_with_the_code(tmp_path, monkeypatch):
    import shutil

    other = dataclasses.replace(SPEC, version="2")
    assert other.digest != SPEC.digest
    before = SPEC.digest
    copy = tmp_path / "pkg"
    shutil.copytree(spec_module._package_dir(), copy, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "qwen.py").write_bytes((copy / "qwen.py").read_bytes() + b"\n")
    monkeypatch.setattr(spec_module, "_package_dir", lambda: copy)
    assert SPEC.digest != before


def test_a_contract_pinning_another_digest_is_refused_not_judged():
    assert digest_refusal(SPEC.id, SPEC.version, SPEC.digest) is None
    assert "the contract pins" in digest_refusal(SPEC.id, SPEC.version, "f" * 64)
    assert "unknown harness" in digest_refusal(SPEC.id, "9", SPEC.digest)


def test_a_spec_without_axes_has_the_one_variant_it_is():
    assert variant_count(SPEC) == 1
    assert variant_index(SPEC, seed=b"seed", engagement="rl-lease:x:0", task_index=3) == 0
    assert variant(SPEC, 0).values == {}
    with pytest.raises(ValueError):
        variant(SPEC, 1)


def test_variants_are_drawn_in_mixed_radix_from_the_seed_alone():
    axes = {"axes": [{"name": "names", "values": ["a", "b"]}, {"name": "prompt", "values": [0, 1, 2]}]}
    spec = dataclasses.replace(SPEC, variants=axes)
    assert variant_count(spec) == 6
    assert [variant(spec, i).values for i in (0, 1, 3, 5)] == [
        {"names": "a", "prompt": 0}, {"names": "a", "prompt": 1}, {"names": "b", "prompt": 0},
        {"names": "b", "prompt": 2}]
    draws = {variant_index(spec, seed=f"s{i}", engagement="e", task_index=1) for i in range(64)}
    assert draws == set(range(6))
    again = variant_index(spec, seed="s1", engagement="e", task_index=1)
    assert again == variant_index(spec, seed=b"s1", engagement="e", task_index=1)


def test_the_openenv_harness_offers_step_alone():
    from reliquary_harness.spec import OPENENV_STEP_V1, get_spec

    spec = get_spec("openenv-step", "1")
    assert spec is OPENENV_STEP_V1 and spec.family == "openenv"
    (tool,) = spec.tool_specs(["step"])
    assert tool["function"]["name"] == "step" and tool["function"]["parameters"]["additionalProperties"] is True
    assert "step tool" in spec.system_prompt_for(["step"])
    assert spec.observation["tools_versions"] == ["reliquary-tools/2"]
    with pytest.raises(ValueError):
        spec.tool_set(["bash"])


# 2026-12-13: openenv-step@1 shows `step` with no parameters and the action's schema only in the prompt's text. On a
# designworld eval, 2898 of 3120 calls wrapped the action (`{"arguments": {...}}`, `{"action": {...}}`) and the env
# refused them. @2 shows the task's own action schema as the tool's parameters.
CALL_TOOL = {
    "$defs": {"Meta": {"type": "object", "additionalProperties": True}},
    "additionalProperties": False, "title": "CallToolAction", "type": "object", "required": ["tool_name"],
    "properties": {"tool_name": {"type": "string", "description": "Name of the tool to call"},
                   "arguments": {"type": "object", "additionalProperties": True},
                   "metadata": {"$ref": "#/$defs/Meta"}}}


def test_step_v2_shows_the_tasks_action_schema_as_its_parameters():
    from reliquary_harness.spec import OPENENV_STEP_V2, get_spec

    assert get_spec("openenv-step", "2") is OPENENV_STEP_V2
    (tool,) = OPENENV_STEP_V2.tool_specs(("step",), parameters=CALL_TOOL)
    parameters = tool["function"]["parameters"]
    assert tool["function"]["name"] == "step"
    assert parameters["properties"]["tool_name"] == CALL_TOOL["properties"]["tool_name"]
    assert parameters["required"] == ["tool_name"] and parameters["additionalProperties"] is False
    assert parameters["properties"]["metadata"] == {"type": "object", "additionalProperties": True}
    assert "$defs" not in parameters and "$ref" not in json.dumps(parameters)


def test_step_v2_needs_an_object_schema():
    from reliquary_harness.spec import OPENENV_STEP_V2

    with pytest.raises(ValueError, match="action schema"):
        OPENENV_STEP_V2.tool_specs(("step",))
    with pytest.raises(ValueError, match="action schema"):
        OPENENV_STEP_V2.tool_specs(("step",), parameters={"type": "string"})
    with pytest.raises(ValueError, match="action schema"):
        OPENENV_STEP_V2.tool_specs(("step",), parameters={"type": "object", "properties": {"a": {"$ref": "#/x"}}})


def test_step_v1_and_the_bash_harness_ignore_task_parameters():
    from reliquary_harness.spec import OPENENV_STEP_V1, OPENENV_STEP_V2, OPENENV_STEP_VL_V2

    assert OPENENV_STEP_V1.tool_specs(("step",), parameters=CALL_TOOL) == OPENENV_STEP_V1.tool_specs(("step",))
    assert SPEC.tool_specs(("bash",), parameters=CALL_TOOL) == SPEC.tool_specs(("bash",))
    assert OPENENV_STEP_V2.digest != OPENENV_STEP_V1.digest
    assert OPENENV_STEP_VL_V2.observation["images"] and OPENENV_STEP_VL_V2.actions["parameters"] == "task"

from __future__ import annotations

import shutil

import pytest
from reliquary_harness import spec as spec_module
from reliquary_harness.families import FAMILIES, MODEL_PREFIXES, Family, family_for_model, get_family
from reliquary_harness.native import NATIVE_V1
from reliquary_harness.spec import (BASH_VF_B2E4E81, CODEX_V1, MINI_SWE_V2, OPENENV_MCP_VL_V2, OPENENV_STEP_V1,
                                    SPECS, digest_refusal, get_spec, module_files, pinned_family)


def test_the_launch_families_are_qwen38_text_and_qwen35_vision():
    assert FAMILIES == {"qwen38": Family("qwen38", "renderers:qwen38@0.1.11", False),
                        "qwen35": Family("qwen35", "renderers:qwen35@0.1.11", True)}
    assert MODEL_PREFIXES == (("Qwen/Qwen3.8-", "qwen38"), ("Qwen/Qwen3.5-", "qwen35"))
    assert get_family("qwen35") is FAMILIES["qwen35"]
    with pytest.raises(ValueError, match="gemma4"):
        get_family("gemma4")


def test_a_model_repo_names_its_family():
    assert family_for_model("Qwen/Qwen3.8-27B").name == "qwen38"
    assert family_for_model("Qwen/Qwen3.5-9B").vision is True
    assert family_for_model("google/gemma-4-31b") is None
    assert family_for_model("Qwen/Qwen3-8B") is None


def test_each_spec_covers_only_the_modules_its_tokens_depend_on():
    base = ("spec.py", "qwen.py", "loop.py", "engine.py", "variant.py")
    assert module_files(BASH_VF_B2E4E81) == base
    assert module_files(OPENENV_STEP_V1) == base
    assert module_files(OPENENV_MCP_VL_V2) == (*base, "images.py")
    assert module_files(MINI_SWE_V2) == (*base, "mini.py")
    assert module_files(CODEX_V1) == (*base, "codex.py", "codex_patch.py")
    assert module_files(NATIVE_V1) == (*base, "native.py", "families.py", "images.py")


def _package_copy(tmp_path, monkeypatch, changed: str):
    copy = tmp_path / "pkg"
    shutil.copytree(spec_module._package_dir(), copy, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / changed).write_bytes((copy / changed).read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(spec_module, "_package_dir", lambda: copy)


def test_a_legacy_digest_does_not_cover_another_harness_module(tmp_path, monkeypatch):
    bash, codex = BASH_VF_B2E4E81.digest, CODEX_V1.digest
    native = NATIVE_V1.digest_for("qwen38")
    _package_copy(tmp_path, monkeypatch, "codex.py")
    assert BASH_VF_B2E4E81.digest == bash
    assert NATIVE_V1.digest_for("qwen38") == native
    assert CODEX_V1.digest != codex


def test_a_native_digest_moves_with_its_own_modules(tmp_path, monkeypatch):
    native = NATIVE_V1.digest_for("qwen35")
    _package_copy(tmp_path, monkeypatch, "families.py")
    assert NATIVE_V1.digest_for("qwen35") != native


def test_a_native_digest_names_its_family():
    by_family = {name: NATIVE_V1.digest_for(name) for name in FAMILIES}
    assert by_family["qwen38"] != by_family["qwen35"]
    for name, digest in by_family.items():
        assert pinned_family("native", "1", digest) == name
        assert digest_refusal("native", "1", digest) is None
    assert "the contract pins" in digest_refusal("native", "1", "f" * 64)
    with pytest.raises(ValueError, match="the contract pins"):
        pinned_family("native", "1", "f" * 64)
    assert pinned_family(BASH_VF_B2E4E81.id, BASH_VF_B2E4E81.version, BASH_VF_B2E4E81.digest) is None
    with pytest.raises(ValueError):
        NATIVE_V1.digest_for("gemma4")


def test_a_native_spec_has_no_family_free_digest():
    with pytest.raises(ValueError, match="family"):
        NATIVE_V1.digest
    with pytest.raises(ValueError, match="family"):
        BASH_VF_B2E4E81.digest_for("qwen38")


def test_the_catalog_serves_native_and_every_legacy_spec():
    from reliquary_harness import catalog

    assert get_spec("native", "1") is NATIVE_V1
    assert catalog.SPECS == {**SPECS, "native@1": NATIVE_V1}
    assert "native@1" not in SPECS
    for key, spec in SPECS.items():
        assert get_spec(spec.id, spec.version) is spec
        assert digest_refusal(spec.id, spec.version, spec.digest) is None, key


def test_the_native_spec_is_the_plans():
    assert NATIVE_V1.key == "native@1" and NATIVE_V1.renderer == "family"
    assert NATIVE_V1.tool_sets == (("functions",),) and NATIVE_V1.actions == {"mode": "native"}
    assert NATIVE_V1.observation["format"] == "reliquary-content/1"
    assert NATIVE_V1.observation["tools_versions"] == ["reliquary-tools/3"]

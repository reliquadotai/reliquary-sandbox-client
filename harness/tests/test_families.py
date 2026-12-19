from __future__ import annotations

import hashlib
import shutil

import pytest
from reliquary_harness import spec as spec_module
from reliquary_harness.families import (
    FAMILIES,
    MODEL_PREFIXES,
    Family,
    family_for_model,
    get_family,
)
from reliquary_harness.native import NATIVE_V1
from reliquary_harness.qwen4 import ModuleFamily
from reliquary_harness.spec import (
    BASH_VF_B2E4E81,
    CODEX_V1,
    MINI_SWE_V2,
    OPENENV_MCP_VL_V2,
    OPENENV_STEP_V1,
    SPECS,
    digest_refusal,
    get_spec,
    module_files,
    pinned_family,
)


def test_the_families_are_qwen38_text_qwen35_vision_and_qwen4_text():
    sha = hashlib.sha256((spec_module._package_dir() / "qwen4.py").read_bytes()).hexdigest()
    assert FAMILIES == {"qwen38": Family("qwen38", "renderers:qwen38@0.1.11", False),
                        "qwen35": Family("qwen35", "renderers:qwen35@0.1.11", True),
                        "qwen4": ModuleFamily("qwen4", "reliquary-harness:qwen4@1", False, sha)}
    assert MODEL_PREFIXES == (("Qwen/Qwen3.8-", "qwen38"), ("Qwen/Qwen3.5-", "qwen35"), ("Qwen/Qwen4-", "qwen4"))
    assert get_family("qwen35") is FAMILIES["qwen35"]
    with pytest.raises(ValueError, match="gemma4"):
        get_family("gemma4")


def test_a_model_repo_names_its_family():
    assert family_for_model("Qwen/Qwen3.8-27B").name == "qwen38"
    assert family_for_model("Qwen/Qwen3.5-9B").vision is True
    assert family_for_model("Qwen/Qwen4-35B-A3B").name == "qwen4"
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


def test_the_qwen4_digest_covers_its_renderer_module(monkeypatch):
    # qwen4.py is not one of native@1's module files: the qwen4 entry carries its sha256, so only that
    # family's digest moves with it.
    import dataclasses

    from reliquary_harness import families

    before = {name: NATIVE_V1.digest_for(name) for name in FAMILIES}
    moved = dataclasses.replace(FAMILIES["qwen4"], renderer_sha256="0" * 64)
    monkeypatch.setitem(families.FAMILIES, "qwen4", moved)
    assert NATIVE_V1.digest_for("qwen4") != before["qwen4"]
    assert {name: NATIVE_V1.digest_for(name) for name in ("qwen38", "qwen35")} == {
        name: before[name] for name in ("qwen38", "qwen35")}


def test_a_native_digest_names_its_family():
    by_family = {name: NATIVE_V1.digest_for(name) for name in FAMILIES}
    assert len(set(by_family.values())) == len(FAMILIES) == 3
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


def test_module_files_cover_a_translator_any_observation_format_names():
    import dataclasses

    base = module_files(BASH_VF_B2E4E81)
    shown = dataclasses.replace(BASH_VF_B2E4E81, observation={**BASH_VF_B2E4E81.observation, "shown": "terminus"})
    assert module_files(shown) == (*base, "terminus.py")
    axis = {"name": "observation", "values": ["plain", "codex", "exit-code"]}
    varied = dataclasses.replace(BASH_VF_B2E4E81, variants={"axes": [axis]})
    assert module_files(varied) == (*base, "codex.py", "codex_patch.py")
    with pytest.raises(ValueError):
        module_files(dataclasses.replace(BASH_VF_B2E4E81, observation={"shown": "nosuch"}))


# Imports a covered module makes that do not change what a spec renders: (importer, module) -> whether the
# import is idle for that spec, each with the reason.
def _always(spec):
    return True


IDLE_IMPORTS = {
    ("spec.py", "mini"): _always,        # builds MINI_SWE_V2's data, hashed by spec_sha256
    ("spec.py", "openhands"): _always,   # builds OPENHANDS_XML_V1's data, hashed by spec_sha256
    ("spec.py", "terminus"): _always,    # builds TERMINUS_2_V1's data, hashed by spec_sha256
    ("spec.py", "catalog"): _always,     # get_spec: which spec a key names, not how it renders
    ("spec.py", "families"): _always,    # harness_digest: the family entry is hashed as data
    # QwenTurnRenderer reads images only for a spec that shows them (`observation.images`).
    ("qwen.py", "images"): lambda spec: not spec.observation.get("images"),
}


def _sibling_imports(name: str) -> set[str]:
    """The package modules `name` imports (at any depth, `if TYPE_CHECKING:` blocks aside)."""
    import ast

    tree = ast.parse((spec_module._package_dir() / name).read_text(encoding="utf-8"))
    found: set[str] = set()

    def visit(node):
        if isinstance(node, ast.If) and getattr(node.test, "id", getattr(node.test, "attr", None)) == "TYPE_CHECKING":
            for child in node.orelse:  # the else branch runs
                visit(child)
            return
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:
                found.add(node.module.split(".")[0])
            elif node.level == 1:
                found.update(alias.name for alias in node.names)
            elif node.level == 0 and (node.module or "").startswith("reliquary_harness."):
                found.add(node.module.split(".")[1])
            elif node.level == 0 and node.module == "reliquary_harness":
                found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name.split(".")[1] for alias in node.names
                         if alias.name.startswith("reliquary_harness."))
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in (
                "import_module", "__import__"):
            found.add("<dynamic>")
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    package = {path.stem for path in spec_module._package_dir().glob("*.py")}
    return {module for module in found if module in package or module == "<dynamic>"}


def test_a_spec_covers_every_module_its_covered_modules_import():
    # A lazy `from .x import` added to a covered module must bring x.py into the digest of every spec that
    # renders through it (or be listed above with the reason it does not change the tokens).
    from reliquary_harness import catalog

    for key, spec in catalog.SPECS.items():
        files = set(module_files(spec))
        for name in files:
            for module in _sibling_imports(name):
                if module == "<dynamic>":
                    # Only translator_module loads by name, and module_files covers what it can load.
                    assert name == "spec.py", f"{name} imports a module by name"
                    continue
                if IDLE_IMPORTS.get((name, module), lambda spec: False)(spec):
                    continue
                assert f"{module}.py" in files, f"{key}: {name} imports {module}, which its digest does not cover"


def test_the_import_scan_skips_only_type_checking_bodies(tmp_path, monkeypatch):
    (tmp_path / "probe.py").write_text("if TYPE_CHECKING:\n    from .codex import X\nelse:\n    from .mini import Y\n")
    for name in ("codex.py", "mini.py"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(spec_module, "_package_dir", lambda: tmp_path)
    assert _sibling_imports("probe.py") == {"mini"}


def test_the_import_scan_sees_lazy_imports():
    assert {"images", "spec", "variant"} <= _sibling_imports("qwen.py")
    assert "codex_patch" in _sibling_imports("codex.py")
    assert "<dynamic>" in _sibling_imports("spec.py")


def test_qwen4_is_registered_without_touching_a_covered_module():
    from reliquary_harness import qwen4

    qwen4.register()   # idempotent
    assert FAMILIES["qwen4"] is qwen4.QWEN4 and isinstance(qwen4.QWEN4, Family)
    assert [name for _, name in MODEL_PREFIXES].count("qwen4") == 1
    assert "qwen4.py" not in module_files(NATIVE_V1) and "family_renderers.py" not in module_files(NATIVE_V1)


def test_family_renderers_send_a_renderers_family_to_qwen_build_renderer(monkeypatch):
    from reliquary_harness import family_renderers, qwen

    seen = []
    monkeypatch.setattr(qwen, "build_renderer", lambda path, spec, family: seen.append((path, spec, family)))
    family_renderers.build_family_renderer("/ckpt", FAMILIES["qwen38"])
    assert seen == [("/ckpt", NATIVE_V1, FAMILIES["qwen38"])]

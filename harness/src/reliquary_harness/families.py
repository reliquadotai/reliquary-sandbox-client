"""Model families: the chat template (and image reading) a model's turns are rendered with.

The native harness takes its renderer from the family of the order's model, not from the spec,
so one spec serves every family; its digest is one per family (`spec.HarnessSpec.digest_for`). A renderer this
package implements (Qwen4's) is a module whose sha256 the family entry carries, so that family's digest covers it."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Family:
    name: str
    renderer: str
    """`renderers:<name>@<version>` (the `renderers` release's), or `reliquary-harness:<module>@<version>`
    (this package's module): the template every turn is rendered with."""
    vision: bool
    """The model reads images (its checkpoint's processor is loaded)."""
    renderer_sha256: str | None = None
    """sha256 of this package's renderer module (None: a `renderers` renderer)."""


def _module_sha256(name: str) -> str:
    return hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()


QWEN4_RENDERER = "reliquary-harness:qwen4@1"

FAMILIES = {
    "qwen38": Family("qwen38", "renderers:qwen38@0.1.11", False),
    "qwen35": Family("qwen35", "renderers:qwen35@0.1.11", True),
    # Text only: Qwen4's media placeholders are not served (the engine client sends no Qwen4 image features).
    "qwen4": Family("qwen4", QWEN4_RENDERER, False, _module_sha256("qwen4.py")),
}

MODEL_PREFIXES = (("Qwen/Qwen3.8-", "qwen38"), ("Qwen/Qwen3.5-", "qwen35"), ("Qwen/Qwen4-", "qwen4"))
"""Base model repo prefix -> family; a repo matching none has no native family."""


def get_family(name: str) -> Family:
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(f"unknown model family {name!r}; this install has {sorted(FAMILIES)}") from None


def family_for_model(repo: str) -> Family | None:
    for prefix, name in MODEL_PREFIXES:
        if repo.startswith(prefix):
            return FAMILIES[name]
    return None


__all__ = ["FAMILIES", "MODEL_PREFIXES", "QWEN4_RENDERER", "Family", "family_for_model", "get_family"]

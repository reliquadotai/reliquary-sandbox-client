"""Model families: the chat template (and image reading) a model's turns are rendered with.

The native harness takes its renderer from the family of the order's model, not from the spec,
so one spec serves every family; its digest is one per family (`spec.HarnessSpec.digest_for`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    name: str
    renderer: str
    """`renderers:<name>@<version>`: the template every turn is rendered with."""
    vision: bool
    """The model reads images (its checkpoint's processor is loaded)."""


FAMILIES = {
    "qwen38": Family("qwen38", "renderers:qwen38@0.1.11", False),
    "qwen35": Family("qwen35", "renderers:qwen35@0.1.11", True),
}

MODEL_PREFIXES = (("Qwen/Qwen3.8-", "qwen38"), ("Qwen/Qwen3.5-", "qwen35"))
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


__all__ = ["FAMILIES", "MODEL_PREFIXES", "Family", "family_for_model", "get_family"]

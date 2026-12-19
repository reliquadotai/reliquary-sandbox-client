"""One entry point for a model family's base renderer and native@1 turn renderer, whichever module renders it:
`renderers` (qwen38, qwen35: `qwen.build_renderer`) or this package (qwen4: `qwen4.build_renderer`).
`qwen.build_renderer` and `native.load_native_renderer` keep their bytes (native@1's digest covers them) and
know the `renderers` families only."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .families import Family, get_family


def build_family_renderer(checkpoint_dir: str, family: Family):
    """The base renderer native@1 renders `family`'s turns with."""
    from .qwen4 import QWEN4_RENDERER

    if family.renderer == QWEN4_RENDERER:
        from .qwen4 import build_renderer

        return build_renderer(checkpoint_dir)
    from .native import NATIVE_V1
    from .qwen import build_renderer

    return build_renderer(checkpoint_dir, NATIVE_V1, family=family)


def load_native_renderer(checkpoint_dir: str, env_spec: Mapping[str, Any], *, family: str,
                         refuse: Callable[[BaseException], BaseException] | None = None):
    """`native.load_native_renderer` for any family."""
    from .native import NativeTurnRenderer

    model_family = get_family(family)
    return NativeTurnRenderer(build_family_renderer(checkpoint_dir, model_family), env_spec, family=model_family,
                              refuse=refuse)


__all__ = ["build_family_renderer", "load_native_renderer"]

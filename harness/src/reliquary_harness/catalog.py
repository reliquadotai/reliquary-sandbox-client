"""Every spec this install serves: the legacy ones of `spec.py` and each harness module's.
A new harness goes into its own module and here, never into `spec.py`. No digest covers
this index: adding a harness moves no other harness's digest."""

from __future__ import annotations

from .native import NATIVE_V1
from .spec import SPECS as LEGACY_SPECS
from .spec import HarnessSpec

SPECS: dict[str, HarnessSpec] = {**LEGACY_SPECS, NATIVE_V1.key: NATIVE_V1}

__all__ = ["SPECS"]

"""env_package_of names the distribution that owns the module when several share its package."""

import importlib.metadata
from types import SimpleNamespace

from reliquary_sandbox_service.episodes import registry


def _dists(owned: dict[str, list[str]]):
    def distribution(name):
        return SimpleNamespace(files=owned[name])
    return distribution


def test_the_owning_distribution_is_named(monkeypatch):
    owned = {"reliquary-sandbox-client": ["pkg/__init__.py", "pkg/bridge.py"],
             "reliquary-sandbox": ["pkg/customer.py"]}
    monkeypatch.setattr(importlib.metadata, "distribution", _dists(owned))
    names = ["reliquary-sandbox-client", "reliquary-sandbox"]
    assert registry._owner("pkg.customer", names) == "reliquary-sandbox"
    assert registry._owner("pkg.bridge", names) == "reliquary-sandbox-client"
    assert registry._owner("pkg", names) == "reliquary-sandbox-client"
    assert registry._owner("pkg.unknown", names) == "reliquary-sandbox-client"


def test_a_single_distribution_is_named_without_reading_its_record(monkeypatch):
    def unreachable(name):
        raise AssertionError("read a RECORD")
    monkeypatch.setattr(importlib.metadata, "distribution", unreachable)
    assert registry._owner("pkg.customer", ["only"]) == "only"

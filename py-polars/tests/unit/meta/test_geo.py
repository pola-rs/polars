from __future__ import annotations

import importlib
import subprocess
import sys

import pytest


def test_import_polars_does_not_load_geo() -> None:
    code = (
        "import sys, polars\n"
        "assert 'geopolars' not in sys.modules\n"
        "assert 'polars.geo' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_geo_without_geopolars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "geopolars", None)
    monkeypatch.delitem(sys.modules, "polars.geo", raising=False)
    with pytest.raises(ModuleNotFoundError, match=r"pip install 'polars\[geo\]'"):
        import polars.geo  # noqa: F401


def test_geo_reexports_geopolars() -> None:
    geopolars = pytest.importorskip("geopolars")
    geo = importlib.import_module("polars.geo")

    for name in geopolars.__all__:
        assert getattr(geo, name) is getattr(geopolars, name)
    assert geo.area.__module__ == "polars.geo"

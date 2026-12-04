from __future__ import annotations

import importlib
import pickle
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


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


def test_geo_without_polars_geo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "geopolars", None)
    monkeypatch.delitem(sys.modules, "polars.geo", raising=False)
    with pytest.raises(ModuleNotFoundError, match=r"pip install 'polars\[geo\]'"):
        import polars.geo  # noqa: F401


def test_geo_keeps_error_of_broken_polars_geo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    package = tmp_path / "geopolars"
    package.mkdir()
    (package / "__init__.py").write_text("import geopolars_missing_dependency\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "geopolars", raising=False)
    monkeypatch.delitem(sys.modules, "polars.geo", raising=False)
    with pytest.raises(ModuleNotFoundError, match="geopolars_missing_dependency"):
        import polars.geo  # noqa: F401


def test_geo_reexports_polars_geo() -> None:
    geopolars = pytest.importorskip("geopolars")
    geo = importlib.import_module("polars.geo")

    for name in geopolars.__all__:
        assert getattr(geo, name) is getattr(geopolars, name)
    assert geo.area.__module__ == "polars.geo"


def test_geo_pickle_roundtrip() -> None:
    pytest.importorskip("geopolars")
    geo = importlib.import_module("polars.geo")

    assert pickle.loads(pickle.dumps(geo.area)) is geo.area
    dtype = geo.PointXY(crs="EPSG:4326")
    assert pickle.loads(pickle.dumps(dtype)) == dtype

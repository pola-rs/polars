from __future__ import annotations

import io
import json
import re
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import ComputeError
from polars.plugins import (
    _find_module_file,
    _is_dynamic_lib,
    _resolve_plugin_lib,
    _serialize_kwargs,
    register_plugin_function,
)
from tests.conftest import PlMonkeyPatch

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, True),
        ({"is_deterministic": True}, True),
        ({"is_deterministic": False}, False),
    ],
)
def test_register_plugin_function_determinism(
    tmp_path: Path, options: dict[str, Any], expected: bool
) -> None:
    plugin_path = tmp_path / "lib.so"
    plugin_path.touch()
    expr = register_plugin_function(
        plugin_path=plugin_path, function_name="hello", args="x", **options
    )

    serialized = json.loads(expr.meta.serialize(format="json"))
    plugin = serialized["Function"]["function"]["FfiPlugin"]
    assert plugin["is_deterministic"] is expected


@pytest.mark.write_disk
def test_register_plugin_function_invalid_plugin_path(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # The full path is shown in verbose mode; tmp_path may be long enough to truncate.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    tmp_path.mkdir(exist_ok=True)
    plugin_path = tmp_path / "lib.so"
    plugin_path.touch()

    expr = register_plugin_function(
        plugin_path=plugin_path, function_name="hello", args=5
    )

    with pytest.raises(
        ComputeError,
        match=f"(?m)error loading dynamic library: .*: {re.escape(str(plugin_path))}$",
    ):
        pl.select(expr)


@pytest.mark.write_disk
def test_register_plugin_function_invalid_plugin_long_path(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "0")
    plugin_dir = tmp_path / ("a" * 100)
    plugin_dir.mkdir()
    plugin_path = plugin_dir / "lib.so"
    plugin_path.touch()

    expr = register_plugin_function(
        plugin_path=plugin_path, function_name="hello", args=5
    )

    # Long paths are truncated from the front, keeping the tail and a hint.
    # Match either path separator, as Windows joins paths with a backslash.
    with pytest.raises(
        ComputeError,
        match=(
            r"error loading dynamic library: .*: \.\.\.a+[\\/]lib\.so "
            r"\(set POLARS_VERBOSE=1 to see full path\)"
        ),
    ) as exc_info:
        pl.select(expr)
    # Only the IO error is truncated, the expression context shows the full path.
    assert str(plugin_path) not in str(exc_info.value).splitlines()[0]


@pytest.mark.parametrize(
    ("input", "expected"),
    [
        (None, b""),
        ({}, b""),
        (
            {"hi": 0},
            b"\x80\x05\x95\x0b\x00\x00\x00\x00\x00\x00\x00}\x94\x8c\x02hi\x94K\x00s.",
        ),
    ],
)
def test_serialize_kwargs(input: dict[str, Any] | None, expected: bytes) -> None:
    assert _serialize_kwargs(input) == expected


@pytest.mark.write_disk
@pytest.mark.parametrize("use_abs_path", [True, False])
def test_resolve_plugin_path(
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
    use_abs_path: bool,
) -> None:
    tmp_path.mkdir(exist_ok=True)

    mock_venv = tmp_path / ".venv"
    mock_venv.mkdir(exist_ok=True)
    mock_venv_lib = mock_venv / "lib"
    mock_venv_lib.mkdir(exist_ok=True)
    (mock_venv_lib / "lib1.so").touch()

    with PlMonkeyPatch.context() as mp:
        mp.setattr(sys, "prefix", str(mock_venv))
        expected_full_path = mock_venv_lib / "lib1.so"
        expected_relative_path = expected_full_path.relative_to(mock_venv)

        if use_abs_path:
            result = _resolve_plugin_lib(mock_venv_lib, use_abs_path=use_abs_path)
            assert result == (str(expected_full_path), None)
        else:
            result = _resolve_plugin_lib(mock_venv_lib, use_abs_path=use_abs_path)
            assert result == (str(expected_relative_path), None)


@pytest.mark.write_disk
def test_resolve_plugin_path_raises(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "__init__.py").touch()

    with pytest.raises(FileNotFoundError, match="no dynamic library found"):
        _resolve_plugin_lib(tmp_path)


@pytest.fixture
def plugin_package(plmonkeypatch: PlMonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Create the importable, empty package `polars_test_plugin_pkg`."""
    package_dir = tmp_path / "polars_test_plugin_pkg"
    package_dir.mkdir()
    (package_dir / "__init__.py").touch()
    plmonkeypatch.syspath_prepend(str(tmp_path))
    yield package_dir
    for name in list(sys.modules):
        if name.split(".")[0] == "polars_test_plugin_pkg":
            del sys.modules[name]


def _plugin_lib(expr: pl.Expr) -> dict[str, str]:
    serialized = json.loads(expr.meta.serialize(format="json"))
    lib: dict[str, str] = serialized["Function"]["function"]["FfiPlugin"]["lib"]
    return lib


@pytest.mark.write_disk
def test_resolve_plugin_lib_module(
    plmonkeypatch: PlMonkeyPatch, plugin_package: Path
) -> None:
    # Python imports the build whose suffix comes first in `EXTENSION_SUFFIXES`.
    builds = [plugin_package / f"_internal{suffix}" for suffix in EXTENSION_SUFFIXES]
    for build in builds:
        build.touch()
    expected = (str(builds[0]), "polars_test_plugin_pkg._internal")

    assert _resolve_plugin_lib(builds[-1]) == expected
    assert _resolve_plugin_lib(plugin_package) == expected

    expr = register_plugin_function(
        plugin_path=builds[-1], function_name="hello", args="x"
    )
    assert _plugin_lib(expr) == {"Module": "polars_test_plugin_pkg._internal"}

    # The engine loads the file recorded when the function was registered.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    with pytest.raises(
        ComputeError,
        match=f"(?m)error loading dynamic library: .*: {re.escape(expected[0])}$",
    ):
        pl.DataFrame({"x": [1]}).select(expr)


@pytest.mark.write_disk
def test_resolve_plugin_lib_subpackage(plugin_package: Path) -> None:
    sub = plugin_package / "sub"
    sub.mkdir()
    (sub / "__init__.py").touch()
    lib_path = sub / f"_internal{EXTENSION_SUFFIXES[0]}"
    lib_path.touch()

    assert _resolve_plugin_lib(lib_path) == (
        str(lib_path),
        "polars_test_plugin_pkg.sub._internal",
    )


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("file_name", "use_abs_path"),
    [
        ("_internal.dll", False),
        ("not-an-identifier" + EXTENSION_SUFFIXES[-1], False),
        ("_internal" + EXTENSION_SUFFIXES[-1], True),
    ],
)
def test_resolve_plugin_lib_path_fallback(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    plugin_package: Path,
    file_name: str,
    use_abs_path: bool,
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    lib_path = plugin_package / file_name
    lib_path.touch()

    result = _resolve_plugin_lib(lib_path, use_abs_path=use_abs_path)
    assert result == (str(lib_path.resolve()), None)

    assert ("registering it by path" in capfd.readouterr().err) == (not use_abs_path)


@pytest.mark.write_disk
def test_resolve_plugin_lib_not_in_package(tmp_path: Path) -> None:
    lib_path = tmp_path / f"_internal{EXTENSION_SUFFIXES[-1]}"
    lib_path.touch()
    assert _resolve_plugin_lib(lib_path) == (str(lib_path.resolve()), None)


@pytest.mark.write_disk
def test_resolve_plugin_lib_other_copy(plugin_package: Path, tmp_path: Path) -> None:
    (plugin_package / f"_internal{EXTENSION_SUFFIXES[0]}").touch()

    # A second copy of the package that Python does not import.
    copy = tmp_path / "copy" / "polars_test_plugin_pkg"
    copy.mkdir(parents=True)
    (copy / "__init__.py").touch()
    lib_path = copy / f"_internal{EXTENSION_SUFFIXES[0]}"
    lib_path.touch()

    assert _resolve_plugin_lib(lib_path) == (str(lib_path.resolve()), None)


@pytest.mark.write_disk
def test_load_plugin_by_module_name(
    plmonkeypatch: PlMonkeyPatch, plugin_package: Path
) -> None:
    lib_path = plugin_package / f"_engine{EXTENSION_SUFFIXES[0]}"
    lib_path.touch()

    assert _find_module_file("polars_test_plugin_pkg._engine") == str(lib_path)
    with pytest.raises(ModuleNotFoundError):
        _find_module_file("polars_test_plugin_pkg.missing")

    # A plan made elsewhere refers to the plugin by module name only.
    expr = register_plugin_function(
        plugin_path=lib_path, function_name="hello", args="x", use_abs_path=True
    )
    serialized = json.loads(expr.meta.serialize(format="json"))

    def with_module(name: str) -> pl.Expr:
        serialized["Function"]["function"]["FfiPlugin"]["lib"] = {"Module": name}
        return pl.Expr.deserialize(io.StringIO(json.dumps(serialized)), format="json")

    df = pl.DataFrame({"x": [1]})
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    with pytest.raises(
        ComputeError,
        match=f"(?m)error loading dynamic library: .*: {re.escape(str(lib_path))}$",
    ):
        df.select(with_module("polars_test_plugin_pkg._engine"))
    with pytest.raises(
        ComputeError,
        match=r"could not find plugin module 'polars_test_plugin_pkg\.missing'",
    ):
        df.select(with_module("polars_test_plugin_pkg.missing"))


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (Path("lib.so"), True),
        (Path("lib.pyd"), True),
        (Path("lib.dll"), True),
        (Path("lib.py"), False),
    ],
)
def test_is_dynamic_lib(path: Path, expected: bool, tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    full_path = tmp_path / path
    full_path.touch()
    assert _is_dynamic_lib(full_path) is expected


@pytest.mark.write_disk
def test_is_dynamic_lib_dir(tmp_path: Path) -> None:
    path = Path("lib.so")
    full_path = tmp_path / path

    full_path.mkdir(exist_ok=True)
    (full_path / "hello.txt").touch()

    assert _is_dynamic_lib(full_path) is False

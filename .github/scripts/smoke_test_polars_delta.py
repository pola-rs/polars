"""Check Delta scans with and without the plugin wheel."""

import argparse
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deltalake import DeltaTable

import polars as pl
import polars._plr as plr
from polars.testing import assert_frame_equal


def check_without_wheel(table: Path, expected: pl.DataFrame) -> None:
    assert find_spec("polars_delta") is None, "polars_delta is already installed"
    os.environ.pop("POLARS_DELTA_PLANNER", None)
    assert_frame_equal(pl.scan_delta(table).collect(), expected)

    os.environ["POLARS_DELTA_PLANNER"] = "native"
    try:
        pl.scan_delta(table).collect_schema()
    except plr._DeltaPluginUnavailableError:
        pass
    else:
        raise AssertionError("strict native mode accepted a missing polars_delta wheel")


def check_installed_wheel(table: Path, expected: pl.DataFrame) -> None:
    import polars_delta

    os.environ["POLARS_DELTA_PLANNER"] = "native"
    # Wrap the capsule before the first scan can populate the host registry.
    with (
        patch.object(polars_delta, "_capsule", wraps=polars_delta._capsule) as capsule,
        patch.object(
            DeltaTable, "__init__", side_effect=AssertionError("opened deltalake")
        ),
    ):
        native = pl.scan_delta(table).collect()
        capsule.assert_called_once_with("polars.io_plugin.delta.v2")

    os.environ["POLARS_DELTA_PLANNER"] = "deltalake"
    with patch.object(
        plr, "_delta_plugin_plan", side_effect=AssertionError("used the Delta plugin")
    ):
        legacy = pl.scan_delta(table).collect()

    assert_frame_equal(native, expected)
    assert_frame_equal(legacy, expected)

    (data_file,) = (
        path for path in table.rglob("*.parquet") if "_delta_log" not in path.parts
    )
    header, schema, file_plan, reader = plr._delta_plugin_plan(
        table_uri=table.as_uri(),
        version=None,
        timestamp_ms=None,
        storage_options=None,
        verbose=False,
    )
    files = pl.DataFrame._from_pydf(file_plan)
    assert header["version"] == 0
    assert reader is None
    assert schema == {"x": pl.Int64}
    assert files["num_records"].to_list() == [1]
    assert files["path"][0].endswith(f"/{data_file.name}")


def main() -> None:
    """Check the requested wheel state in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-wheel", action="store_true")
    args = parser.parse_args()

    with TemporaryDirectory() as tmp:
        table = Path(tmp)
        expected = pl.DataFrame({"x": [1]})
        expected.write_delta(table)
        if args.without_wheel:
            check_without_wheel(table, expected)
        else:
            check_installed_wheel(table, expected)


if __name__ == "__main__":
    main()

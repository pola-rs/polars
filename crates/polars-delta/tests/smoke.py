"""Decode a deletion vector through a standalone `polars_delta` extension in a `python -I -S -B` process."""

from __future__ import annotations

import argparse
import importlib.util
import struct
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--polars-python", type=Path, required=True, help="polars package directory"
    )
    parser.add_argument(
        "--runtime", type=Path, required=True, help="host runtime extension file"
    )
    parser.add_argument(
        "--plugin", type=Path, required=True, help="standalone Delta extension file"
    )
    args = parser.parse_args()
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        parser.error("run with python -I -S -B")

    polars_path = args.polars_python.resolve(strict=True)
    plugin = args.plugin.resolve(strict=True)
    sys.path[:0] = [
        str(polars_path.parent),
        str(args.runtime.resolve(strict=True).parent.parent),
    ]

    spec = importlib.util.spec_from_file_location("polars_delta", plugin)
    if spec is None or spec.loader is None:
        parser.error(f"cannot load Delta extension {plugin}")
    delta = importlib.util.module_from_spec(spec)
    sys.modules["polars_delta"] = delta
    spec.loader.exec_module(delta)

    import polars as pl
    from polars.io.delta._plugin import dv_decoder_load_error

    reason = dv_decoder_load_error()
    if reason is not None:
        msg = f"the decoder was not registered: {reason}"
        raise AssertionError(msg)

    # An inline portable Roaring bitmap deleting rows 1 and 3.
    bitmap = struct.pack("<IQIIIHHI", 1681511377, 1, 0, 12346, 1, 0, 1, 16)
    bitmap += struct.pack("<2H", 1, 3)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data.parquet"
        pl.DataFrame({"a": range(6)}).write_parquet(data)
        rows = (
            pl.scan_parquet(
                data,
                _deletion_files=(
                    "delta-deletion-vector-native",
                    {0: (bitmap, 0, len(bitmap), 2)},
                ),
            )
            .collect()["a"]
            .to_list()
        )
    if rows != [0, 2, 4, 5]:
        msg = f"expected [0, 2, 4, 5], got {rows}"
        raise AssertionError(msg)
    print(f"pass: polars_delta {delta.__version__}, rows {rows}")


if __name__ == "__main__":
    main()

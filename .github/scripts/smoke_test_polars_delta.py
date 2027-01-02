"""Plan a local Delta table through the installed plugin wheel."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import polars._plr as plr


def main() -> None:
    """Check the plugin handshake and imported schema and file plan."""
    with TemporaryDirectory() as tmp:
        table = Path(tmp)
        pl.DataFrame({"x": [1]}).write_delta(table)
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


if __name__ == "__main__":
    main()

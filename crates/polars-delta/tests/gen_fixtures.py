"""Regenerates the Delta fixture tables in `data/` (needs deltalake, pyarrow, pyroaring).

    python gen_fixtures.py <py-polars dir>

The DV table reuses py-polars' homegrown generator (tests/unit/io/test_delta_deletion_vector.py).
"""

import datetime as dt
import importlib.util
import shutil
import sys
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

DATA = Path(__file__).parent / "data"
UTC = dt.timezone.utc


def fresh(name):
    p = DATA / name
    shutil.rmtree(p, ignore_errors=True)
    return str(p)


def clean_crc(root):
    for p in Path(root).rglob("*.crc"):
        p.unlink()


# Partition values with escapes; two versions (time travel).
p = fresh("partitioned")
cols = {
    "id": pa.int64(),
    "v": pa.float64(),
    "p": pa.string(),
    "d": pa.date32(),
    "n": pa.int32(),
}


def part(ids, p_, d, n):
    return pa.table(
        {
            "id": ids,
            "v": [float(i) / 2 for i in ids],
            "p": [p_] * len(ids),
            "d": [d] * len(ids),
            "n": [n] * len(ids),
        },
        schema=pa.schema(cols),
    )


write_deltalake(p, part([1, 2], "a b", dt.date(2024, 1, 2), 1), partition_by=["p", "d"])
write_deltalake(
    p,
    part([3], "100%/x", dt.date(2024, 1, 3), 2),
    partition_by=["p", "d"],
    mode="append",
)
write_deltalake(p, part([4], None, None, None), partition_by=["p", "d"], mode="append")
write_deltalake(
    p, part([5], "é+", dt.date(1999, 12, 31), 3), partition_by=["p", "d"], mode="append"
)

# Statistics of many types; NaN, nulls, timestamps; reader features (timestampNtz).
p = fresh("stats")
schema = pa.schema(
    [
        ("i", pa.int64()),
        ("f", pa.float64()),
        ("s", pa.string()),
        ("ts", pa.timestamp("us", tz="UTC")),
        ("ntz", pa.timestamp("us")),
        ("d", pa.date32()),
        ("b", pa.bool_()),
        ("dec", pa.decimal128(10, 2)),
    ]
)
t0 = dt.datetime(2024, 5, 6, 7, 8, 9, 123456)
write_deltalake(
    p,
    pa.table(
        {
            "i": [1, 5, None],
            "f": [1.5, float("nan"), -2.0],
            "s": ["x", "zz", None],
            "ts": [
                t0.replace(tzinfo=UTC),
                t0.replace(tzinfo=UTC) + dt.timedelta(days=1),
                None,
            ],
            "ntz": [t0, None, t0 + dt.timedelta(hours=1)],
            "d": [dt.date(2020, 1, 1), None, dt.date(2021, 1, 1)],
            "b": [True, None, False],
            "dec": [Decimal("1.25"), None, Decimal("-3.50")],
        },
        schema=schema,
    ),
)
write_deltalake(
    p,
    pa.table({k: [None] * 2 for k in schema.names}, schema=schema),
    mode="append",
)

# A checkpoint at version 2 and a commit after it.
p = fresh("checkpointed")
for i in range(4):
    write_deltalake(p, pa.table({"a": [i, i + 10]}), mode="append")
    if i == 2:
        DeltaTable(p).create_checkpoint()

clean_crc(DATA)

# A DV table, from py-polars' helper.
py_polars = Path(sys.argv[1])
sys.path.insert(0, str(py_polars))
spec = importlib.util.spec_from_file_location(
    "dvgen", py_polars / "tests/unit/io/test_delta_deletion_vector.py"
)
dvgen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dvgen)
p = fresh("deletion-vector")
dvgen.create_dv_table(
    p,
    pa.table(
        {"x": pa.array(list(range(6)), pa.int64()), "y": [str(i) for i in range(6)]}
    ),
    [1, 4],
)
p = fresh("deletion-vector-partitioned")
dvgen.create_dv_table(
    p,
    pa.table({"x": pa.array(list(range(4)), pa.int64())}),
    [0, 3],
    partition=("pp", "a b:c%"),
)

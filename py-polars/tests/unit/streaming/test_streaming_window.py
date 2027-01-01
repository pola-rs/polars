from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars._typing import EngineType
    from tests.conftest import PlMonkeyPatch

ENGINES: list[EngineType] = ["in-memory", "streaming"]


def _frame(n: int = 20_000) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": pl.int_range(n, eager=True),
            "k": pl.int_range(n, eager=True) % 5_003,
            "g": pl.int_range(n, eager=True) % 97,
            "h": pl.int_range(n, eager=True) % 13,
            "x": (pl.int_range(n, eager=True) * 7919) % 1_000,
        }
    )


def _write_parts(df: pl.DataFrame, path: Path, parts: int = 8) -> pl.LazyFrame:
    size = df.height // parts + 1
    for i in range(parts):
        df.slice(i * size, size).write_parquet(path / f"{i:02}.parquet")
    return pl.scan_parquet(path / "*.parquet")


@pytest.mark.parametrize("engine", ENGINES)
def test_stacked_windows_over_group_by_evaluate_in_same_order(
    engine: EngineType,
) -> None:
    q = (
        _frame()
        .lazy()
        .group_by("k")
        .agg(pl.col("g").first(), pl.col("h").first(), pl.col("x").sum())
        .with_columns(w1=pl.col("x").cum_sum().over("g"))
        .with_columns(w2=pl.col("w1").cum_sum().over("h"))
        .with_columns(w3=pl.col("x").cum_sum().over("g") + pl.col("w2") * 0)
    )
    out = q.collect(engine=engine)
    assert_series_equal(out["w1"], out["w3"], check_names=False)


@pytest.mark.parametrize("engine", ENGINES)
def test_window_in_cached_branch_stays_aligned(engine: EngineType) -> None:
    base = (
        _frame()
        .lazy()
        .group_by("k")
        .agg(pl.col("g").first(), pl.col("x").sum())
        .cache()
    )
    left = base.select("k", c=pl.col("x").cum_sum().over("g"))
    right = base.select(k2="k", g2="g", x2="x")
    out = pl.concat([left, right], how="horizontal").collect(engine=engine)

    assert_series_equal(out["k"], out["k2"], check_names=False)
    expected = out.select(pl.col("x2").cum_sum().over("g2"))
    assert_series_equal(out["c"], expected.to_series(), check_names=False)


def test_window_with_order_dependent_key(tmp_path: Path) -> None:
    lf = _write_parts(_frame(), tmp_path)
    key = (pl.col("h") == 0).cum_sum()

    q = lf.with_columns(s=pl.col("x").sum().over(key))
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))

    q = q.group_by("s").agg(pl.col("id").sum()).sort("s")
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize("reverse", [False, True])
def test_window_seeded_random_rank(reverse: bool) -> None:
    df = _frame().with_columns(pl.col("x") // 100)
    if reverse:
        df = df.reverse()

    q = df.lazy().with_columns(r=pl.col("x").rank("random", seed=1).over("g"))
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_seeded_random_rank_unordered_consumer(tmp_path: Path) -> None:
    lf = _write_parts(_frame().with_columns(pl.col("x") // 100), tmp_path)

    q = (
        lf.with_columns(r=pl.col("x").rank("random", seed=1).over("g"))
        .group_by("g", "r")
        .agg(pl.col("id").sum())
        .sort("g", "r")
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def _window_headers(q: pl.LazyFrame) -> list[str]:
    return [
        line.strip()
        for line in q.explain(engine="streaming").splitlines()
        if "WINDOW[" in line
    ]


def test_window_extracted_per_spec() -> None:
    lf = _frame().lazy()
    q = lf.with_columns(
        a=pl.col("x") - pl.col("x").mean().over("g"),
        b=pl.col("x").sum().over("g"),
        c=pl.col("x").cum_sum().over("g", order_by="h"),
        d=pl.col("x").rank().over(pl.col("h") + 1),
    )
    headers = _window_headers(q)
    assert len(headers) == 3
    assert "WINDOW[" not in q.explain(engine="in-memory")

    out = q.collect(engine="streaming")
    assert out.columns == ["id", "k", "g", "h", "x", "a", "b", "c", "d"]
    assert_frame_equal(out, q.collect(engine="in-memory"))


def test_window_nested_only_outer_extracted() -> None:
    lf = _frame().lazy()
    q = lf.select("id", w=pl.col("x").sum().over("h").sum().over("g"))
    headers = _window_headers(q)
    assert len(headers) == 1
    assert 'PARTITION BY ["g"]' in headers[0]
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize(
    ("expr", "extracted"),
    [
        (pl.col("x").sum().over("g"), True),
        (pl.col("x").sum().over("g") + pl.col("x"), True),
        (pl.col("x").sum().over("g").sum(), False),
        (pl.col("x").sum().over("g", mapping_strategy="join"), False),
        (pl.col("x").sum().over(pl.col("g").sum().over("h")), False),
        (pl.col("x").cum_sum().over(order_by="h"), False),
    ],
)
def test_window_extraction_scope(expr: pl.Expr, extracted: bool) -> None:
    q = _frame().lazy().select("id", w=expr)
    assert bool(_window_headers(q)) == extracted
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize(
    ("build", "maintain_order", "ordered_eval"),
    [
        (lambda lf: lf.with_columns(w=pl.col("x").mean().over("g")), True, False),
        (lambda lf: lf.with_columns(w=pl.col("x").cum_sum().over("g")), True, True),
        (
            lambda lf: (
                lf.with_columns(w=pl.col("x").mean().over("g"))
                .group_by("g")
                .agg(pl.col("w").sum())
            ),
            False,
            False,
        ),
        (
            lambda lf: (
                lf.with_columns(w=pl.col("x").cum_sum().over("g"))
                .group_by("g")
                .agg(pl.col("w").sum())
            ),
            False,
            True,
        ),
        (
            lambda lf: lf.with_columns(w=pl.col("x").cum_sum().over("g")).sort("h"),
            False,
            True,
        ),
        (
            lambda lf: lf.with_columns(w=pl.col("x").cum_sum().over("g")).sort(
                "h", maintain_order=True
            ),
            True,
            True,
        ),
    ],
)
def test_window_order_flags(
    build: Callable[[pl.LazyFrame], pl.LazyFrame],
    maintain_order: bool,
    ordered_eval: bool,
) -> None:
    q = build(_frame().lazy())
    headers = _window_headers(q)
    assert len(headers) == 1
    flags = f"WINDOW[maintain_order: {str(maintain_order).lower()}, ordered_eval: {str(ordered_eval).lower()}]"
    assert headers[0].startswith(flags)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=maintain_order,
    )


def _keyed_frame(n: int = 20_000) -> pl.DataFrame:
    i = pl.col("id")
    return pl.DataFrame({"id": pl.int_range(n, eager=True)}).with_columns(
        g=pl.when(i % 101 == 0).then(None).otherwise(i % 97),
        h=(i % 13).cast(pl.String),
        t=pl.when(i % 89 == 0).then(None).otherwise((i * 7919) % 50),
        x=((i * 104729) % 1_000).cast(pl.Float64),
    )


def _physical_windows(q: pl.LazyFrame) -> list[str]:
    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    return [line for line in dot.splitlines() if "window[" in line]


def _assert_unordered_physical_windows(q: pl.LazyFrame, n_nodes: int = 1) -> None:
    windows = _physical_windows(q)
    assert len(windows) == n_nodes
    assert all("maintain_order: false" in w for w in windows)


def _assert_unordered_window(q: pl.LazyFrame, n_nodes: int = 1) -> None:
    q = q.sort("x", "id")
    headers = _window_headers(q)
    assert len(headers) == n_nodes
    assert all("maintain_order: false" in h for h in headers)
    _assert_unordered_physical_windows(q, n_nodes)
    assert "zip" not in q.show_graph(
        engine="streaming", plan_stage="physical", raw_output=True
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.slow
@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").sum().over("g", order_by="t"),
        pl.col("x").implode().over("g", order_by="t"),
        pl.lit(1).over("g", order_by="t"),
        pl.col("x").cum_sum().over("g"),
        pl.col("x").cum_sum().over("g", order_by="t"),
        pl.col("x").cum_sum().over("g", order_by="t", descending=True),
        pl.col("x").cum_sum().over("g", order_by="t", nulls_last=True),
        pl.col("x").cum_sum().over(["g", "h"], order_by=["t", "x"]),
        pl.col("x").shift(1).over("h", order_by="t"),
        pl.col("x").rank().over("g"),
        pl.col("x").rank("ordinal").over("g", order_by="t"),
        pl.col("t").rank("dense").over("h"),
        (pl.col("x") + 1).over("g"),
        (pl.col("x") - pl.col("x").mean()).over("g", order_by="t"),
        pl.col("x").sort().over("g"),
        pl.col("x").reverse().over("g"),
        pl.int_range(pl.len()).over("g", order_by="t"),
        pl.col("t").cum_count().over("g"),
    ],
)
def test_window_unordered_results(expr: pl.Expr) -> None:
    _assert_unordered_window(_keyed_frame().lazy().with_columns(w=expr))


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").cum_sum().over("g", order_by="t"),
        pl.col("x").rank().over("g"),
        pl.col("x").shift(1).over("h", order_by="t"),
        (pl.col("x") - pl.col("x").mean()).over("g", order_by="t"),
        pl.col("x").sort().over("g"),
    ],
)
@pytest.mark.parametrize("n", [0, 20_000])
def test_window_unordered_reads_all_columns(expr: pl.Expr, n: int) -> None:
    columns = list(dict.fromkeys(expr.meta.root_names()))
    q = _keyed_frame(n).lazy().select(columns).with_columns(w=expr).sort(pl.all())
    windows = _physical_windows(q)
    assert len(windows) == 1
    assert "maintain_order: false" in windows[0]
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_unordered_several_specs() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .with_columns(
            a=pl.col("x").cum_sum().over("g"),
            b=pl.col("x").shift().over("g"),
            c=pl.col("x").rank().over("h"),
        )
    )
    _assert_unordered_window(q, n_nodes=2)


def test_window_unordered_empty() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .filter(pl.col("id") < 0)
        .with_columns(w=pl.col("x").cum_sum().over("g"))
    )
    _assert_unordered_window(q)
    assert q.sort("x", "id").collect(engine="streaming").schema["w"] == pl.Float64


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").filter(pl.col("x") > 500).over("g", order_by="t"),
        pl.col("x").head(1).over("g", order_by="t"),
    ],
)
def test_window_unordered_shape_error(expr: pl.Expr) -> None:
    q = _keyed_frame().lazy().with_columns(w=expr).sort("x", "id")
    assert len(_window_headers(q)) == 1
    for engine in ENGINES:
        with pytest.raises(pl.exceptions.ShapeError):
            q.collect(engine=engine)


def test_window_scalar_order_key() -> None:
    lf = _keyed_frame().lazy()
    q = lf.with_columns(w=pl.col("x").cum_sum().over("g", order_by=pl.col("t").sum()))
    expected = lf.with_columns(w=pl.col("x").cum_sum().over("g")).collect()
    for engine in ENGINES:
        assert_frame_equal(q.collect(engine=engine), expected)


def test_window_repeated_partition_keys() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over(["g", "g"], order_by="t"))
    )
    assert len(_physical_windows(q)) == 1
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


class _Key:
    def __init__(self, value: int) -> None:
        self.value = value

    def __hash__(self) -> int:
        return hash(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Key) and self.value == other.value


def test_window_object_partition_key() -> None:
    df = _keyed_frame(1_000).with_columns(
        o=pl.Series([_Key(i % 7) for i in range(1_000)], dtype=pl.Object)
    )
    q = df.lazy().with_columns(w=pl.col("x").shift().over("o")).select("id", "w")
    assert _physical_windows(q) == []
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").rank().over("g"),
        pl.col("x").cum_sum().over("g", order_by="t"),
        pl.col("x").cum_sum().over("g"),
        pl.col("x").shift(2).over(["g", "h"], order_by=["t", "x"]),
        (pl.col("x") + 1).over("g"),
        pl.col("x").sum().over("g", order_by="t"),
    ],
)
def test_window_row_index_mode(expr: pl.Expr) -> None:
    q = _keyed_frame().lazy().with_columns(w=expr)
    windows = _physical_windows(q)
    assert len(windows) == 1
    assert "maintain_order: true" in windows[0]
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_row_index_mode_over_group_by() -> None:
    gb = (
        _frame()
        .lazy()
        .group_by("k")
        .agg(pl.col("g").first(), pl.col("x").sum())
        .cache()
    )
    q = pl.concat(
        [
            gb.select(k2="k", g2="g", x2="x"),
            gb.with_columns(w=pl.col("x").cum_sum().over("g")),
        ],
        how="horizontal",
    )
    windows = _physical_windows(q)
    assert len(windows) == 1
    assert "maintain_order: true" in windows[0]

    out = q.collect(engine="streaming")
    assert_series_equal(out["k"], out["k2"], check_names=False)
    expected = out.select(pl.col("x2").cum_sum().over("g2")).to_series()
    assert_series_equal(out["w"], expected, check_names=False)


def test_window_before_stable_sort() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over("g"))
        .sort("t", maintain_order=True)
    )
    assert "maintain_order: true" in _physical_windows(q)[0]
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_after_sort() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .sort("t", "id")
        .with_columns(w=pl.col("x").cum_sum().over("g"))
    )
    assert "SORT BY" in q.explain(engine="streaming")
    assert "maintain_order: true" in _physical_windows(q)[0]
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_row_index_mode_several_specs() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .with_columns(
            a=pl.col("x").cum_sum().over("g"),
            b=pl.col("x").rank().over("g"),
            c=pl.col("x").cum_sum().over("h", order_by="t"),
        )
    )
    windows = _physical_windows(q)
    assert len(windows) == 2
    assert all("maintain_order: true" in w for w in windows)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_sql_window_peers_any_order() -> None:
    lf = _keyed_frame().lazy().with_columns(pl.col("t").fill_null(0))
    ctx = pl.SQLContext(t=lf)
    q = ctx.execute(
        """
        SELECT g, MAX(c) AS c, SUM(x) AS x FROM (
            SELECT g, x, SUM(x) OVER (PARTITION BY g ORDER BY t) AS c FROM t
        ) GROUP BY g
        """
    )
    headers = _window_headers(q)
    assert len(headers) == 1
    assert headers[0].startswith("WINDOW[maintain_order: false, ordered_eval: false]")

    out = q.collect(engine="streaming")
    assert_series_equal(out["c"], out["x"], check_names=False)

    q = ctx.execute(
        """
        SELECT id, SUM(x) OVER (PARTITION BY g ORDER BY t, id) AS c FROM t ORDER BY x, id
        """
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_dataframe_window_ties_in_input_order() -> None:
    q = (
        _keyed_frame()
        .lazy()
        .with_columns(c=pl.col("x").cum_sum().over("g", order_by="t"))
        .group_by("g")
        .agg(pl.col("c").sort())
    )
    headers = _window_headers(q)
    assert headers[0].startswith("WINDOW[maintain_order: false, ordered_eval: true]")
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("predicate", "extracted"),
    [
        (
            pl.int_range(pl.len()).over("g", order_by=["t", "id"], descending=True)
            == 0,
            True,
        ),
        ((pl.col("x") > pl.col("x").mean().over("g")) & (pl.col("id") % 3 != 0), True),
        (pl.col("x").cum_sum().over("h", order_by="t") < 5_000, True),
        (pl.col("x").sum().over("g").sum() > 0, False),
    ],
)
def test_window_in_filter(predicate: pl.Expr, extracted: bool) -> None:
    q = _keyed_frame().lazy().filter(predicate)
    graph = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert ("window[" in graph) == extracted
    if extracted:
        assert "in-memory-map" not in graph


@pytest.mark.parametrize(
    ("order_by", "descending", "nulls_last", "header"),
    [
        (["t", "h"], False, False, 'ORDER BY "t", "h"'),
        (["t", "h"], True, True, 'ORDER BY "t" DESC NULLS LAST, "h" DESC NULLS LAST'),
        ([pl.col("t") * 2, "h"], False, True, '"h" NULLS LAST'),
    ],
)
def test_window_order_by_keys_not_encoded(
    order_by: list[str | pl.Expr], descending: bool, nulls_last: bool, header: str
) -> None:
    w = pl.int_range(pl.len()).over(
        "g", order_by=order_by, descending=descending, nulls_last=nulls_last
    )
    q = _keyed_frame().lazy().with_columns(w=w, c=pl.col("x").cum_sum().over("g"))
    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert not any(
        "row_encode" in line for line in dot.splitlines() if "window[" not in line
    )
    assert any(header in h for h in _window_headers(q))
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize(
    "order_by",
    [
        [pl.col("t"), pl.lit(1)],
        [pl.col("t").shuffle(), pl.col("t").shuffle()],
    ],
)
def test_window_order_by_stays_encoded(order_by: list[pl.Expr]) -> None:
    w = pl.int_range(pl.len()).over("g", order_by=order_by)
    q = _keyed_frame().lazy().with_columns(w=w)
    order_by_names = _window_headers(q)[0].split(" ORDER BY ")[1]
    assert order_by_names.startswith('"_POLARS_TMP_PLAN_')
    assert "," not in order_by_names
    q.collect(engine="streaming")


def test_sql_window_order_by_mixed_directions() -> None:
    ctx = pl.SQLContext(t=_keyed_frame().lazy())
    q = ctx.execute(
        """
        SELECT id, ROW_NUMBER() OVER (
            PARTITION BY g ORDER BY t DESC NULLS LAST, h ASC NULLS FIRST, id DESC
        ) AS rn FROM t
        """
    )
    assert 'ORDER BY "t" DESC NULLS LAST, "h", "id" DESC' in _window_headers(q)[0]
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("build", "maintain_order"),
    [
        (
            lambda ctx: ctx.execute(
                """
                SELECT id, g, x FROM (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY g ORDER BY x DESC, id DESC
                    ) AS rn FROM t
                ) WHERE rn <= 2
                """
            ),
            False,
        ),
        (
            lambda ctx: ctx.execute(
                "SELECT id, SUM(x) OVER (PARTITION BY g) AS s FROM t"
            ).filter(pl.col("s") > 0),
            False,
        ),
        (
            lambda ctx: ctx.execute(
                "SELECT id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY x, id) AS rn "
                "FROM t LIMIT 50"
            ),
            True,
        ),
        (
            lambda ctx: ctx.execute(
                "SELECT id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY x, id) AS rn "
                "FROM t"
            ).with_row_index(),
            True,
        ),
        (
            lambda ctx: ctx.execute(
                "SELECT id, ROW_NUMBER() OVER (PARTITION BY g ORDER BY x, id) AS rn "
                "FROM t"
            ).with_columns(c=pl.col("rn").cum_sum()),
            True,
        ),
    ],
)
def test_sql_window_reorders_rows_only_for_result(
    build: Callable[[pl.SQLContext[pl.LazyFrame]], pl.LazyFrame],
    maintain_order: bool,
) -> None:
    q = build(pl.SQLContext(t=_frame().lazy()))
    headers = _window_headers(q)
    assert len(headers) == 1
    assert f"maintain_order: {str(maintain_order).lower()}" in headers[0]
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=maintain_order,
    )


def test_sql_expr_window_keeps_row_order() -> None:
    q = (
        _frame()
        .lazy()
        .with_columns(
            pl.sql_expr("ROW_NUMBER() OVER (PARTITION BY g ORDER BY x, id)").alias("rn")
        )
    )
    headers = _window_headers(q)
    assert len(headers) == 1
    assert "maintain_order: true" in headers[0]
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


SPILL_ENV = {
    "POLARS_OOC_MEMORY_BUDGET_MB": "0",
    "POLARS_OOC_SPILL_MIN_BYTES": "1",
    "POLARS_OOC_DRIFT_THRESHOLD": "0",
}


@pytest.fixture(
    params=[
        "at_once",
        "stored",
        "partitioned",
        pytest.param("spilled", marks=[pytest.mark.write_disk, pytest.mark.slow]),
    ]
)
def window_mode(
    request: pytest.FixtureRequest, plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> str:
    """Makes small inputs take the paths of large ones."""
    mode = str(request.param)
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "32")
    plmonkeypatch.setenv("POLARS_WINDOW_MIN_ROWS_PER_PARTITION", "1")
    if mode != "at_once":
        num_partitions = 4 * pl.thread_pool_size() + 3
        plmonkeypatch.setenv("POLARS_WINDOW_NUM_PARTITIONS", str(num_partitions))
        plmonkeypatch.setenv("POLARS_WINDOW_BATCH_BYTES", "4096")
        plmonkeypatch.setenv("POLARS_WINDOW_RANGE_BYTES", "4096")
    if mode == "partitioned":
        # Rows are partitioned as they arrive once the stored morsels pass this size.
        plmonkeypatch.setenv("POLARS_WINDOW_MAX_WHOLE_BYTES", "20000")
    if mode == "spilled":
        plmonkeypatch.setenv("POLARS_WINDOW_MAX_WHOLE_BYTES", "0")
        for name, value in SPILL_ENV.items():
            plmonkeypatch.setenv(name, value)
        plmonkeypatch.setenv("POLARS_OOC_SPILL_DIR", str(tmp_path))
    return mode


MODE_EXPRS = [
    pl.col("x").sum().over("g", order_by="t"),
    pl.col("x").cum_sum().over("g"),
    pl.col("x").cum_sum().over("g", order_by="t"),
    pl.col("x").cum_sum().over(["g", "h"], order_by=["t", "x"]),
    pl.col("x").rank("ordinal").over("g", order_by="t"),
    pl.col("h").sort().over("g"),
    pl.col("x").implode().over("g", order_by="t"),
    pl.int_range(pl.len()).over("g", order_by="t"),
]


@pytest.mark.slow
@pytest.mark.parametrize("expr", MODE_EXPRS)
def test_window_mode_ordered(window_mode: str, expr: pl.Expr) -> None:
    q = _keyed_frame(2000).lazy().with_columns(w=expr)
    assert _physical_windows(q)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.slow
@pytest.mark.parametrize("expr", MODE_EXPRS)
def test_window_mode_unordered(window_mode: str, expr: pl.Expr) -> None:
    q = _keyed_frame(2000).lazy().with_columns(w=expr).sort("x", "id")
    _assert_unordered_physical_windows(q)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.slow
@pytest.mark.parametrize("expr", MODE_EXPRS)
def test_window_mode_partitions(window_mode: str, expr: pl.Expr) -> None:
    columns = list(dict.fromkeys(expr.meta.root_names()))
    q = _keyed_frame(2000).lazy().select(columns).with_columns(w=expr)
    q = q.sort(pl.all().exclude("w"), "w")
    _assert_unordered_physical_windows(q)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.slow
def test_window_mode_several_specs(window_mode: str) -> None:
    q = (
        _keyed_frame(2000)
        .lazy()
        .with_columns(
            a=pl.col("x").cum_sum().over("g", order_by="t"),
            b=pl.col("x").shift().over("g"),
            c=pl.col("x").rank().over("h"),
        )
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_empty(window_mode: str) -> None:
    q = (
        _keyed_frame(2000)
        .lazy()
        .filter(pl.col("id") < 0)
        .with_columns(w=pl.col("x").cum_sum().over("g", order_by="t"))
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_one_partition_key(window_mode: str) -> None:
    q = (
        _keyed_frame(2000)
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over(pl.lit(1), order_by="t"))
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_one_partition_interleaved_keys(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_WINDOW_NUM_PARTITIONS", "1")
    df = pl.DataFrame({"g": ["a", "b", "a", "b"], "v": [10, 20, 30, 40]})
    out = df.lazy().with_columns(w=pl.col("v").cum_sum().over("g"))
    assert out.collect(engine="streaming")["w"].to_list() == [10, 20, 40, 60]


@pytest.mark.slow
@pytest.mark.parametrize("key", [pl.col("g"), pl.col("id") * 0])
def test_window_resplit_large_partitions(
    window_mode: str, key: pl.Expr, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_WINDOW_NUM_PARTITIONS", "2")
    plmonkeypatch.setenv("POLARS_WINDOW_MAX_PARTITION_BYTES", "2000")
    q = (
        _keyed_frame(2000)
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over(key, order_by="t"))
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_repeated_input_seqs(window_mode: str) -> None:
    # A cross join gives several morsels the same sequence number.
    left = pl.LazyFrame({"a": pl.int_range(40, eager=True)})
    right = pl.LazyFrame({"b": pl.int_range(50, eager=True)})
    q = left.join(right, how="cross", maintain_order="left_right").with_columns(
        w=pl.col("b").cum_sum().over(pl.col("a") % 7)
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_error_in_partition(window_mode: str) -> None:
    n = 2000
    s = pl.Series("s", [str(j) if j < n - 3 else "x" for j in range(n)])
    q = (
        _keyed_frame(n)
        .with_columns(s)
        .lazy()
        .with_columns(w=pl.col("s").cast(pl.Int64).cum_sum().over("g"))
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect(engine="streaming")


def test_window_mode_resume_over_join(
    window_mode: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    # The join pauses its inputs after sampling a few rows.
    plmonkeypatch.setenv("POLARS_JOIN_SAMPLE_LIMIT", "16")
    lf = (
        _keyed_frame(2000)
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over("g", order_by="t"))
    )
    other = pl.LazyFrame({"h": [str(i) for i in range(13)], "extra": range(13)})
    q = lf.join(other, on="h", how="inner", maintain_order="left")
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_resume_over_horizontal_concat(window_mode: str) -> None:
    lf = (
        _keyed_frame(2000)
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over("g", order_by="t"))
    )
    other = pl.LazyFrame({"extra": pl.int_range(2000, eager=True)})
    q = pl.concat([lf, other], how="horizontal")
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_resume_over_multiplexer(window_mode: str) -> None:
    lf = (
        _keyed_frame(2000)
        .lazy()
        .with_columns(w=pl.col("x").cum_sum().over("g", order_by="t"))
        .with_row_index("rn")
    )
    q = lf.join(lf.select("rn", w2="w"), on="rn", maintain_order="left")
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_empty_morsels(
    window_mode: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_WINDOW_RANGE_BYTES", "1")
    q = (
        _keyed_frame(2000)
        .lazy()
        .map_batches(lambda df: df.filter(pl.col("id") >= 1000), streamable=True)
        .with_columns(w=pl.col("x").cum_sum().over("g", order_by="t"))
    )
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def _payload_frame(n: int = 2000) -> pl.LazyFrame:
    i = pl.col("id")
    return (
        _keyed_frame(n)
        .lazy()
        .with_columns(
            s=pl.format("v{}", i).str.pad_end(pl.lit(1) + i % 40, "x"),
            l=pl.int_ranges(i % 7),
        )
    )


def test_window_mode_sql_top_rows(window_mode: str) -> None:
    q = pl.SQLContext(t=_payload_frame()).execute(
        """
        SELECT id, g, h, s, l FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY g ORDER BY t DESC, id) AS rn
            FROM t
        ) u
        WHERE rn <= 2
        """
    )
    _assert_unordered_physical_windows(q)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize("where", ["rn = 1", "rn <= 1", "rn < 2", "1 >= rn"])
@pytest.mark.parametrize("evict", [False, True])
def test_sql_first_row_number_as_group_by(
    where: str, evict: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    if evict:
        plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
        plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
        plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "2")
    q = pl.SQLContext(t=_payload_frame(500)).execute(
        f"""
        SELECT id, g, s, l, rn FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY g, h ORDER BY t DESC NULLS LAST, id
            ) AS rn
            FROM t
        ) u
        WHERE {where}
        """
    )
    assert _window_headers(q) == []
    assert "AGGREGATE" in q.explain(engine="streaming")
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_sql_first_row_number_only_keys() -> None:
    q = pl.SQLContext(t=_keyed_frame(500)).execute(
        """
        SELECT g FROM (
            SELECT g, ROW_NUMBER() OVER (PARTITION BY g ORDER BY g) AS rn FROM t
        ) u
        WHERE rn = 1
        """
    )
    assert _window_headers(q) == []
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_sql_first_row_number_keeps_winner_key() -> None:
    # -0.0 and +0.0 are one group, the output has the key of the picked row.
    lf = pl.LazyFrame({"g": [-0.0, 0.0], "id": [0, 1]})
    q = pl.SQLContext(t=lf).execute(
        """
        SELECT 1.0 / g AS inv, id FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id DESC) AS rn
            FROM t
        ) u
        WHERE rn = 1
        """
    )
    assert _window_headers(q) == []
    expected = pl.DataFrame({"inv": [float("inf")], "id": [1]})
    assert_frame_equal(q.collect(engine="streaming"), expected)
    assert_frame_equal(q.collect(engine="in-memory"), expected)


def test_sql_first_row_number_maintains_errors(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    lf = pl.LazyFrame({"g": [1, 1], "s": ["1", "bad"], "id": [0, 1]})
    q = pl.SQLContext(t=lf).execute(
        """
        SELECT * FROM (
            SELECT CAST(s AS INT) AS v,
                   ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn
            FROM t
        ) u
        WHERE rn = 1
        """
    )
    assert len(_window_headers(q)) == 1
    for engine in ENGINES:
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect(engine=engine)


@pytest.mark.parametrize(
    "build",
    [
        lambda lf: lf.filter(
            (pl.col("rn") == 1) & (pl.col("s").str.to_integer() > pl.col("rn") - 1)
        ),
        lambda lf: lf.with_columns(
            keep=(pl.col("rn") == 1) & (pl.col("s").str.to_integer() > 0)
        ).filter("keep"),
    ],
)
def test_sql_first_row_number_maintains_predicate_errors(
    build: Callable[[pl.LazyFrame], pl.LazyFrame], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    lf = pl.LazyFrame({"g": [1, 1], "s": ["1", "bad"], "id": [0, 1]})
    q = build(
        pl.SQLContext(t=lf).execute(
            "SELECT *, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM t"
        )
    )
    assert len(_window_headers(q)) == 1
    for engine in ENGINES:
        with pytest.raises(pl.exceptions.ComputeError):
            q.collect(engine=engine)


def test_sql_first_row_number_maintain_errors_conjunction(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    q = pl.SQLContext(t=_payload_frame(500)).execute(
        "SELECT id, g FROM t QUALIFY ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) = 1 AND x > 100"
    )
    assert _window_headers(q) == []
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) AS rn FROM t) u "
        "WHERE rn = 1 AND x > 500",
        "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) AS rn FROM t) u "
        "WHERE x > 500 AND 1 = rn",
        "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) AS rn FROM t) u "
        "WHERE rn <= 3 AND rn >= 1 AND rn < 2",
        "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) AS rn FROM t) u "
        "WHERE rn <= 9223372036854775807 AND rn <= 1",
        "SELECT id, g FROM t QUALIFY ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) = 1",
        "SELECT id, g FROM t QUALIFY ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) = 1 AND x > 100",
        "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
        "(PARTITION BY g ORDER BY t DESC, id) + 5 AS rn FROM t) u WHERE rn = 6",
    ],
)
def test_sql_first_row_number_conjunctions(query: str) -> None:
    q = pl.SQLContext(t=_payload_frame(500)).execute(query)
    assert _window_headers(q) == []
    assert "AGGREGATE" in q.explain(engine="streaming")
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_filter_on_shared_boolean_columns_plans_quickly() -> None:
    lf = pl.LazyFrame({"x": [0, 1]}).with_columns(
        a=pl.col("x") == 0, b=pl.col("x") <= 0
    )
    for _ in range(40):
        lf = lf.with_columns(
            a=pl.col("a") & pl.col("b"),
            b=pl.col("a") & pl.col("b") & (pl.col("x") >= 0),
        )
    q = lf.filter("a").select("x")
    assert_frame_equal(q.collect(engine="streaming"), pl.DataFrame({"x": [0]}))


@pytest.mark.parametrize(
    "build",
    [
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) + 5 AS rn FROM t) u WHERE rn = 7"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) AS rn FROM t) u WHERE rn = 2"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) AS rn FROM t) u WHERE rn <= 2"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT id, g FROM t QUALIFY ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) <= 3"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, SUM(x) OVER (PARTITION BY g) AS c "
            "FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY g ORDER BY t, id) AS rn "
            "FROM t) u) v WHERE rn = 1"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) AS rn FROM t) u WHERE rn <= 0"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) AS rn FROM t) u "
            "WHERE rn < -9223372036854775808"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY g ORDER BY t, id) AS rn FROM t) u WHERE rn = 1 OR x > 500"
        ),
        lambda lf: (
            pl.SQLContext(t=lf)
            .execute(
                "SELECT * FROM (SELECT *, ROW_NUMBER() OVER "
                "(PARTITION BY g ORDER BY t, id) AS rn FROM t) u"
            )
            .filter((pl.col("rn") == 1) & (pl.col("x") > pl.col("x").mean()))
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, SUM(x) OVER (PARTITION BY g ORDER BY id) AS c "
            "FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY g ORDER BY t, id) AS rn "
            "FROM t) u) v WHERE rn = 1"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, SUM(rn) OVER (PARTITION BY g) AS c "
            "FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY g ORDER BY t, id) AS rn "
            "FROM t) u) v WHERE rn = 1"
        ),
        lambda lf: pl.SQLContext(t=lf).execute(
            "SELECT * FROM (SELECT *, RANK() OVER "
            "(PARTITION BY g ORDER BY t) AS rn FROM t) u WHERE rn = 1"
        ),
        lambda lf: lf.filter(
            pl.int_range(pl.len()).over("g", order_by=["t", "id"]) == 0
        ),
    ],
)
def test_other_row_number_filters_keep_window(
    build: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    q = build(_keyed_frame(500).lazy())
    assert len(_window_headers(q)) >= 1
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def _top_k_frame(n: int, key: str) -> pl.DataFrame:
    i = pl.int_range(n)
    x = (i * 7919) % 211
    keys = {
        "int": x,
        "float": x / 3,
        "string": pl.lit("a prefix of more than 16 bytes ") + x.cast(pl.String),
        "bool": x % 2 == 0,
        "decimal": x.cast(pl.Decimal(38, 2)),
    }
    return pl.select(
        i=i,
        g=(i * 31) % 17,
        x=pl.when(i % 5 != 0).then(keys[key]),
        y=(i * 13) % 7,
    )


@pytest.mark.parametrize("key", ["int", "float", "string", "bool", "decimal"])
@pytest.mark.parametrize("function", ["RANK()", "DENSE_RANK()", "ROW_NUMBER()"])
@pytest.mark.parametrize(
    "order",
    [
        "x NULLS FIRST",
        "x NULLS LAST",
        "x DESC NULLS FIRST",
        "x DESC NULLS LAST",
        "x DESC NULLS LAST, y NULLS FIRST",
    ],
)
def test_sql_window_top_k(
    function: str, order: str, key: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    ctx = pl.SQLContext(df=_top_k_frame(5_000, key))
    if function == "ROW_NUMBER()":
        order += ", i"
    ranked = (
        f"SELECT i, g, {function} OVER (PARTITION BY g ORDER BY {order}) AS r FROM df"
    )
    for k in (2, 20):
        query = ctx.execute(f"SELECT * FROM ({ranked}) t WHERE r <= {k}")
        is_rank_of_two_keys = function != "ROW_NUMBER()" and "," in order
        plan = query.explain(engine="streaming")
        assert (f"top_k: {k}]" in plan) != is_rank_of_two_keys
        expected = ctx.execute(ranked).collect().filter(pl.col("r") <= k)
        assert_frame_equal(
            query.collect(engine="streaming"), expected, check_row_order=False
        )


@pytest.mark.parametrize("key", ["int", "string"])
@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").rank("min").over("g"),
        pl.col("x").rank("max", descending=True).over("g"),
        pl.col("x").rank("dense").over("g"),
        pl.col("x").rank("ordinal", descending=True).over("g"),
        pl.int_range(pl.len()).over("g") + 1,
        pl.int_range(pl.len()).over("g", order_by="x") + 1,
        pl.int_range(pl.len()).over("g", order_by="x", descending=True) + 1,
    ],
)
def test_window_top_k_keeps_order(
    expr: pl.Expr, key: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    ranked = _top_k_frame(5_000, key).lazy().with_columns(r=expr)
    query = ranked.filter(pl.col("r") <= 3)
    assert "top_k: 3]" in query.explain(engine="streaming")
    expected = ranked.collect().filter(pl.col("r") <= 3)
    assert_frame_equal(query.collect(engine="streaming"), expected)


@pytest.mark.parametrize(
    ("values", "expr", "k"),
    [
        (
            [1, 1, 2, None],
            pl.col("x")
            .rank("min")
            .fill_null(pl.col("x").rank("min").max().fill_null(0) + 1)
            .over("g"),
            2,
        ),
        ([[i % 2] for i in range(63)], pl.col("x").rank("ordinal").over("g"), 2),
        (
            pl.select((pl.int_range(63) % 2)._row_encode()).to_series(),
            pl.col("x").rank("ordinal").over("g"),
            2,
        ),
        ([1, 2, 3, 4], pl.int_range(pl.len()).over("g") + (2**63 - 3), 2**63 - 2),
    ],
)
def test_window_top_k_not_exact(
    values: list[object] | pl.Series,
    expr: pl.Expr,
    k: int,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "50")
    df = pl.LazyFrame({"g": 1, "x": values}).with_row_index()
    ranked = df.with_columns(r=expr).select("index", "r")
    query = ranked.filter(pl.col("r") <= k)
    assert "top_k" not in query.explain(engine="streaming")
    expected = ranked.collect().filter(pl.col("r") <= k)
    assert_frame_equal(query.collect(engine="streaming"), expected)


def test_window_top_k_many_partitions(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    df = pl.select(g=pl.int_range(10_000) % 3_000, x=pl.int_range(10_000, 0, -1))
    ranked = df.lazy().with_columns(r=pl.col("x").rank("min").over("g"))
    query = ranked.filter(pl.col("r") <= 2)
    assert "top_k: 2]" in query.explain(engine="streaming")
    expected = ranked.collect().filter(pl.col("r") <= 2)
    assert_frame_equal(query.collect(engine="streaming"), expected)


@pytest.mark.parametrize(
    ("exprs", "predicate"),
    [
        ([pl.col("x").rank("average").over("g")], pl.col("x") <= 3),
        ([pl.col("x").rank("min").over("g")], pl.col("x") >= 3),
        ([pl.col("x").rank("min").over("g")], pl.col("x") <= 0),
        ([pl.col("x").rank("min").over("g")], pl.col("x") <= 100_000),
        ([pl.col("x").rank("min").over("g").max()], pl.col("x") <= 3),
        ([pl.col("x").rank("min").fill_null(pl.len()).over("g")], pl.col("x") <= 3),
        (
            [pl.col("x").rank("min").over("g"), pl.col("y").sum().over("g")],
            pl.col("x") <= 3,
        ),
    ],
)
def test_window_without_top_k(exprs: list[pl.Expr], predicate: pl.Expr) -> None:
    ranked = _top_k_frame(1_000, "int").lazy().with_columns(exprs)
    query = ranked.filter(predicate)
    assert "top_k" not in query.explain(engine="streaming")
    expected = ranked.collect().filter(predicate)
    assert_frame_equal(query.collect(engine="streaming"), expected)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").rank("ordinal").over(["g", "h"], order_by="t"),
        pl.col("s").str.len_bytes().sum().over("h"),
        pl.col("l").list.len().max().over("g"),
    ],
)
def test_window_mode_unread_payload(window_mode: str, expr: pl.Expr) -> None:
    q = _payload_frame().with_columns(w=expr).group_by("g").agg(pl.all().sort())
    _assert_unordered_physical_windows(q)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_window_mode_fewer_rows_than_partitions(window_mode: str) -> None:
    q = (
        _payload_frame(5)
        .with_columns(w=pl.col("x").sum().over("g", order_by="t"))
        .sort("x", "id")
    )
    _assert_unordered_physical_windows(q)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_window_mode_unordered_error_in_partition(window_mode: str) -> None:
    n = 2000
    s = pl.Series("s", [str(j) if j < n - 3 else "x" for j in range(n)])
    q = (
        _keyed_frame(n)
        .with_columns(s)
        .lazy()
        .with_columns(w=pl.col("s").cast(pl.Int64).sum().over("g", order_by="t"))
        .sort("x", "id")
    )
    _assert_unordered_physical_windows(q)
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect(engine="streaming")


def test_window_mode_unordered_resume_over_join(
    window_mode: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    # The join pauses its inputs after sampling a few rows.
    plmonkeypatch.setenv("POLARS_JOIN_SAMPLE_LIMIT", "16")
    lf = (
        _payload_frame()
        .with_columns(w=pl.col("x").sum().over("g", order_by="t"))
        .with_columns(pl.col("h").cast(pl.Int64))
    )
    other = pl.LazyFrame({"h": range(13), "extra": range(13)})
    q = lf.join(other, on="h", how="inner").sort("x", "id")
    _assert_unordered_physical_windows(q)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.mark.parametrize(
    ("expr", "per_group", "expected"),
    [
        (
            pl.col("x") - pl.col("x").implode(maintain_order=False).list.sum(),
            ".list.sum()",
            -4,
        ),
        (pl.col("x") - pl.col("x").min().abs(), ".abs()", 2),
        (
            (pl.col("x") - pl.col("x").min().abs()).is_in([0, 1]).cast(pl.Int64),
            ".abs()",
            2,
        ),
        (pl.col("x") - pl.col("x").sum(), None, -4),
    ],
)
def test_window_elementwise_of_aggregates_before_join_31762(
    expr: pl.Expr, per_group: str | None, expected: int
) -> None:
    lf = pl.LazyFrame({"g": [1, None, 1], "x": [1, 2, 3]})
    q = lf.select(expr.over("g").sum())
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    labels = dict(re.findall(r'^(\d+) \[label="(.*)$', plan, re.MULTILINE))
    outputs = dict(re.findall(r"^(\d+) -> (\d+);$", plan, re.MULTILINE))

    [group_by] = [k for k, label in labels.items() if label.startswith("group-by")]
    output = outputs[group_by]
    if per_group is not None:
        assert labels[output].startswith("select")
        assert per_group in labels[output]
        output = outputs[output]
    assert labels[output].startswith("equi-join")
    assert_frame_equal(q.collect(engine="streaming"), pl.DataFrame({"x": [expected]}))


def test_window_guarded_fallible_aggregate_31762() -> None:
    lf = pl.LazyFrame({"g": [1, None, 1], "x": [1, 2, 3], "y": [5, 1, 1]})
    second = pl.col("x").implode(maintain_order=False).list.sort().list.get(1)
    q = lf.select(pl.when(pl.col("y") > 1).then(second).over("g").sum())
    assert_frame_equal(q.collect(engine="streaming"), pl.DataFrame({"x": [3]}))


def test_window_random_of_aggregate_not_deduplicated_31762() -> None:
    x = pl.col("x")
    sampled = x.implode(maintain_order=False).list.sample(1).list.first()
    lf = pl.LazyFrame({"x": range(400)}).with_columns(g=pl.col("x") % 20)
    q = lf.select(((x + sampled - sampled).over("g") != x).any())
    assert q.collect(engine="streaming").item()

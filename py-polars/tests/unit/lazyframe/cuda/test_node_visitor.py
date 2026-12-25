from __future__ import annotations

import json
import time
from datetime import datetime
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, Literal

import pytest

import polars as pl
from polars._plr import _expr_nodes, _ir_nodes  # type: ignore[attr-defined]
from polars._utils.wrap import wrap_df, wrap_expr
from polars.functions.lazy import _row_encode
from tests.unit.io.conftest import format_file_uri

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pandas as pd


class Timer:
    """Simple-minded timing of nodes."""

    def __init__(self, start: int | None) -> None:
        self.start = start
        self.timings: list[tuple[int, int, str]] = []

    def record(self, fn: Callable[[], pd.DataFrame], name: str) -> pd.DataFrame:
        start = time.monotonic_ns()
        result = fn()
        end = time.monotonic_ns()
        if self.start is not None:
            self.timings.append((start - self.start, end - self.start, name))
        return result


def test_run_on_pandas() -> None:
    # Simple join example, missing multiple columns, slices, etc.
    def join(
        inputs: list[Callable[[], pd.DataFrame]],
        obj: Any,
        _node_traverser: Any,
    ) -> Callable[[], pd.DataFrame]:
        assert len(obj.left_on) == 1
        assert len(obj.right_on) == 1
        left_on = obj.left_on[0].output_name
        right_on = obj.right_on[0].output_name

        assert len(inputs) == 2

        def run(inputs: list[Callable[[], pd.DataFrame]]) -> pd.DataFrame:
            # materialize inputs
            dataframes = [call() for call in inputs]
            return dataframes[0].merge(
                dataframes[1], left_on=left_on, right_on=right_on
            )

        return partial(run, inputs)

    # Simple scan example, missing predicates, columns pruning, slices, etc.
    def df_scan(_inputs: None, obj: Any, _: Any) -> Callable[[], pd.DataFrame]:
        assert obj.selection is None
        return lambda: wrap_df(obj.df).to_pandas()

    @lru_cache(1)
    def get_node_converters() -> dict[
        type, Callable[[Any, Any, Any], Callable[[], pd.DataFrame]]
    ]:
        return {
            _ir_nodes.Join: join,
            _ir_nodes.DataFrameScan: df_scan,
        }

    def get_input(node_traverser: Any) -> Callable[[], pd.DataFrame]:
        current_node = node_traverser.get_node()

        inputs_callable = []
        for inp in node_traverser.get_inputs():
            node_traverser.set_node(inp)
            inputs_callable.append(get_input(node_traverser))

        node_traverser.set_node(current_node)
        ir_node = node_traverser.view_current_node()
        return get_node_converters()[ir_node.__class__](
            inputs_callable, ir_node, node_traverser
        )

    def run_on_pandas(node_traverser: Any) -> None:
        current_node = node_traverser.get_node()
        callback = get_input(node_traverser)

        def run_callback(
            columns: list[str] | None,
            _: Any,
            n_rows: int | None,
        ) -> pl.DataFrame | tuple[pl.DataFrame, list[tuple[int, int, str]]]:
            assert n_rows is None
            assert columns is None

            # produce a wrong result to ensure the callback has run.
            return pl.from_pandas(callback() * 2)

        node_traverser.set_node(current_node)
        node_traverser.set_udf(run_callback)

    # Polars query that will run on pandas
    q1 = pl.LazyFrame({"foo": [1, 2, 3]})
    q2 = pl.LazyFrame({"foo": [1], "bar": [2]})
    q = q1.join(q2, on="foo")
    assert q.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=run_on_pandas  # type: ignore[call-overload]
    ).to_dict(as_series=False) == {
        "foo": [2],
        "bar": [4],
    }

    result = q.collect(post_opt_callback=run_on_pandas)  # type: ignore[call-overload]
    assert result.to_dict(as_series=False) == {
        "foo": [2],
        "bar": [4],
    }


def test_path_uri_to_python_conversion_22766(tmp_path: Path) -> None:
    path = format_file_uri(f"{tmp_path / 'data.parquet'}")

    df = pl.DataFrame({"x": 1})
    df.write_parquet(path)

    q = pl.scan_parquet(path)

    out: list[str] = q._ldf.visit().view_current_node().paths
    assert len(out) == 1

    assert out[0].startswith("file://")
    assert out == [path]


def test_node_traverse_sink(tmp_path: Path) -> None:
    def callback(node_traverser: Any) -> None:
        assert list(json.loads(node_traverser.view_current_node().payload)["File"]) == [
            "target",
            "file_format",
            "unified_sink_args",
        ]

    q = pl.LazyFrame({"x": [0, 1, 2]}).sink_parquet(tmp_path / "a", lazy=True)
    q.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )


PARQUET_KEY = b"0123456789012345"


def test_node_traverse_parquet_decryption_not_implemented(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"x": [0, 1, 2]}).write_parquet(
        path, encryption=pl.ParquetEncryptionProperties(footer_key=PARQUET_KEY)
    )
    q = pl.scan_parquet(
        path, decryption=pl.ParquetDecryptionProperties(footer_key=PARQUET_KEY)
    )

    with pytest.raises(NotImplementedError, match="parquet decryption"):
        q._ldf.visit().view_current_node()


@pytest.mark.write_disk
def test_node_traverse_iceberg_equality_deletes_not_implemented(
    tmp_path: Path,
) -> None:
    import pyarrow as pa

    from tests.unit.io.test_scan_row_deletion import (
        _iceberg_parquet,
        _iceberg_schema,
        _scan_with_equality_deletes,
    )

    source = _iceberg_parquet(tmp_path / "d.parquet", id=(1, pa.array([1, 2])))
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2])))
    schema = _iceberg_schema(id=(1, pa.int64()))
    q = _scan_with_equality_deletes(
        [source], schema, [(schema, None, [(delete, 2)])], {0: (1, [0])}
    )

    node = q._ldf.visit().view_current_node()
    # A visitor that only applied the position deletes would return deleted rows.
    with pytest.raises(NotImplementedError, match="iceberg equality deletes"):
        _ = node.file_options.deletion_files


@pytest.mark.parametrize("partitioned", [False, True])
def test_node_traverse_parquet_encryption_not_implemented(
    tmp_path: Path, partitioned: bool
) -> None:
    errors: list[Exception] = []

    def callback(node_traverser: Any) -> None:
        try:
            node_traverser.view_current_node()
        except Exception as e:
            errors.append(e)

    target = (
        pl.PartitionBy(tmp_path, key="x") if partitioned else tmp_path / "a.parquet"
    )
    q = pl.LazyFrame({"x": [0, 1, 2]}).sink_parquet(
        target,
        encryption=pl.ParquetEncryptionProperties(footer_key=PARQUET_KEY),
        lazy=True,
    )
    q.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )

    assert len(errors) == 1
    assert isinstance(errors[0], NotImplementedError)
    assert str(errors[0]) == "parquet encryption"


def _collect_join_nodes(query: pl.LazyFrame) -> list[tuple[Any, Any, list[Any]]]:
    """
    Return each Join node of the optimized plan with a view of its predicate.

    The third element holds views of the operands of a binary predicate.
    """
    results: list[tuple[Any, Any, list[Any]]] = []

    def callback(node_traverser: Any) -> None:
        current = node_traverser.get_node()
        node = node_traverser.view_current_node()
        if isinstance(node, _ir_nodes.Join):
            predicate = None
            operands = []
            if node.predicate is not None:
                predicate = node_traverser.view_expression(node.predicate.node)
            if isinstance(predicate, _expr_nodes.BinaryExpr):
                operands = [
                    node_traverser.view_expression(predicate.left),
                    node_traverser.view_expression(predicate.right),
                ]
            results.append((node, predicate, operands))
        for inp in node_traverser.get_inputs():
            node_traverser.set_node(inp)
            callback(node_traverser)
        node_traverser.set_node(current)

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return results


def test_join_visitor_equi_join_has_no_predicate() -> None:
    left = pl.LazyFrame({"k": [1, 2, 3], "x": ["A", "B", "A"]})
    right = pl.LazyFrame({"k": [1, 2, 3], "y": ["B", "A", "A"]})
    [(join, predicate, _)] = _collect_join_nodes(left.join(right, on="k"))
    assert join.options[0] == "Inner"
    assert [e.output_name for e in join.left_on] == ["k"]
    assert [e.output_name for e in join.right_on] == ["k"]
    assert join.predicate is None
    assert predicate is None


def test_join_visitor_fused_predicate() -> None:
    left = pl.LazyFrame({"k": [1, 2, 3], "x": ["A", "B", "A"]})
    right = pl.LazyFrame({"k": [1, 2, 3], "x": ["B", "A", "A"]})
    q = left.join(right, on="k").filter(pl.col("x") != pl.col("x_right"))
    [(join, predicate, operands)] = _collect_join_nodes(q)
    assert join.options[0] == ("Inner", "fused_predicate")
    assert [e.output_name for e in join.left_on] == ["k"]
    assert [e.output_name for e in join.right_on] == ["k"]
    assert isinstance(predicate, _expr_nodes.BinaryExpr)
    assert predicate.op == _expr_nodes.Operator.NotEq
    # The predicate is in the join's output namespace, so it sees the suffix.
    assert [operand.name for operand in operands] == ["x", "x_right"]


def test_join_visitor_nested_loop_join() -> None:
    partsupp = pl.LazyFrame({"ps_suppkey": [1, 2, 3, 4]})
    supplier = pl.LazyFrame({"s_suppkey": [2, 4]})
    q = pl.SQLContext(partsupp=partsupp, supplier=supplier).execute(
        "SELECT * FROM partsupp WHERE ps_suppkey NOT IN (SELECT s_suppkey FROM supplier)"
    )
    nested_loop_joins = [
        (join, predicate)
        for join, predicate, _ in _collect_join_nodes(q)
        if join.predicate is not None
    ]
    assert len(nested_loop_joins) == 1
    join, predicate = nested_loop_joins[0]
    assert join.options[0] == ("Cross", "cross_and_filter")
    assert join.left_on == []
    assert join.right_on == []
    assert isinstance(predicate, _expr_nodes.Ternary)


def test_join_visitor_left_nested_loop_join() -> None:
    left = pl.LazyFrame({"a": [1, 5, 10], "s": ["x", "y", "z"]})
    right = pl.LazyFrame({"b": [3, 7], "t": ["x", "z"]})
    q = left.join_where(right, pl.col("s") != pl.col("t"), how="left")
    [(join, predicate, _)] = _collect_join_nodes(q)
    assert join.options[0] == ("Left", "cross_and_filter")
    assert join.left_on == []
    assert join.right_on == []
    assert isinstance(predicate, _expr_nodes.BinaryExpr)
    assert predicate.op == _expr_nodes.Operator.NotEq


@pytest.mark.parametrize("how", ["left", "right"])
def test_join_visitor_outer_inequality_join(how: Literal["left", "right"]) -> None:
    left = pl.LazyFrame({"a": [1, 5, 10], "s": ["x", "y", "z"]})
    right = pl.LazyFrame({"b": [3, 7], "t": ["x", "z"]})
    q = left.join_where(right, pl.col("a") < pl.col("b"), how=how)
    [(join, predicate, _)] = _collect_join_nodes(q)
    assert join.options[0] == (how.capitalize(), _expr_nodes.Operator.Lt, None)
    assert [e.output_name for e in join.left_on] == ["a"]
    assert [e.output_name for e in join.right_on] == ["b"]
    assert join.predicate is None
    assert predicate is None


def _collect_rolling_function_data(
    query: pl.LazyFrame,
) -> list[tuple[Any, ...]]:
    """Traverse a query's IR and return function_data tuples for rolling expressions."""
    results: list[tuple[Any, ...]] = []

    def callback(node_traverser: Any) -> None:
        for expr_ir in node_traverser.get_exprs():
            expr_node = node_traverser.view_expression(expr_ir.node)
            if isinstance(expr_node, _expr_nodes.Function):
                name, *options = expr_node.function_data
                if isinstance(name, _expr_nodes.RollingFunction):
                    results.append((name, *options))

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return results


def test_rolling_expr_visitor() -> None:
    """Test that fixed-size rolling expressions are exposed via the visitor."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").rolling_sum(window_size=3).alias("rolling_sum"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, window_size, min_periods, weights, center, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Sum
    assert window_size == 3
    assert min_periods == 3
    assert weights is None
    assert center is False
    assert fn_params == ()


def test_rolling_expr_visitor_var() -> None:
    """Test that rolling_var serializes ddof in fn_params."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").rolling_var(window_size=3, ddof=2).alias("rolling_var"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, window_size, min_periods, weights, center, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Var
    assert window_size == 3
    assert min_periods == 3
    assert weights is None
    assert center is False
    assert fn_params == (2,)


def test_rolling_expr_visitor_min_centered() -> None:
    """Test rolling_min with center=True."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").rolling_min(window_size=3, center=True).alias("rmin"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, window_size, _, _, center, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Min
    assert window_size == 3
    assert center is True
    assert fn_params == ()


def test_rolling_expr_visitor_quantile() -> None:
    """Test that rolling_quantile serializes probability and method."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x")
        .rolling_quantile(0.75, window_size=3, interpolation="linear")
        .alias("rq"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, window_size, _, _, _, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Quantile
    assert window_size == 3
    assert fn_params == (0.75, "linear")


def test_rolling_expr_visitor_std() -> None:
    """Test that rolling_std serializes ddof in fn_params."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").rolling_std(window_size=3, ddof=0).alias("rstd"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, _, _, _, _, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Std
    assert fn_params == (0,)


def test_rolling_expr_visitor_skew() -> None:
    """Test that rolling_skew serializes the bias parameter."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").rolling_skew(window_size=3, bias=False).alias("rskew"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, _, _, _, _, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Skew
    assert fn_params == (False,)


def test_rolling_expr_visitor_kurtosis() -> None:
    """Test that rolling_kurtosis serializes fisher and bias parameters."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x")
        .rolling_kurtosis(window_size=3, fisher=False, bias=True)
        .alias("rkurt"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, _, _, _, _, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Kurtosis
    assert fn_params == (False, True)


def test_rolling_expr_visitor_rank() -> None:
    """Test that rolling_rank serializes method and seed parameters."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").rolling_rank(window_size=3, method="dense", seed=42).alias("rrank"),
    )
    rolling_exprs = _collect_rolling_function_data(q)
    assert len(rolling_exprs) == 1
    name, _, _, _, _, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunction.Rank
    assert fn_params == ("dense", 42)


def _collect_ewm_function_data(
    query: pl.LazyFrame,
) -> list[tuple[Any, ...]]:
    """Traverse a query's IR and return function_data tuples for ewm expressions."""
    results: list[tuple[Any, ...]] = []

    def callback(node_traverser: Any) -> None:
        for expr_ir in node_traverser.get_exprs():
            expr_node = node_traverser.view_expression(expr_ir.node)
            if isinstance(expr_node, _expr_nodes.Function):
                name, *options = expr_node.function_data
                if isinstance(name, _expr_nodes.EwmFunction):
                    results.append((name, *options))

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return results


def test_ewm_mean_expr_visitor() -> None:
    """Test that ewm_mean is exposed with its EWMOptions fields."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").ewm_mean(alpha=0.5).alias("ewm_mean"),
    )
    ewm_exprs = _collect_ewm_function_data(q)
    assert len(ewm_exprs) == 1
    name, alpha, adjust, bias, min_periods, ignore_nulls = ewm_exprs[0]
    assert name == _expr_nodes.EwmFunction.Mean
    assert hash(name) == hash(_expr_nodes.EwmFunction.Mean)
    assert alpha == 0.5
    # `ewm_mean` has no `bias` kwarg; it is always serialized as False.
    assert adjust is True
    assert bias is False
    assert min_periods == 1
    assert ignore_nulls is False


def test_ewm_std_expr_visitor() -> None:
    """Test that ewm_std serializes all five EWMOptions fields, incl. non-defaults."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x")
        .ewm_std(alpha=0.3, adjust=False, bias=True, min_samples=2, ignore_nulls=True)
        .alias("ewm_std"),
    )
    ewm_exprs = _collect_ewm_function_data(q)
    assert len(ewm_exprs) == 1
    name, alpha, adjust, bias, min_periods, ignore_nulls = ewm_exprs[0]
    assert name == _expr_nodes.EwmFunction.Std
    assert alpha == 0.3
    assert adjust is False
    assert bias is True
    assert min_periods == 2
    assert ignore_nulls is True


def test_ewm_var_expr_visitor() -> None:
    """Test that ewm_var is exposed and distinguished from ewm_std by its enum."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").ewm_var(alpha=0.3, bias=False).alias("ewm_var"),
    )
    ewm_exprs = _collect_ewm_function_data(q)
    assert len(ewm_exprs) == 1
    name, alpha, _, bias, _, _ = ewm_exprs[0]
    assert name == _expr_nodes.EwmFunction.Var
    assert alpha == 0.3
    assert bias is False


def test_ewm_mean_span_expr_visitor() -> None:
    """Test that only the derived alpha (not span) is visible."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]}).with_columns(
        pl.col("x").ewm_mean(span=3).alias("ewm_mean"),
    )
    ewm_exprs = _collect_ewm_function_data(q)
    assert len(ewm_exprs) == 1
    name, alpha, _, _, _, _ = ewm_exprs[0]
    assert name == _expr_nodes.EwmFunction.Mean
    # span=3 -> alpha = 2 / (span + 1)
    assert alpha == 2.0 / (3.0 + 1.0)


def test_ewm_mean_by_expr_visitor() -> None:
    """Test that ewm_mean_by exposes its half_life Duration."""
    q = pl.LazyFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "t": [datetime(2020, 1, 1), datetime(2020, 2, 1), datetime(2020, 3, 1)],
        }
    ).with_columns(
        pl.col("x").ewm_mean_by(by="t", half_life="1w2d3h4m5s6ms").alias("ewm_mean_by"),
    )
    ewm_exprs = _collect_ewm_function_data(q)
    assert len(ewm_exprs) == 1
    name, half_life = ewm_exprs[0]
    assert name == _expr_nodes.EwmFunction.MeanBy
    # Wrap<Duration> 6-tuple: (months, weeks, days, nanoseconds, parsed_int, negative)
    expected_ns = (3 * 3600 + 4 * 60 + 5) * 1_000_000_000 + 6 * 1_000_000
    assert half_life == (0, 1, 2, expected_ns, False, False)


def test_ewm_mean_by_parsed_int_expr_visitor() -> None:
    """Test the parsed_int path of the half_life Duration tuple (the `i` unit)."""
    q = pl.LazyFrame({"x": [1.0, 2.0, 3.0], "t": [1, 2, 3]}).with_columns(
        pl.col("x").ewm_mean_by(by="t", half_life="2i").alias("ewm_mean_by"),
    )
    ewm_exprs = _collect_ewm_function_data(q)
    assert len(ewm_exprs) == 1
    name, half_life = ewm_exprs[0]
    assert name == _expr_nodes.EwmFunction.MeanBy
    assert half_life == (0, 0, 0, 2, True, False)


def _collect_rolling_by_function_data(
    query: pl.LazyFrame,
) -> list[tuple[Any, ...]]:
    """Traverse a query's IR; return function_data tuples for rolling ``*_by`` exprs."""
    results: list[tuple[Any, ...]] = []

    def callback(node_traverser: Any) -> None:
        for expr_ir in node_traverser.get_exprs():
            expr_node = node_traverser.view_expression(expr_ir.node)
            if isinstance(expr_node, _expr_nodes.Function):
                name, *options = expr_node.function_data
                if isinstance(name, _expr_nodes.RollingFunctionBy):
                    results.append((name, *options))

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return results


def test_rolling_mean_by_expr_visitor() -> None:
    """Test that rolling_mean_by exposes its Duration window and closed_window."""
    q = pl.LazyFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "t": [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3)],
        }
    ).with_columns(
        pl.col("x").rolling_mean_by("t", window_size="2h").alias("rmean_by"),
    )
    rolling_exprs = _collect_rolling_by_function_data(q)
    assert len(rolling_exprs) == 1
    name, window_size, min_periods, closed, fn_params = rolling_exprs[0]
    assert name == _expr_nodes.RollingFunctionBy.MeanBy
    assert hash(name) == hash(_expr_nodes.RollingFunctionBy.MeanBy)
    # Wrap<Duration> 6-tuple: (months, weeks, days, nanoseconds, parsed_int, negative)
    assert window_size == (0, 0, 0, 2 * 3600 * 1_000_000_000, False, False)
    assert min_periods == 1
    assert closed == "right"
    assert fn_params == ()


@pytest.mark.parametrize(
    ("expr", "expected_name", "expected_fn_params"),
    [
        (pl.col("x").rolling_min_by("t", "2h"), "MinBy", ()),
        (pl.col("x").rolling_max_by("t", "2h"), "MaxBy", ()),
        (pl.col("x").rolling_sum_by("t", "2h"), "SumBy", ()),
        (pl.col("x").rolling_std_by("t", "2h"), "StdBy", (1,)),
        (pl.col("x").rolling_var_by("t", "2h", ddof=2), "VarBy", (2,)),
        (
            pl.col("x").rolling_quantile_by("t", "2h", quantile=0.25),
            "QuantileBy",
            (0.25, "nearest"),
        ),
        (pl.col("x").rolling_rank_by("t", "2h"), "RankBy", ("average", None)),
    ],
)
def test_rolling_by_variant_fn_params(
    expr: pl.Expr, expected_name: str, expected_fn_params: tuple[Any, ...]
) -> None:
    """Each rolling ``*_by`` variant exposes its enum discriminant and fn_params."""
    q = pl.LazyFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "t": [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3)],
        }
    ).with_columns(expr.alias("out"))
    rolling_exprs = _collect_rolling_by_function_data(q)
    assert len(rolling_exprs) == 1
    name, _, _, _, fn_params = rolling_exprs[0]
    assert name == getattr(_expr_nodes.RollingFunctionBy, expected_name)
    assert fn_params == expected_fn_params


def _collect_named_function_data(
    query: pl.LazyFrame, kind: type
) -> list[tuple[Any, ...]]:
    """Return function_data tuples whose name is an instance of ``kind``."""
    results: list[tuple[Any, ...]] = []

    def callback(node_traverser: Any) -> None:
        for expr_ir in node_traverser.get_exprs():
            expr_node = node_traverser.view_expression(expr_ir.node)
            if isinstance(expr_node, _expr_nodes.Function):
                name, *options = expr_node.function_data
                if isinstance(name, kind):
                    results.append((name, *options))

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return results


def test_array_expr_visitor() -> None:
    """An array function node is exposed as an ArrayFunction typed view."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.sum().alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert len(data) == 1
    (name,) = data[0]
    assert name == _expr_nodes.ArrayFunction.Sum
    assert hash(name) == hash(_expr_nodes.ArrayFunction.Sum)


@pytest.mark.parametrize(
    ("expr", "schema", "expected"),
    [
        (
            pl.col("x").arr.len(),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.Length,),
        ),
        (
            pl.col("x").arr.min(),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.Min,),
        ),
        (
            pl.col("x").arr.max(),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.Max,),
        ),
        (
            pl.col("x").arr.dot(pl.col("y")),
            {
                "x": pl.Array(pl.Float64, 3),
                "y": pl.Array(pl.Float64, 3),
            },
            (_expr_nodes.ArrayFunction.Dot,),
        ),
        (
            pl.col("x").arr.to_list(),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.ToList,),
        ),
        (
            pl.col("x").arr.var(ddof=2),
            {"x": pl.Array(pl.Float64, 3)},
            (_expr_nodes.ArrayFunction.Var, 2),
        ),
        (
            pl.col("x").arr.mean(),
            {"x": pl.Array(pl.Float64, 3)},
            (_expr_nodes.ArrayFunction.Mean,),
        ),
        (
            pl.col("x").arr.median(),
            {"x": pl.Array(pl.Float64, 3)},
            (_expr_nodes.ArrayFunction.Median,),
        ),
        (
            pl.col("x").arr.arg_min(),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.ArgMin,),
        ),
        (
            pl.col("x").arr.arg_max(),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.ArgMax,),
        ),
        (
            pl.col("x").arr.join("-", ignore_nulls=False),
            {"x": pl.Array(pl.String, 3)},
            (_expr_nodes.ArrayFunction.Join, False),
        ),
        (
            pl.col("x").arr.count_matches(1),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.CountMatches,),
        ),
        (
            pl.col("x").arr.shift(2),
            {"x": pl.Array(pl.Int64, 3)},
            (_expr_nodes.ArrayFunction.Shift,),
        ),
        (
            pl.concat_arr("x", "y"),
            {"x": pl.Array(pl.Int64, 3), "y": pl.Array(pl.Int64, 2)},
            (_expr_nodes.ArrayFunction.Concat,),
        ),
    ],
)
def test_array_variant_function_data(
    expr: pl.Expr, schema: dict[str, pl.DataType], expected: tuple[Any, ...]
) -> None:
    """Each Array variant exposes its discriminant and complete option payload."""
    q = pl.LazyFrame(schema=schema).with_columns(expr.alias("out"))
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert data == [expected]


@pytest.mark.parametrize("null_on_oob", [True, False])
def test_array_get_exposes_option(null_on_oob: bool) -> None:
    """arr.get carries its ``null_on_oob`` flag as a trailing option."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.get(0, null_on_oob=null_on_oob).alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert len(data) == 1
    name, actual_null_on_oob = data[0]
    assert name == _expr_nodes.ArrayFunction.Get
    assert actual_null_on_oob is null_on_oob


def test_array_std_exposes_ddof() -> None:
    """arr.std carries its ddof as a trailing option."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Float64, 3)}).with_columns(
        pl.col("x").arr.std(ddof=2).alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert data == [(_expr_nodes.ArrayFunction.Std, 2)]


def test_array_sort_exposes_sort_options() -> None:
    """arr.sort mirrors list.sort's public option encoding."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.sort(descending=True, nulls_last=True).alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert data == [(_expr_nodes.ArrayFunction.Sort, True, True)]


def test_array_contains_exposes_nulls_equal() -> None:
    """arr.contains carries its ``nulls_equal`` flag before the needle cast."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.contains(1, nulls_equal=False).alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert data == [(_expr_nodes.ArrayFunction.Contains, False, None)]


def test_array_explode_exposes_options() -> None:
    """arr.explode exposes both ExplodeOptions fields in declaration order."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.explode(empty_as_null=False, keep_nulls=False).alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert data == [(_expr_nodes.ArrayFunction.Explode, False, False)]


def test_array_slice_exposes_offset_and_length() -> None:
    """Fixed-width arr.slice exposes its constant offset and length."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.slice(-2, 1, as_array=True).alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert data == [(_expr_nodes.ArrayFunction.Slice, -2, 1)]


def test_array_to_struct_default_is_exposed() -> None:
    """arr.to_struct() exposes the absent name generator as ``None``."""
    q = pl.LazyFrame(schema={"x": pl.Array(pl.Int64, 3)}).with_columns(
        pl.col("x").arr.to_struct().alias("out"),
    )
    data = _collect_named_function_data(q, _expr_nodes.ArrayFunction)
    assert len(data) == 1
    name, fields = data[0]
    assert name == _expr_nodes.ArrayFunction.ToStruct
    assert fields == ("field_0", "field_1", "field_2")


def _collect_row_encode(query: pl.LazyFrame) -> list[tuple[Any, list[str]]]:
    """
    Return function_data and input names of each row_encode.

    This includes the row_encode that over(order_by=[...]) is lowered to.
    """
    results: list[tuple[Any, list[str]]] = []

    def callback(node_traverser: Any) -> None:
        for expr_ir in node_traverser.get_exprs():
            node = node_traverser.view_expression(expr_ir.node)
            if isinstance(node, _expr_nodes.Window) and node.order_by is not None:
                node = node_traverser.view_expression(node.order_by)
            if isinstance(node, _expr_nodes.Function):
                name = node.function_data[0]
                if isinstance(name, str) and name.startswith("row_encode"):
                    inputs = [
                        node_traverser.view_expression(i).name for i in node.input
                    ]
                    results.append((node.function_data, inputs))

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return results


def test_window_order_by_row_encode_visitor() -> None:
    """over(order_by=[...]) exposes its row_encode inputs and sort options."""
    q = pl.LazyFrame({"a": [1, 1, 2], "c": [3, 1, 2], "d": [1, 2, 3]}).select(
        pl.col("c")
        .rank(method="ordinal")
        .over("a", order_by=["c", "d"], descending=True, nulls_last=True)
    )
    assert _collect_row_encode(q) == [
        (
            (
                "row_encode_ordered",
                [True, True],
                [True, True],
                "always_binary_offset",
                None,
                False,
            ),
            ["c", "d"],
        )
    ]


def test_row_encode_ordered_expr_visitor() -> None:
    """An ordered row_encode exposes its per-column options and null handling."""
    q = pl.LazyFrame({"c": [3, 1, 2], "d": [1, 2, 3]}).select(
        _row_encode(
            ["c", "d"],
            descending=[True, False],
            nulls_last=[False, True],
            output="binary",
            encode_nulls=[True, False],
            propagate_nulls=True,
        )
    )
    assert _collect_row_encode(q) == [
        (
            (
                "row_encode_ordered",
                [True, False],
                [False, True],
                "always_binary",
                [True, False],
                True,
            ),
            ["c", "d"],
        )
    ]


def test_row_encode_unordered_expr_visitor() -> None:
    """An unordered row_encode exposes its output type and null handling."""
    q = pl.LazyFrame({"c": [3, 1, 2], "d": [1, 2, 3]}).select(
        _row_encode(["c", "d"], unordered=True, output="binary")
    )
    assert _collect_row_encode(q) == [
        (("row_encode_unordered", "always_binary", None, False), ["c", "d"])
    ]


@pytest.mark.parametrize(
    ("kwargs", "is_elementwise", "changes_length", "expected_is_elementwise"),
    [
        (b"\x80visitor-kwargs", True, False, True),
        (b"", False, False, False),
        (b"", True, True, False),
    ],
)
@pytest.mark.parametrize("plugin_module", [None, "polars_test_visitor_pkg._internal"])
def test_ffi_plugin_expr_visitor(
    plugin_module: str | None,
    kwargs: bytes,
    is_elementwise: bool,
    changes_length: bool,
    expected_is_elementwise: bool,
) -> None:
    """An FFI plugin exposes its dispatch metadata without loading the library."""
    from polars._plr import register_plugin_function  # type: ignore[attr-defined]

    expr = wrap_expr(
        register_plugin_function(
            plugin_path="plugins/libvisitor.so",
            plugin_module=plugin_module,
            function_name="score",
            args=[pl.col("x")._pyexpr],
            kwargs=kwargs,
            is_elementwise=is_elementwise,
            input_wildcard_expansion=False,
            returns_scalar=False,
            cast_to_supertype=False,
            pass_name_to_apply=False,
            changes_length=changes_length,
            is_deterministic=False,
        )
    )
    visitor = pl.LazyFrame(schema={"x": pl.Float64})._ldf.visit()
    [node], _ = visitor.add_expressions([expr._pyexpr])
    view = visitor.view_expression(node)
    assert isinstance(view, _expr_nodes.Function)
    assert view.function_data == (
        "ffi_plugin",
        "plugins/libvisitor.so",
        "score",
        kwargs,
        expected_is_elementwise,
    )


def _view_expression_tree(node_traverser: Any, node: int) -> list[Any]:
    """Return views of an expression and of every expression below it."""
    view = node_traverser.view_expression(node)
    if isinstance(view, _expr_nodes.Function):
        children = view.input
    elif isinstance(view, _expr_nodes.BinaryExpr):
        children = [view.left, view.right]
    elif isinstance(view, _expr_nodes.Cast):
        children = [view.expr]
    elif isinstance(view, _expr_nodes.SortBy):
        children = [view.expr, *view.by]
    elif isinstance(view, _expr_nodes.StructEval):
        children = [view.expr, *(expr_ir.node for expr_ir in view.evaluation)]
    elif isinstance(
        view, (_expr_nodes.Column, _expr_nodes.Literal, _expr_nodes.StructField)
    ):
        children = []
    else:
        msg = f"cannot find the inputs of a {type(view).__name__} node"
        raise TypeError(msg)
    return [
        view,
        *(
            v
            for child in children
            for v in _view_expression_tree(node_traverser, child)
        ),
    ]


def _view_root_expressions(query: pl.LazyFrame) -> list[Any]:
    """Return views of every expression of the root node of the optimized plan."""
    views: list[Any] = []

    def callback(node_traverser: Any) -> None:
        for expr_ir in node_traverser.get_exprs():
            views.extend(_view_expression_tree(node_traverser, expr_ir.node))

    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    return views


def _function_data(views: list[Any], kind: type) -> list[tuple[Any, ...]]:
    """Return the function_data of the Function views whose name is a ``kind``."""
    return [
        view.function_data
        for view in views
        if isinstance(view, _expr_nodes.Function)
        and isinstance(view.function_data[0], kind)
    ]


def test_bitwise_function_is_registered() -> None:
    q = pl.LazyFrame({"x": [1]}).select(pl.col("x").bitwise_count_ones())
    data = _collect_named_function_data(q, _expr_nodes.BitwiseFunction)
    assert data == [(_expr_nodes.BitwiseFunction.CountOnes,)]


def test_range_function_is_registered() -> None:
    q = pl.LazyFrame({"x": [1]}).select(pl.int_ranges(0, "x"))
    data = _collect_named_function_data(q, _expr_nodes.RangeFunction)
    assert data == [(_expr_nodes.RangeFunction.IntRanges, pl.Int64)]


def test_struct_eval_is_registered() -> None:
    q = pl.LazyFrame({"s": [{"a": 1}]}).select(
        pl.col("s").struct.with_fields(b=pl.lit(1))
    )
    view = _view_root_expressions(q)[0]
    assert isinstance(view, _expr_nodes.StructEval)
    assert view.variant == "with_fields"


def test_dynamic_group_options_is_registered() -> None:
    q = (
        pl.LazyFrame({"t": [1, 2], "x": [1, 2]})
        .group_by_dynamic("t", every="2i")
        .agg(pl.col("x").sum())
    )
    dynamic_options = []

    def callback(node_traverser: Any) -> None:
        dynamic_options.append(node_traverser.view_current_node().options.dynamic)

    q.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=callback  # type: ignore[call-overload]
    )
    [options] = dynamic_options
    assert isinstance(options, _expr_nodes.DynamicGroupOptions)
    assert options.index_column == "t"


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (pl.col("a").bin.contains(b"a"), (_expr_nodes.BinaryFunction.Contains,)),
        (pl.col("a").bin.starts_with(b"a"), (_expr_nodes.BinaryFunction.StartsWith,)),
        (pl.col("a").bin.ends_with(b"b"), (_expr_nodes.BinaryFunction.EndsWith,)),
        (pl.col("a").bin.find(b"a"), (_expr_nodes.BinaryFunction.Find,)),
        (
            pl.col("a").bin.find_many(
                [b"a"], ascii_case_insensitive=True, overlapping=True
            ),
            (_expr_nodes.BinaryFunction.FindMany, True, True, False),
        ),
        (
            pl.col("a").bin.decode("hex"),
            (_expr_nodes.BinaryFunction.HexDecode, True),
        ),
        (pl.col("a").bin.encode("hex"), (_expr_nodes.BinaryFunction.HexEncode,)),
        (
            pl.col("a").bin.decode("base64", strict=False),
            (_expr_nodes.BinaryFunction.Base64Decode, False),
        ),
        (
            pl.col("a").bin.encode("base64"),
            (_expr_nodes.BinaryFunction.Base64Encode,),
        ),
        (pl.col("a").bin.size(), (_expr_nodes.BinaryFunction.Size,)),
        (
            pl.col("a").bin.reinterpret(dtype=pl.UInt8, endianness="big"),
            (_expr_nodes.BinaryFunction.Reinterpret, pl.UInt8, False),
        ),
        (pl.col("a").bin.slice(0, 1), (_expr_nodes.BinaryFunction.Slice,)),
        (pl.col("a").bin.head(1), (_expr_nodes.BinaryFunction.Head,)),
        (pl.col("a").bin.tail(1), (_expr_nodes.BinaryFunction.Tail,)),
        (
            pl.col("a").bin.get(0, null_on_oob=True),
            (_expr_nodes.BinaryFunction.Get, True),
        ),
    ],
)
def test_binary_function_data(expr: pl.Expr, expected: tuple[Any, ...]) -> None:
    q = pl.LazyFrame(schema={"a": pl.Binary}).select(expr)
    views = _view_root_expressions(q)
    assert _function_data(views, _expr_nodes.BinaryFunction) == [expected]


@pytest.mark.parametrize(
    ("expr", "dtype", "expected"),
    [
        (
            pl.col("a").cat.len_bytes(),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.LenBytes,),
        ),
        (
            pl.col("a").cat.len_chars(),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.LenChars,),
        ),
        (
            pl.col("a").cat.starts_with("x"),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.StartsWith, "x"),
        ),
        (
            pl.col("a").cat.ends_with("y"),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.EndsWith, "y"),
        ),
        (
            pl.col("a").cat.slice(0, 1),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.Slice, 0, 1),
        ),
        (
            pl.col("a").cat.slice(-1),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.Slice, -1, None),
        ),
        (
            pl.col("a").cat.to(pl.Enum(["x", "y"]), strict=False),
            pl.UInt8,
            (_expr_nodes.CategoricalFunction.To, pl.Enum(["x", "y"]), False),
        ),
        (
            pl.col("a").cat.physical(),
            pl.Categorical,
            (_expr_nodes.CategoricalFunction.Physical,),
        ),
    ],
)
def test_categorical_function_data(
    expr: pl.Expr, dtype: pl.DataType, expected: tuple[Any, ...]
) -> None:
    q = pl.LazyFrame(schema={"a": dtype}).select(expr)
    views = _view_root_expressions(q)
    assert _function_data(views, _expr_nodes.CategoricalFunction) == [expected]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (pl.col("a").map.entries(), (_expr_nodes.MapFunction.Entries,)),
        (pl.col("a").map.keys(), (_expr_nodes.MapFunction.Keys,)),
        (pl.col("a").map.values(), (_expr_nodes.MapFunction.Values,)),
        (pl.col("a").map.len(), (_expr_nodes.MapFunction.Length,)),
        (
            pl.col("a").map.contains_key("k"),
            (_expr_nodes.MapFunction.ContainsKey, None),
        ),
        (pl.col("a").map.get("k"), (_expr_nodes.MapFunction.Get, None)),
    ],
)
def test_map_function_data(expr: pl.Expr, expected: tuple[Any, ...]) -> None:
    q = pl.LazyFrame(schema={"a": pl.Map(pl.String, pl.Int64)}).select(expr)
    views = _view_root_expressions(q)
    assert _function_data(views, _expr_nodes.MapFunction) == [expected]


@pytest.fixture
def probe_extension() -> pl.BaseExtension:
    class ProbeExtension(pl.BaseExtension):
        def __init__(self) -> None:
            super().__init__("probe.ext", pl.Int64)

    return ProbeExtension()


def test_extension_to_function_data(probe_extension: pl.BaseExtension) -> None:
    q = pl.LazyFrame(schema={"a": pl.Int64}).select(pl.col("a").ext.to(probe_extension))
    views = _view_root_expressions(q)
    assert _function_data(views, _expr_nodes.ExtensionFunction) == [
        (_expr_nodes.ExtensionFunction.To, probe_extension)
    ]


def test_extension_storage_function_data(probe_extension: pl.BaseExtension) -> None:
    q = pl.LazyFrame(schema={"a": probe_extension}).select(pl.col("a").ext.storage())
    views = _view_root_expressions(q)
    assert _function_data(views, _expr_nodes.ExtensionFunction) == [
        (_expr_nodes.ExtensionFunction.Storage,)
    ]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            pl.business_day_count("a", "b"),
            (
                _expr_nodes.BusinessFunction.BusinessDayCount,
                (True, True, True, True, True, False, False),
            ),
        ),
        (
            pl.col("a").dt.add_business_days(1),
            (
                _expr_nodes.BusinessFunction.AddBusinessDay,
                (True, True, True, True, True, False, False),
                "raise",
            ),
        ),
        (
            pl.col("a").dt.add_business_days(
                1, week_mask=[True] * 6 + [False], roll="forward"
            ),
            (
                _expr_nodes.BusinessFunction.AddBusinessDay,
                (True, True, True, True, True, True, False),
                "forward",
            ),
        ),
        (
            pl.col("a").dt.add_business_days(1, roll="backward"),
            (
                _expr_nodes.BusinessFunction.AddBusinessDay,
                (True, True, True, True, True, False, False),
                "backward",
            ),
        ),
        (
            pl.col("a").dt.is_business_day(),
            (
                _expr_nodes.BusinessFunction.IsBusinessDay,
                (True, True, True, True, True, False, False),
            ),
        ),
    ],
)
def test_business_function_data(expr: pl.Expr, expected: tuple[Any, ...]) -> None:
    q = pl.LazyFrame(schema={"a": pl.Date, "b": pl.Date}).select(expr)
    views = _view_root_expressions(q)
    assert _function_data(views, _expr_nodes.BusinessFunction) == [expected]


@pytest.mark.parametrize(
    ("expr", "variant"),
    [
        (pl.col("a").struct.eval(pl.field("x") + 1), "select"),
        (pl.col("a").struct.with_fields(pl.field("x") + 1), "with_fields"),
    ],
)
def test_struct_field_in_struct_eval(expr: pl.Expr, variant: str) -> None:
    q = pl.LazyFrame(schema={"a": pl.Struct({"x": pl.Int64})}).select(expr)
    views = _view_root_expressions(q)
    assert views[0].variant == variant
    assert [
        view.name for view in views if isinstance(view, _expr_nodes.StructField)
    ] == ["x"]


@pytest.mark.parametrize(
    ("expr", "haystack_dtype", "expected"),
    [
        (
            pl.col("n").is_in(pl.col("h")),
            pl.List(pl.Int32),
            (_expr_nodes.BooleanFunction.IsIn, False, pl.Int32),
        ),
        (
            pl.col("h").list.contains(pl.col("n")),
            pl.List(pl.Int32),
            (_expr_nodes.ListFunction.Contains, True, pl.Int32),
        ),
        (
            pl.col("h").arr.contains(pl.col("n")),
            pl.Array(pl.Int32, 2),
            (_expr_nodes.ArrayFunction.Contains, True, pl.Int32),
        ),
        (
            pl.col("h").map.contains_key(pl.col("n")),
            pl.Map(pl.Int32, pl.Int64),
            (_expr_nodes.MapFunction.ContainsKey, pl.Int32),
        ),
        (
            pl.col("h").map.get(pl.col("n")),
            pl.Map(pl.Int32, pl.Int64),
            (_expr_nodes.MapFunction.Get, pl.Int32),
        ),
    ],
)
def test_membership_exposes_needle_cast(
    expr: pl.Expr, haystack_dtype: pl.DataType, expected: tuple[Any, ...]
) -> None:
    q = pl.LazyFrame(schema={"n": pl.Int64, "h": haystack_dtype}).select(expr)
    assert _view_root_expressions(q)[0].function_data == expected


@pytest.mark.parametrize(
    ("expr", "haystack_dtype", "expected"),
    [
        (
            pl.col("n").is_in(pl.col("h")),
            pl.List(pl.Int64),
            (_expr_nodes.BooleanFunction.IsIn, False, None),
        ),
        (
            pl.col("h").list.contains(pl.col("n")),
            pl.List(pl.Int64),
            (_expr_nodes.ListFunction.Contains, True, None),
        ),
        (
            pl.col("h").arr.contains(pl.col("n")),
            pl.Array(pl.Int64, 2),
            (_expr_nodes.ArrayFunction.Contains, True, None),
        ),
        (
            pl.col("h").map.contains_key(pl.col("n")),
            pl.Map(pl.Int64, pl.Int64),
            (_expr_nodes.MapFunction.ContainsKey, None),
        ),
        (
            pl.col("h").map.get(pl.col("n")),
            pl.Map(pl.Int64, pl.Int64),
            (_expr_nodes.MapFunction.Get, None),
        ),
    ],
)
def test_membership_without_needle_cast_exposes_none(
    expr: pl.Expr, haystack_dtype: pl.DataType, expected: tuple[Any, ...]
) -> None:
    q = pl.LazyFrame(schema={"n": pl.Int32, "h": haystack_dtype}).select(expr)
    assert _view_root_expressions(q)[0].function_data == expected


def test_sort_by_sort_options_are_tuples() -> None:
    q = pl.LazyFrame(schema={"a": pl.Int64, "b": pl.Int64}).select(
        pl.col("a").sort_by(
            "b", "a", descending=[True, False], nulls_last=[False, True]
        )
    )
    view = _view_root_expressions(q)[0]
    assert view.sort_options == (False, (False, True), (True, False))


@pytest.mark.parametrize(
    ("expr", "dtype", "expected"),
    [
        (
            pl.col("a").struct.rename_fields(["y"]),
            pl.Struct({"x": pl.Int64}),
            (_expr_nodes.StructFunction.RenameFields, ("y",)),
        ),
        (
            pl.col("a").struct.drop(["x"], strict=False),
            pl.Struct({"x": pl.Int64, "y": pl.Int64}),
            (_expr_nodes.StructFunction.DropFields, ("x",), False),
        ),
        (
            pl.col("a").list.to_struct(fields=["p", "q"]),
            pl.List(pl.Int64),
            (_expr_nodes.ListFunction.ToStruct, ("p", "q")),
        ),
        (
            pl.col("a").arr.to_struct(fields=["p", "q"]),
            pl.Array(pl.Int64, 2),
            (_expr_nodes.ArrayFunction.ToStruct, ("p", "q")),
        ),
        (
            pl.col("a").top_k_by(["a", pl.col("a").abs()], k=1, reverse=[True, False]),
            pl.Int64,
            ("top_k_by", (True, False)),
        ),
    ],
)
def test_function_data_sequence_options_are_tuples(
    expr: pl.Expr, dtype: pl.DataType, expected: tuple[Any, ...]
) -> None:
    q = pl.LazyFrame(schema={"a": dtype}).select(expr)
    assert _view_root_expressions(q)[0].function_data == expected


def test_ndjson_scan_type_has_cloud_options(tmp_path: Path) -> None:
    path = tmp_path / "data.ndjson"
    pl.DataFrame({"x": [1]}).write_ndjson(path)
    q = pl.scan_ndjson(path, storage_options={"file_cache_ttl": 7})
    name, _, cloud_options = q._ldf.visit().view_current_node().scan_type
    assert name == "ndjson"
    assert json.loads(cloud_options)["file_cache_ttl"] == 7


def _append_nodes(node_traverser: Any, kind: type, nodes: list[Any]) -> None:
    current = node_traverser.get_node()
    node = node_traverser.view_current_node()
    if isinstance(node, kind):
        nodes.append(node)
    for inp in node_traverser.get_inputs():
        node_traverser.set_node(inp)
        _append_nodes(node_traverser, kind, nodes)
    node_traverser.set_node(current)


def _collect_nodes(query: pl.LazyFrame, kind: type) -> list[Any]:
    """Return the nodes of the optimized plan that are instances of ``kind``."""
    nodes: list[Any] = []
    query.collect(  # pyrefly: ignore[no-matching-overload]
        post_opt_callback=partial(  # type: ignore[call-overload]
            _append_nodes, kind=kind, nodes=nodes
        )
    )
    return nodes


@pytest.mark.parametrize(("length", "expected"), [(None, (1, None)), (1, (1, 1))])
def test_slice_node_length(
    length: int | None, expected: tuple[int, int | None]
) -> None:
    q = pl.LazyFrame({"a": [1]}).with_columns(pl.col("a").cum_sum()).slice(1, length)
    [node] = _collect_nodes(q, _ir_nodes.Slice)
    assert (node.offset, node.len) == expected


@pytest.mark.parametrize(("length", "expected"), [(None, (1, None)), (1, (1, 1))])
def test_scan_n_rows_length(
    tmp_path: Path, length: int | None, expected: tuple[int, int | None]
) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(path)
    q = pl.scan_parquet(path).slice(1, length)
    [node] = _collect_nodes(q, _ir_nodes.Scan)
    assert node.file_options.n_rows == expected


def test_join_open_ended_slice() -> None:
    lf = pl.LazyFrame({"a": [1]})
    [node] = _collect_nodes(lf.join(lf, on="a").slice(1), _ir_nodes.Join)
    assert node.options[2] == (1, None)


def test_group_by_open_ended_slice() -> None:
    q = pl.LazyFrame({"a": [1]}).group_by("a").agg(pl.len()).slice(1)
    [node] = _collect_nodes(q, _ir_nodes.GroupBy)
    assert node.options.slice == (1, None)


def test_sort_open_ended_slice() -> None:
    q = pl.LazyFrame({"a": [2, 1]}).sort("a").slice(1)
    [node] = _collect_nodes(q, _ir_nodes.Sort)
    assert node.slice[:2] == (1, None)


def test_distinct_open_ended_slice() -> None:
    q = pl.LazyFrame({"a": [1]}).unique(maintain_order=True).slice(1)
    [node] = _collect_nodes(q, _ir_nodes.Distinct)
    assert node.options[3] == (1, None)


def test_union_open_ended_slice() -> None:
    lf = pl.LazyFrame({"a": [1]})
    [node] = _collect_nodes(pl.concat([lf, lf]).slice(1), _ir_nodes.Union)
    assert node.slice == (1, None)


def test_get_dtype_binary_offset_raises() -> None:
    visitor = pl.LazyFrame(schema={"a": pl.Int64})._ldf.visit()
    [node], _ = visitor.add_expressions(
        [_row_encode(["a"], output="binary_offset")._pyexpr]
    )
    with pytest.raises(NotImplementedError, match="'BinaryOffset'"):
        visitor.get_dtype(node)

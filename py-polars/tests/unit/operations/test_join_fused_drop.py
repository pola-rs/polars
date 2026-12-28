"""Tests for column drops fused into joins."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import ComputeError
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from polars._typing import (
        EngineType,
        JoinBuildSide,
        JoinStrategy,
        JoinValidation,
        MaintainOrderJoin,
    )
    from tests.conftest import PlMonkeyPatch

NO_OPT = pl.QueryOptFlags.none()


def physical_plan(q: pl.LazyFrame) -> str:
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert plan is not None
    return plan


def check(q: pl.LazyFrame, expected: pl.DataFrame | None = None) -> None:
    if expected is None:
        expected = q.collect(optimizations=NO_OPT, engine="in-memory")
    assert_frame_equal(q.collect(engine="streaming"), expected, check_row_order=False)


@pytest.mark.parametrize("coalesce", [True, False])
@pytest.mark.parametrize("suffix", ["_right", "_R"])
def test_fused_predicate_both_sides_and_collisions(coalesce: bool, suffix: str) -> None:
    left = pl.LazyFrame(
        {"k": [1, 1, 2, 2, 3, 4], "v": [10, 20, 30, 40, 50, 60], "keep": list("abcdef")}
    )
    right = pl.LazyFrame(
        {"k": [1, 2, 2, 3, 5], "v": [15, 25, 45, 5, 99], "r": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    predicate = pl.col(f"v{suffix}") < pl.col("v")
    q = (
        left.join(right, on="k", suffix=suffix, coalesce=coalesce)
        .filter(predicate)
        .select("keep", "r")
    )
    plan = physical_plan(q)
    assert "fused predicate" in plan
    assert "project 2 / " in plan
    assert "select" not in plan

    expected = (
        left.join(right, on="k", suffix=suffix, coalesce=coalesce)
        .collect()
        .filter(predicate)
        .select("keep", "r")
    )
    check(q, expected)


def test_fused_predicate_keeps_key_and_predicate_columns() -> None:
    left = pl.LazyFrame({"k": [1, 1, 2, 3], "a": [5, 25, 35, 1], "x": [0, 1, 2, 3]})
    right = pl.LazyFrame({"k": [1, 2, 2, 3], "b": [1, 2, 30, 4], "y": [7, 8, 9, 10]})
    predicate = pl.col("b") * 2 < pl.col("a") + pl.col("k")
    full = left.join(right, on="k").collect().filter(predicate)
    for cols in (["k", "x"], ["y"], ["a", "b"], ["x", "y"], ["k", "a", "y"]):
        q = left.join(right, on="k").filter(predicate).select(cols)
        check(q, full.select(cols))


def test_fused_predicate_reordered_select_correct() -> None:
    left = pl.LazyFrame({"k": [1, 1, 2], "a": [5, 25, 35], "x": [0, 1, 2]})
    right = pl.LazyFrame({"k": [1, 2, 2], "b": [1, 2, 30]})
    q = left.join(right, on="k").filter(pl.col("b") < pl.col("a")).select("x", "k")
    check(q)


@pytest.mark.parametrize("how", ["inner", "left", "right", "full", "semi", "anti"])
@pytest.mark.parametrize("coalesce", [True, False])
def test_plain_join_drop(how: str, coalesce: bool) -> None:
    left = pl.LazyFrame(
        {"k": [1, 1, 2, 3, None], "a": [1, 2, 3, 4, 5], "x": list("abcde")}
    )
    right = pl.LazyFrame(
        {"k": [1, 2, 2, 7, None], "a": [9, 8, 7, 6, 5], "y": [0.5] * 5}
    )
    joined = left.join(right, on="k", how=how, coalesce=coalesce)  # type: ignore[arg-type]
    full = joined.collect()
    column_sets = [["x"], ["k", "x"], ["a"]]
    if how not in ("semi", "anti"):
        column_sets.append(["x", "y"])
    for cols in column_sets:
        check(joined.select(cols), full.select(cols))


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_semi_anti_drop_fused(how: str) -> None:
    left = pl.LazyFrame({"k": [1, 2, 3, 4], "a": [1, 2, 3, 4], "x": list("abcd")})
    right = pl.LazyFrame({"k": [2, 4, 6]})
    q = left.join(right, on="k", how=how).select("x")  # type: ignore[arg-type]
    # Only the input of the join is pruned, the drop is part of the join.
    plan = physical_plan(q)
    assert 'label="select\\nx"' not in plan
    assert "project 1 / " in plan
    check(q)


def test_fused_predicate_drop_many_morsels(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "32")
    n = 3000
    left = pl.LazyFrame(
        {"k": [i % 50 for i in range(n)], "a": list(range(n)), "x": list(range(n))}
    )
    right = pl.LazyFrame(
        {"k": [i % 50 for i in range(250)], "b": [i * 7 for i in range(250)]}
    )
    q = left.join(right, on="k").filter(pl.col("b") < pl.col("a")).select("k", "x")
    assert "project 2 / " in physical_plan(q)
    check(q)


def test_range_join_expression_keys_dropped() -> None:
    left = pl.LazyFrame({"id": [1, 2, 3, 4], "t": [10, 20, 30, 40], "w": list("abcd")})
    right = pl.LazyFrame({"lo": [5, 15, 25], "hi": [18, 28, 50], "z": [1.0, 2.0, 3.0]})
    q = left.join_where(
        right,
        pl.col("t") * 2 > pl.col("lo"),
        pl.col("t") * 2 <= pl.col("hi") + 3,
    )
    full = q.collect(optimizations=NO_OPT, engine="in-memory")
    assert "range-join" in physical_plan(q)
    check(q, full)
    for cols in (["w"], ["id", "z"]):
        check(q.select(cols), full.select(cols))


@pytest.mark.parametrize("flip", [False, True])
def test_range_join_single_expression_key(flip: bool) -> None:
    a = pl.LazyFrame({"p": [1, 5, 9, 12], "pv": list("wxyz")})
    b = pl.LazyFrame({"lo": [0, 6], "bv": [1, 2]})
    if flip:
        q = b.join_where(a, pl.col("lo") + 1 < pl.col("p") * 2)
    else:
        q = a.join_where(b, pl.col("p") * 2 > pl.col("lo") + 1)
    check(q)
    check(q.select("pv", "bv"))
    check(q.select("bv"))


@pytest.mark.parametrize("strategy", ["backward", "forward", "nearest"])
@pytest.mark.parametrize("use_by", [False, True])
def test_asof_expression_keys(strategy: str, use_by: bool) -> None:
    left = pl.LazyFrame(
        {"t": [1, 3, 5, 7, 9, 11], "g": [1, 1, 2, 2, 1, 2], "lv": list("abcdef")}
    )
    right = pl.LazyFrame(
        {"t": [2, 4, 6, 8, 10], "g": [1, 2, 1, 2, 1], "rv": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    if use_by:
        left, right = left.sort("g", "t"), right.sort("g", "t")
    else:
        left, right = left.sort("t"), right.sort("t")
    q = left.join_asof(
        right,
        left_on=pl.col("t") * 2,
        right_on=pl.col("t") * 2,
        by="g" if use_by else None,
        strategy=strategy,  # type: ignore[arg-type]
        coalesce=False,
    )
    check(q)
    check(q.select("lv", "rv"))
    check(q.select("lv"))


@pytest.mark.parametrize("how", ["inner", "left", "full"])
def test_sorted_join_on_expression_and_multiple_keys(how: str) -> None:
    left = pl.LazyFrame(
        {"a": [1, 1, 2, 2, 3], "b": [1, 2, 1, 2, 1], "x": list("abcde")}
    ).sort("a", "b")
    right = pl.LazyFrame(
        {"a": [1, 2, 2, 3, 4], "b": [2, 1, 2, 1, 1], "y": [1, 2, 3, 4, 5]}
    ).sort("a", "b")
    for q in (
        left.join(right, on=["a", "b"], how=how, coalesce=False),  # type: ignore[arg-type]
        left.join(
            right,
            left_on=pl.col("a") + 0,
            right_on=pl.col("a") + 0,
            how=how,  # type: ignore[arg-type]
            coalesce=False,
        ),
    ):
        check(q)
        check(q.select("x", "y"))


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize("morsel_size", [2, 100_000])
@pytest.mark.parametrize("columns", [["v"], ["k", "v_right"], ["v", "v_right"], ["k"]])
def test_outer_join_where_predicate_columns_dropped(
    how: str, morsel_size: int, columns: list[str], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    left = pl.LazyFrame({"k": [1, 1, 1, 2, 2, 3, None], "v": [1, 5, 4, 2, None, 9, 1]})
    right = pl.LazyFrame({"k": [1, 1, 2, 3, 4, None], "v": [3, 0, None, 1, 0, 2]})
    q = left.join_where(
        right,
        pl.col("k") == pl.col("k_right"),
        pl.col("v") <= pl.col("v_right"),
        how=how,  # type: ignore[arg-type]
    ).select(columns)
    check(q)


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize("morsel_size", [2, 100_000])
@pytest.mark.parametrize(
    "columns", [["v"], ["k"], ["k", "v"], ["k_r"], ["w"], ["k", "k_r", "w"]]
)
def test_coalesced_join_key_dropped_and_kept(
    how: str, morsel_size: int, columns: list[str], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    left = pl.LazyFrame({"k": [1, 1, 2, 3, 6, None], "v": [1, 5, 4, 2, 9, 1]})
    right = pl.LazyFrame({"k_r": [1, 2, 2, 4, 5, None], "w": [3, 0, 7, 1, 0, 2]})
    q = left.join(
        right,
        left_on="k",
        right_on="k_r",
        how=how,  # type: ignore[arg-type]
        coalesce=True,
    )
    # A coalesced right join outputs the right key only.
    names = q.collect_schema().names()
    q = q.select([c for c in columns if c in names] or ["v"])
    check(q)
    q = left.join(
        right,
        left_on="k",
        right_on="k_r",
        how=how,  # type: ignore[arg-type]
        coalesce=False,
    ).select(columns)
    check(q)


@pytest.mark.parametrize("morsel_size", [2, 100_000])
@pytest.mark.parametrize(
    ("columns", "fused"),
    [
        (["v"], True),
        (["w"], True),
        (["v", "w"], True),
        (["k"], None),
        (["k", "v"], True),
        (["w", "k"], False),
    ],
)
def test_full_join_coalesce_key_dropped_and_kept(
    morsel_size: int,
    columns: list[str],
    fused: bool | None,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    n = 50
    left = pl.LazyFrame({"k": [i % 7 for i in range(n)], "v": list(range(n))})
    right = pl.LazyFrame({"k_r": [i % 5 + 3 for i in range(n)], "w": list(range(n))})
    q = left.join(right, left_on="k", right_on="k_r", how="full", coalesce=True).select(
        columns
    )
    # The final select is gone when the drop was fused into the join (not checked for
    # `k`: an input select of that name exists too).
    final_select = 'label="select\\n' + ", ".join(columns) + '"'
    if fused is not None:
        assert (final_select not in physical_plan(q)) == fused
    check(q)


@pytest.mark.parametrize("build_side", ["force_left", "force_right"])
def test_full_join_coalesce_repeated_left_key(build_side: JoinBuildSide) -> None:
    left = pl.LazyFrame({"k": [2, 1, 4], "l": ["L2", "L1", "L4"]})
    right = pl.LazyFrame({"r": [3, 1, 5], "s": [6, 1, 5], "v": ["R3", "R1", "R5"]})
    q = left.join(
        right,
        left_on=["k", "k"],
        right_on=["r", "s"],
        how="full",
        coalesce=True,
        build_side=build_side,
    )
    expected = pl.DataFrame(
        {
            "k": [1, 2, 3, 4, 5],
            "l": ["L1", "L2", None, "L4", None],
            "v": ["R1", None, "R3", None, "R5"],
        }
    )
    assert "equi-join" in physical_plan(q)
    check(q, expected)
    check(q.select("l", "v"), expected.select("l", "v"))


@pytest.mark.parametrize("how", ["left", "right", "full"])
@pytest.mark.parametrize("columns", [["v"], ["k", "w"], ["w"], ["v", "w"]])
def test_fused_predicate_many_unmatched_build_rows(
    how: str, columns: list[str], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "16")
    n = 1000
    left = pl.LazyFrame(
        {"k": [i % 500 for i in range(n)], "v": list(range(n)), "p": list(range(n))}
    )
    right = pl.LazyFrame(
        {
            "k": [i % 500 + (i % 3) * 400 for i in range(n)],
            "w": list(range(n)),
            "q": [i * 3 % 7 for i in range(n)],
        }
    )
    q = left.join_where(
        right,
        pl.col("k") == pl.col("k_right"),
        pl.col("p") < pl.col("q") * 100,
        how=how,  # type: ignore[arg-type]
    ).select(columns)
    check(q)


def assert_join_projection(plan: str, kind: str, projection: str) -> None:
    assert any(
        f'label="{kind}\\n' in line and projection in line for line in plan.splitlines()
    )


def test_merge_join_fused_drop() -> None:
    left = pl.LazyFrame({"k": [None, 1, 1, 3], "lp": ["d", "a", "b", "c"]}).set_sorted(
        "k"
    )
    right = pl.LazyFrame({"k": [None, 1, 1, 2], "rp": [0, 20, 30, 10]}).set_sorted("k")
    for coalesce in (True, False):
        full = left.join(right, on="k", how="full", coalesce=coalesce, suffix="_R")
        expected = full.collect(engine="in-memory")
        query = full.select("lp", "rp")
        assert_join_projection(
            physical_plan(query), "merge-join", f"project 2 / {expected.width}: lp, rp"
        )
        check(query, expected.select("lp", "rp"))

    query = full.select("lp", "k_R", "rp")
    assert_join_projection(
        physical_plan(query), "merge-join", "project 3 / 4: lp, k_R, rp"
    )
    check(query, expected.select("lp", "k_R", "rp"))

    only_right = full.select("rp")
    assert_join_projection(physical_plan(only_right), "merge-join", "project 1 / 3: rp")
    check(only_right, expected.select("rp"))

    reordered = full.select("rp", "lp")
    assert 'label="select\\nrp, lp"' in physical_plan(reordered)
    check(reordered, expected.select("rp", "lp"))

    stacked = query.select("lp", "rp")
    options = pl.QueryOptFlags(projection_pushdown=False, fast_projection=False)
    plan = stacked.show_graph(
        engine="streaming",
        plan_stage="physical",
        raw_output=True,
        optimizations=options,
    )
    assert plan is not None
    assert_join_projection(plan, "merge-join", "project 2 / 4: lp, rp")
    assert 'label="select\\nlp, k_R, rp"' not in plan
    assert 'label="select\\nlp, rp"' not in plan
    assert_frame_equal(
        stacked.collect(engine="streaming", optimizations=options),
        expected.select("lp", "rp"),
        check_row_order=False,
    )


def test_range_join_fused_drop() -> None:
    point = pl.LazyFrame({"p": [1, 5, 8, 10, None], "lp": list("abcde")})
    interval = pl.LazyFrame(
        {"lo": [0, 4, 9, None], "hi": [6, 10, 10, 10], "rp": [1, 2, 3, 4]}
    )
    p, lo, hi = pl.col("p"), pl.col("lo"), pl.col("hi")
    for full, cols in (
        (point.join_where(interval, lo < p), ["lp", "rp"]),
        (point.join_where(interval, lo < p, p <= hi), ["lp", "rp"]),
        (interval.join_where(point, lo < p, p <= hi), ["rp"]),
        (point.join_where(interval, lo < p * 2, p * 2 <= hi + 3), ["lp", "rp"]),
    ):
        query = full.select(cols)
        assert_join_projection(
            physical_plan(query), "range-join", f"project {len(cols)} / "
        )
        check(query)


def test_grouped_asof_join_fused_drop() -> None:
    left = pl.LazyFrame(
        {"g": [1, 1, 2, 3], "t": [1, 4, 5, 7], "lp": list("bcad")}
    ).set_sorted("g", "t")
    right = pl.LazyFrame(
        {"g": [1, 1, 2], "t": [2, 3, 4], "rp": [10, 15, 20]}
    ).set_sorted("g", "t")
    full = left.join_asof(right, on="t", by="g", coalesce=False, suffix="_R")
    query = full.select("lp", "rp")
    expected = pl.DataFrame({"lp": list("bcad"), "rp": [None, 15, 20, None]})
    assert_join_projection(physical_plan(query), "asof-join", "project 2 / 5: lp, rp")
    assert_frame_equal(query.collect(engine="streaming"), expected)

    query = full.select("lp", "t_R", "rp")
    assert_join_projection(
        physical_plan(query), "asof-join", "project 3 / 5: lp, t_R, rp"
    )
    assert_frame_equal(
        query.collect(engine="streaming"),
        expected.insert_column(1, pl.Series("t_R", [None, 3, 4, None])),
    )

    query = full.select("lp")
    assert_join_projection(physical_plan(query), "asof-join", "project 1 / 4: lp")
    assert_frame_equal(query.collect(engine="streaming"), expected.select("lp"))


def test_ungrouped_asof_join_fused_drop_only_right_payload() -> None:
    left = pl.LazyFrame({"left_t": [0, 2, 3, 8]}).set_sorted("left_t")
    right = pl.LazyFrame({"right_t": [1, 5, 7], "rp": [10, 50, 70]}).set_sorted(
        "right_t"
    )
    query = left.join_asof(right, left_on="left_t", right_on="right_t").select("rp")
    assert_join_projection(physical_plan(query), "asof-join", "project 1 / 3: rp")
    assert_frame_equal(
        query.collect(engine="streaming"), pl.DataFrame({"rp": [None, 10, 10, 70]})
    )


# `v` is in both inputs, and there are matched, unmatched and null keys on both sides.
UNIQUE_LEFT = pl.LazyFrame(
    {"k": [3, 1, None, 5, 2], "v": [1, 2, 3, 4, 5], "a": list("abcde")}
)
UNIQUE_RIGHT = pl.LazyFrame(
    {"k": [2, None, 7, 3, 1], "v": [6, 7, 8, 9, 10], "b": list("vwxyz")}
)
REPEATED_LEFT = pl.concat([UNIQUE_LEFT, UNIQUE_LEFT.with_columns(pl.col("v") + 20)])
REPEATED_RIGHT = pl.concat([UNIQUE_RIGHT, UNIQUE_RIGHT.with_columns(pl.col("v") + 20)])


def join_inputs(validate: JoinValidation) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    left = UNIQUE_LEFT if validate[0] == "1" else REPEATED_LEFT
    right = UNIQUE_RIGHT if validate[-1] == "1" else REPEATED_RIGHT
    return left, right


@pytest.mark.parametrize("coalesce", [True, False, None])
@pytest.mark.parametrize(
    ("how", "validate"),
    [
        *((how, "m:m") for how in ("inner", "left", "right", "full", "semi", "anti")),
        # The other joins do not support validation.
        *(
            (how, validate)
            for how in ("inner", "left", "full")
            for validate in ("1:1", "1:m", "m:1")
        ),
    ],
)
def test_join_key_drop_engine_parity(
    how: JoinStrategy, validate: JoinValidation, coalesce: bool | None
) -> None:
    left, right = join_inputs(validate)
    orders: list[MaintainOrderJoin] = ["none", "left_right", "right_left"]
    for right_on, nulls_equal, maintain_order in product(
        ["k", "k_r"], [False, True], orders
    ):
        joined = left.join(
            right.rename({"k": right_on}),
            left_on="k",
            right_on=right_on,
            how=how,
            suffix="_R",
            validate=validate,
            nulls_equal=nulls_equal,
            coalesce=coalesce,
            maintain_order=maintain_order,
        )
        full = joined.collect(optimizations=NO_OPT, engine="in-memory")
        payload = [c for c in full.columns if not c.startswith("k")]
        # The last selection drops the column that causes the suffix.
        for columns in (payload, payload[-2:]):
            q = joined.select(columns)
            expected = full.select(columns)
            for out in (
                q.collect(engine="in-memory"),
                q.collect(engine="streaming"),
                q.collect(optimizations=NO_OPT, engine="in-memory"),
                q.collect(optimizations=NO_OPT, engine="streaming"),
            ):
                assert_frame_equal(
                    out, expected, check_row_order=maintain_order != "none"
                )


@pytest.mark.parametrize("how", ["inner", "left", "full"])
@pytest.mark.parametrize("coalesce", [True, False])
def test_in_memory_join_fused_drop(
    how: JoinStrategy,
    coalesce: bool,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    left, right = join_inputs("1:1")
    joined = left.join(right, on="k", how=how, coalesce=coalesce, validate="1:1")
    # Projection pushdown already removes an unused `k_right`, except for a full join.
    width = 6 if how == "full" and not coalesce else 5
    q = joined.select("v", "a", "v_right", "b")
    projection = f"project 4 / {width}: v, a, v_right, b"

    # The streaming engine falls back to the in-memory engine for the validation.
    plan = physical_plan(q)
    assert_join_projection(plan, "in-memory-join", projection)
    assert 'label="select' not in plan

    # The in-memory engine only shows the fused drop in its verbose output.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    engines: list[EngineType] = ["in-memory", "streaming"]
    for engine in engines:
        capfd.readouterr()
        q.collect(engine=engine)
        assert f"join {projection}" in capfd.readouterr().err

    # A reordering is not fused.
    reordered = joined.select("b", "a")
    assert 'label="select\\nb, a"' in physical_plan(reordered)
    check(reordered)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("validate", ["1:1", "1:m", "m:1"])
def test_join_key_drop_keeps_validation(
    engine: EngineType, validate: JoinValidation
) -> None:
    q = REPEATED_LEFT.join(REPEATED_RIGHT, on="k", validate=validate).select("a", "b")
    with pytest.raises(ComputeError, match=f"did not fulfill {validate} validation"):
        q.collect(engine=engine)


@pytest.mark.parametrize("validate", ["m:m", "1:1"])
@pytest.mark.parametrize("how", ["inner", "left", "full"])
def test_shared_join_different_drops(
    how: JoinStrategy, validate: JoinValidation
) -> None:
    left, right = join_inputs(validate)
    joined = left.join(
        right, on="k", how=how, validate=validate, maintain_order="left_right"
    )
    full = joined.collect(optimizations=NO_OPT, engine="in-memory")
    q = pl.concat(
        [joined.select("a", "v_right"), joined.select("v", "b")], how="horizontal"
    )
    # Both drops read the same join.
    plan = q.explain()
    assert "CACHE" in plan
    assert_frame_equal(
        q.collect(engine="in-memory"), full.select("a", "v_right", "v", "b")
    )
    assert_frame_equal(
        q.collect(engine="streaming"), full.select("a", "v_right", "v", "b")
    )
    assert_frame_equal(
        q.collect(optimizations=NO_OPT), full.select("a", "v_right", "v", "b")
    )

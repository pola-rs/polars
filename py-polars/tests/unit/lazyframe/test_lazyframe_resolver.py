from __future__ import annotations

import asyncio
import gc
import os
import pickle
import re
import subprocess
import sys
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, ContextVar
from functools import reduce
from itertools import chain, cycle
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

import polars as pl
from polars._plr import ComputeError
from polars.exceptions import ShapeError
from polars.io.plugins import register_io_source
from polars.lazyframe.resolver import LazyFrameResolver
from polars.lazyframe.resolver._resolver import (
    ResolvedLazyFrameProps,
    _ResolveBeforeJoinOrder,
    _SharedSchemaResolver,
)
from polars.testing.asserts.frame import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator
    from pathlib import Path

    from polars._typing import EngineType, SchemaDict
    from polars.lazyframe.resolver._resolver import FilterExpr
    from tests.conftest import PlMonkeyPatch


class InMemoryLazyFrameResolver(LazyFrameResolver):  # noqa: D101
    def __init__(
        self,
        lf: pl.LazyFrame,
        *,
        cse_eq: Callable[
            [InMemoryLazyFrameResolver, InMemoryLazyFrameResolver], bool
        ] = LazyFrameResolver.cse_eq,
        use_filter_drop_columns_idx: bool = False,
    ) -> None:
        self.lf = lf
        self.cse_eq_f = cse_eq
        self.use_filter_drop_columns_idx = use_filter_drop_columns_idx

    def schema(self) -> SchemaDict:
        return self.lf.collect_schema()

    def resolve_lazyframe(
        self,
        *,
        projection: list[str] | None,
        limit: int | None,
        filters: list[FilterExpr],
        filter_columns: list[str],
        filter_drop_columns_idx: int | None,
        existing_resolved_version_key: str | None,
    ) -> pl.LazyFrame | tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
        lf = self.lf

        if limit is not None:
            lf = lf.head(limit)

        if projection is not None:
            lf = lf.select(projection) if projection else lf.drop("*")

        applied_filters = set()

        if filters:
            lf = lf.filter(reduce(pl.Expr.__and__, (x.expr for x in filters)))
            applied_filters = set(range(len(filters)))

            if self.use_filter_drop_columns_idx and filter_drop_columns_idx is not None:
                assert projection is not None
                names = projection[:filter_drop_columns_idx]

                lf = lf.select(names) if names else lf.drop("*")

        if self.use_filter_drop_columns_idx and applied_filters:
            return lf, ResolvedLazyFrameProps(applied_filters=applied_filters)

        return lf

    def cse_eq(self, other: object) -> bool:
        assert isinstance(other, InMemoryLazyFrameResolver)
        return self.cse_eq_f(self, other)


def test_lazyframe_resolver() -> None:
    resolver = InMemoryLazyFrameResolver(
        pl.LazyFrame({"a": [0, 1, 2], "b": ["a", "b", "c"]})
    )
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    lf = resolver.lazy()

    assert_frame_equal(
        lf.collect(),
        pl.DataFrame({"a": [0, 1, 2], "b": ["a", "b", "c"]}),
    )

    q = lf.filter(pl.col("a") == 0)
    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": [0], "b": ["a"]}),
    )

    q = lf.filter(pl.col("a") == 0).drop("*")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(height=1),
    )

    assert resolver.resolve_lazyframe.call_args.kwargs["projection"] == ["a"]
    assert resolver.resolve_lazyframe.call_args.kwargs["filter_drop_columns_idx"] == 0

    q = lf.slice(1, 1).drop("*")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(height=1),
    )

    q = lf.filter(pl.col("a") == 0).select(pl.len())

    assert q.collect().item() == 1


def test_lazyframe_resolver_optimizes_after_resolving(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    path = tmp_path / "fact.parquet"
    pl.DataFrame({"k": range(1000), "v": range(1000)}).write_parquet(
        path, row_group_size=100, statistics="full"
    )
    resolver = InMemoryLazyFrameResolver(pl.scan_parquet(path))
    lf = resolver.lazy()
    build = pl.LazyFrame({"k": [5, 6], "e": [0, 1]}).filter(pl.col("e") >= 0)

    # The scan only exists after the resolver is called: it still gets the runtime
    # filter of the join and its pushed down projection.
    q = lf.join(build, on="k").select("e")
    plan = q.explain(engine="streaming")
    assert 'SELECTION: col("k").dynamic_predicate()' in plan
    assert "PROJECT 1/2 COLUMNS" in plan
    assert q.collect(engine="streaming").sort("e").to_dict(as_series=False) == {
        "e": [0, 1]
    }

    # Common subexpressions are eliminated in the resolved plan.
    q = lf.with_columns(a=pl.col("k") * 3 + 1, b=pl.col("k") * 3 + 2).select("a", "b")
    assert "__POLARS_CSER_" in q.explain(engine="streaming")
    assert q.collect(engine="streaming").head(2).to_dict(as_series=False) == {
        "a": [1, 4],
        "b": [2, 5],
    }


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_file_skipped_predicate_on_pruned_column(
    tmp_path: Path, engine: EngineType
) -> None:
    for part in (1, 2):
        (tmp_path / f"part={part}").mkdir()
        pl.DataFrame({"v": [part * 10, part * 10 + 1]}).write_parquet(
            tmp_path / f"part={part}" / "0.parquet"
        )

    resolver = InMemoryLazyFrameResolver(
        pl.scan_parquet(tmp_path, hive_partitioning=True)
    )

    # The hive filter is fully consumed by skipping files, and the late projection
    # pushdown then removes the column it references from the scan.
    q = resolver.lazy().filter(pl.col("part") == 1).select("v")
    assert_frame_equal(
        q.collect(engine=engine),
        pl.DataFrame({"v": [10, 11]}),
        check_row_order=False,
    )


def test_lazyframe_resolver_uses_ordinary_schema() -> None:
    class Resolver(InMemoryLazyFrameResolver):
        def _schema_for_query(self) -> None:
            pytest.fail("called an unrelated helper on the custom resolver")

        _should_share_schema = _schema_for_query
        _try_shared_schema = _schema_for_query

    lf = pl.LazyFrame({"a": [1]})
    assert Resolver(lf).lazy().collect_schema() == lf.collect_schema()


def _reused_scan_branches(lf: pl.LazyFrame) -> pl.LazyFrame:
    return pl.concat([lf.filter(pl.col("a") == i) for i in range(4)])


def test_lazyframe_resolver_shared_schema() -> None:
    class Resolver(_SharedSchemaResolver, InMemoryLazyFrameResolver):
        def __init__(self, lf: pl.LazyFrame) -> None:
            super().__init__(lf)
            self.calls: list[str] = []

        def schema(self) -> SchemaDict:
            self.calls.append("schema")
            return super().schema()

        def _try_shared_schema(self) -> SchemaDict | None:
            self.calls.append("shared")
            return self.lf.collect_schema()

        def _unshared_schema(self) -> SchemaDict:
            self.calls.append("unshared")
            return self.lf.collect_schema()

    resolver = Resolver(pl.LazyFrame({"a": [0, 1, 2, 3]}))
    q = _reused_scan_branches(resolver.lazy())

    assert q.collect_schema() == pl.Schema({"a": pl.Int64})
    assert resolver.calls == ["shared"]
    assert q.collect().height == 4


_DECLINING_SHARED_SCHEMA_SCRIPT = """
import os
import sys
import warnings

# One core makes the thread that finished the first task likely to be preempted
# before it is idle again.
os.sched_setaffinity(0, {int(sys.argv[1])})

import polars as pl
from polars.lazyframe.resolver import LazyFrameResolver
from polars.lazyframe.resolver._resolver import _SharedSchemaResolver

class Resolver(_SharedSchemaResolver, LazyFrameResolver):
    def schema(self):
        return {"a": pl.Int64}

    def _try_shared_schema(self):
        return None

    def _unshared_schema(self):
        return {"a": pl.Int64}

    def resolve_lazyframe(self, **kwargs):
        return pl.LazyFrame({"a": [1]})

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert Resolver().lazy().collect_schema() == pl.Schema({"a": pl.Int64})
assert [str(w.message) for w in caught] == []
"""


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="needs to pin the process to a core"
)
def test_lazyframe_resolver_schema_fallback_does_not_hit_the_blocking_limit() -> None:
    # The shared attempt and the fallback to the unshared schema run in one blocking
    # task: as two, the second can need a new thread while the first is not idle yet,
    # which at a limit of 2 warned (a race: about one run in twenty on one core).
    env = {**os.environ, "POLARS_MAX_BLOCKING_THREAD_COUNT": "2"}
    cpus = sorted(os.sched_getaffinity(0))

    def run(i: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                _DECLINING_SHARED_SCHEMA_SCRIPT,
                str(cpus[i % len(cpus)]),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    # A subprocess per trial: the pool's size is read once, the warning given once.
    with ThreadPoolExecutor(8) as executor:
        failures = [r.stderr for r in executor.map(run, range(64)) if r.returncode]
    assert failures == []


def test_lazyframe_resolver_shared_schema_declined() -> None:
    class Resolver(_SharedSchemaResolver, InMemoryLazyFrameResolver):
        def __init__(self, lf: pl.LazyFrame) -> None:
            super().__init__(lf)
            self.calls: list[str] = []

        def _try_shared_schema(self) -> SchemaDict | None:
            self.calls.append("shared")
            return None

        def _unshared_schema(self) -> SchemaDict:
            self.calls.append("unshared")
            return self.lf.collect_schema()

    resolver = Resolver(pl.LazyFrame({"a": [0, 1, 2, 3]}))
    q = _reused_scan_branches(resolver.lazy())

    assert q.collect_schema() == pl.Schema({"a": pl.Int64})
    # One attempt is shared; each declined visit then fetches its own schema.
    assert resolver.calls.count("shared") == 1
    assert resolver.calls.count("unshared") == 4
    assert "schema" not in resolver.calls


def test_lazyframe_resolver_shared_schema_declined_partial_failure() -> None:
    class Resolver(_SharedSchemaResolver, InMemoryLazyFrameResolver):
        def __init__(self, lf: pl.LazyFrame) -> None:
            super().__init__(lf)
            self.lock = threading.Lock()
            self.shared = 0
            self.unshared = 0

        def _try_shared_schema(self) -> SchemaDict | None:
            with self.lock:
                self.shared += 1
            return None

        def _unshared_schema(self) -> SchemaDict:
            with self.lock:
                self.unshared += 1
                first = self.unshared == 1
            if first:
                return self.lf.collect_schema()
            msg = "schema failed"
            raise ValueError(msg)

    resolver = Resolver(pl.LazyFrame({"a": [0, 1, 2, 3]}))
    q = _reused_scan_branches(resolver.lazy())

    with pytest.raises(ValueError, match="schema failed"):
        q.collect_schema()
    assert resolver.shared == 1

    # The one branch that succeeded must not have cached the schema for the others.
    with pytest.raises(ValueError, match="schema failed"):
        q.collect_schema()
    assert resolver.shared == 2


class _CountingSharedResolver(_SharedSchemaResolver, InMemoryLazyFrameResolver):
    shared_calls = 0

    def _try_shared_schema(self) -> SchemaDict | None:
        type(self).shared_calls += 1
        return self.lf.collect_schema()


def test_lazyframe_resolver_shared_schema_after_pickle() -> None:
    resolver = _CountingSharedResolver(pl.LazyFrame({"a": [0, 1, 2, 3]}))
    q = _reused_scan_branches(resolver.lazy())
    unpickled = pickle.loads(pickle.dumps(q))

    assert unpickled.explain() == q.explain()
    assert unpickled.explain(optimized=False) == q.explain(optimized=False)
    assert_frame_equal(unpickled.collect(), q.collect())

    # On a fresh plan (empty schema slot) the clones must still share one attempt.
    q = _reused_scan_branches(
        _CountingSharedResolver(pl.LazyFrame({"a": [0, 1, 2, 3]})).lazy()
    )
    _CountingSharedResolver.shared_calls = 0
    unpickled = pickle.loads(pickle.dumps(q))
    assert unpickled.collect_schema() == pl.Schema({"a": pl.Int64})
    assert _CountingSharedResolver.shared_calls == 1


def test_lazyframe_resolver_not_opted_in_schema() -> None:
    class Resolver(InMemoryLazyFrameResolver):
        def __init__(self, lf: pl.LazyFrame) -> None:
            super().__init__(lf)
            self.calls = 0

        def schema(self) -> SchemaDict:
            self.calls += 1
            return super().schema()

    resolver = Resolver(pl.LazyFrame({"a": [0, 1, 2, 3]}))
    q = _reused_scan_branches(resolver.lazy())

    assert q.collect_schema() == pl.Schema({"a": pl.Int64})
    # Unchanged: every branch asks for its own schema.
    assert resolver.calls == 4


@pytest.mark.parametrize("n_columns", [1, 2])
def test_lazyframe_resolver_count_pushdown(tmp_path: Path, n_columns: int) -> None:
    source = pl.scan_parquet(
        tmp_path / "missing.parquet",
        schema={f"column_{i}": pl.Int64 for i in range(n_columns)},
        _row_count=(7, 0),
    )
    resolver = InMemoryLazyFrameResolver(source)
    resolver.resolve_lazyframe = Mock(return_value=source)  # type: ignore[method-assign]

    result = resolver.lazy().select(pl.len()).collect()

    assert result.item() == 7
    assert resolver.resolve_lazyframe.call_args.kwargs["projection"] == []


def test_lazyframe_resolver_filter() -> None:
    lf = pl.LazyFrame(
        {
            "a": [0, 1],
            "mask": [True, False],
        }
    )
    resolver = InMemoryLazyFrameResolver(lf, use_filter_drop_columns_idx=True)
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    q = resolver.lazy().filter("mask").drop("*")
    plan = q.explain()

    assert plan.startswith("simple π 0/0 []")
    assert 'FILTER col("mask")' in plan
    assert resolver.resolve_lazyframe.call_args.kwargs["filter_drop_columns_idx"] == 0
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(height=1),
    )


def test_lazyframe_resolver_slice_with_filter() -> None:
    # A slice pushed into the resolver must still be applied, also when the
    # resolver reports that it applied the filters itself. The resolver is only
    # given `limit` (= offset + len), so it can never apply the offset.
    lf = pl.LazyFrame({"a": [0, 1, 2, 3]})

    resolver = InMemoryLazyFrameResolver(lf, use_filter_drop_columns_idx=True)
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    q = resolver.lazy().slice(1, 2).filter(pl.col("a") != 2)
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1]}))

    # Filters are not handed to a resolver that already carries a slice - the
    # protocol cannot express "slice, then filter".
    kwargs = resolver.resolve_lazyframe.call_args.kwargs
    assert kwargs["limit"] == 3
    assert kwargs["filters"] == []

    # A negative offset is not expressible as a limit at all.
    resolver = InMemoryLazyFrameResolver(lf, use_filter_drop_columns_idx=True)
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    q = resolver.lazy().slice(-3, 2).filter(pl.col("a") != 2)
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1]}))

    kwargs = resolver.resolve_lazyframe.call_args.kwargs
    assert kwargs["limit"] is None
    assert kwargs["filters"] == []


def test_lazyframe_resolver_open_ended_slice_has_no_limit() -> None:
    lf = pl.LazyFrame({"a": [0, 1, 2, 3]})

    resolver = InMemoryLazyFrameResolver(lf)
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    assert_frame_equal(resolver.lazy().slice(1).collect(), lf.collect().slice(1))
    assert resolver.resolve_lazyframe.call_args.kwargs["limit"] is None


def test_lazyframe_resolver_cse_gating(
    capfd: pytest.CaptureFixture[str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    msg = "found multiple sources; run comm_subplan_elim"

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")

        # No resolvers at all - CSE must not be forced.
        capfd.readouterr()
        pl.LazyFrame({"a": [1]}).filter(pl.col("a") == 1).collect()
        assert msg not in capfd.readouterr().err

        # Distinct resolvers - `cse_eq` is False, so there is nothing to eliminate.
        capfd.readouterr()
        pl.concat(
            [
                InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]})).lazy(),
                InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]})).lazy(),
            ]
        ).collect()
        assert msg not in capfd.readouterr().err

        # Two references to a resolver that reports itself as CSE-equal.
        resolver = InMemoryLazyFrameResolver(
            pl.LazyFrame({"a": [1]}),
            cse_eq=lambda self, other: self is other,
        )
        lf = resolver.lazy()

        capfd.readouterr()
        pl.concat([lf, lf]).collect()
        assert msg in capfd.readouterr().err


def test_lazyframe_resolver_deshare_cache_verbose(
    capfd: pytest.CaptureFixture[str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    msg = "call_dsl_resolvers: split shared memory caches"

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")

        # A single resolver shares its cache with nobody.
        capfd.readouterr()
        InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]})).lazy().collect()
        assert msg not in capfd.readouterr().err

        # The same resolver referenced twice shares one cache, which is split.
        lf = InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]})).lazy()

        capfd.readouterr()
        pl.concat([lf, lf]).collect()
        assert f"{msg} (n = 1)" in capfd.readouterr().err


def test_lazyframe_resolver_cse() -> None:
    resolver = InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]}))
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    lf = resolver.lazy()
    q = pl.concat([lf, lf])
    plan = q.explain()

    assert "CACHE" not in plan
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 1]}))
    assert resolver.resolve_lazyframe.call_count == 2

    def object_id_eq(self: LazyFrameResolver, other: LazyFrameResolver) -> bool:
        return self is other

    resolver = InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]}), cse_eq=object_id_eq)
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    lf = resolver.lazy()
    q = pl.concat([lf, lf])
    plan = q.explain()

    assert plan.count("CACHE") == 2
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 1]}))
    assert resolver.resolve_lazyframe.call_count == 1


def test_lazyframe_resolver_cse_after_pickle() -> None:
    def values_eq(
        self: InMemoryLazyFrameResolver,
        other: InMemoryLazyFrameResolver,
    ) -> bool:
        return pl.DataFrame.equals(self.lf.collect(), other.lf.collect())

    resolver = InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]}), cse_eq=values_eq)
    lf = resolver.lazy()
    q = pl.concat(
        [
            pickle.loads(pickle.dumps(lf)),
            pickle.loads(pickle.dumps(lf)),
        ]
    )
    plan = q.explain()

    assert plan.count("CACHE") == 2
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 1]}))


@pytest.mark.may_fail_lazy_schema  # reason: stateful-resolver
def test_lazyframe_resolver_versioned_caching() -> None:
    resolver = InMemoryLazyFrameResolver(pl.LazyFrame({"a": [1]}))
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]

    lf = resolver.lazy()

    # Unversioned return is not re-called
    assert_frame_equal(lf.collect(), pl.DataFrame({"a": [1]}))
    assert_frame_equal(lf.collect(), pl.DataFrame({"a": [1]}))
    assert resolver.resolve_lazyframe.call_count == 1

    class VersionedResolver(InMemoryLazyFrameResolver):
        def __init__(
            self,
            lf: pl.LazyFrame,
            *,
            cse_eq: Callable[
                [InMemoryLazyFrameResolver, InMemoryLazyFrameResolver], bool
            ] = LazyFrameResolver.cse_eq,
        ) -> None:
            super().__init__(lf, cse_eq=cse_eq)
            self.version_keys_iter = chain([1, 2], cycle([3]))
            self.last_resolved_lazyframe: (
                tuple[pl.LazyFrame | None, ResolvedLazyFrameProps] | None
            ) = None

        def resolve_lazyframe(
            self,
            *,
            projection: list[str] | None,
            limit: int | None,
            filters: list[FilterExpr],
            filter_columns: list[str],
            filter_drop_columns_idx: int | None,
            existing_resolved_version_key: str | None,
        ) -> pl.LazyFrame | tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
            version_key = next(self.version_keys_iter)

            self.lf = self.lf.with_columns(version=version_key)
            lf = None

            if existing_resolved_version_key != str(version_key):
                lf = super().resolve_lazyframe(
                    projection=projection,
                    limit=limit,
                    filters=filters,
                    filter_columns=filter_columns,
                    filter_drop_columns_idx=filter_drop_columns_idx,
                    existing_resolved_version_key=existing_resolved_version_key,
                )

                assert isinstance(lf, pl.LazyFrame)

            ret = lf, ResolvedLazyFrameProps(version_key=str(version_key))

            self.last_resolved_lazyframe = ret  # type: ignore[assignment]

            return ret  # type: ignore[return-value]

    resolver = VersionedResolver(pl.LazyFrame({"version": [-1]}))
    lf = resolver.lazy()

    def last_resolved() -> tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
        assert resolver.last_resolved_lazyframe is not None
        return resolver.last_resolved_lazyframe

    assert lf.collect().item() == 1
    assert isinstance(last_resolved()[0], pl.LazyFrame)

    assert lf.collect().item() == 2
    assert isinstance(last_resolved()[0], pl.LazyFrame)

    assert lf.collect().item() == 3
    assert isinstance(last_resolved()[0], pl.LazyFrame)

    assert lf.collect().item() == 3
    assert last_resolved()[0] is None

    # Change in resolve parameters requires re-resolve.
    assert lf.drop("version").collect().shape == (1, 0)
    assert isinstance(last_resolved()[0], pl.LazyFrame)


def test_lazyframe_resolver_applied_filters() -> None:
    class FilterOverrideResolver(InMemoryLazyFrameResolver):
        def __init__(
            self,
            lf: pl.LazyFrame,
            *,
            applied_filters: set[int],
            cse_eq: Callable[
                [InMemoryLazyFrameResolver, InMemoryLazyFrameResolver], bool
            ] = LazyFrameResolver.cse_eq,
        ) -> None:
            super().__init__(lf, cse_eq=cse_eq)
            self.applied_filters = applied_filters

        def resolve_lazyframe(
            self,
            *,
            projection: list[str] | None,
            limit: int | None,
            filters: list[FilterExpr],
            filter_columns: list[str],
            filter_drop_columns_idx: int | None,
            existing_resolved_version_key: str | None,
        ) -> pl.LazyFrame | tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
            del filters

            lf = super().resolve_lazyframe(
                projection=projection,
                limit=limit,
                filters=[],
                filter_columns=[],
                filter_drop_columns_idx=filter_drop_columns_idx,
                existing_resolved_version_key=existing_resolved_version_key,
            )

            assert isinstance(lf, pl.LazyFrame)

            return lf, ResolvedLazyFrameProps(applied_filters=self.applied_filters)

    q = (
        FilterOverrideResolver(pl.LazyFrame({"a": 1}), applied_filters=set())
        .lazy()
        .filter(pl.col("a") != 1)
        .lazy()
    )
    assert_frame_equal(q.collect(), pl.DataFrame(schema={"a": pl.Int64}))

    q = (
        FilterOverrideResolver(pl.LazyFrame({"a": 1}), applied_filters={0})
        .lazy()
        .filter(pl.col("a") != 1)
    )

    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1}))

    with pytest.raises(
        ShapeError,
        match=r"index \(i = 1\) contained in `applied_filters` out of bounds for n_filters = 1",
    ):
        (
            FilterOverrideResolver(pl.LazyFrame({"a": 1}), applied_filters={1})
            .lazy()
            .filter(pl.col("a") != 1)
            .collect()
        )


class ContextResolver(InMemoryLazyFrameResolver):  # noqa: D101
    seen: list[str]

    def resolve_lazyframe(self, **kwargs: Any) -> Any:
        self.seen.append(_CALLER.get())
        return super().resolve_lazyframe(**kwargs)


_CALLER: ContextVar[str] = ContextVar("caller", default="none")


@pytest.fixture
def no_unclosed_event_loops() -> Iterator[None]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        yield
        gc.collect()
    assert [str(w.message) for w in caught if "event loop" in str(w.message)] == []


def _run(coro: Coroutine[Any, Any, None]) -> None:
    # Not `asyncio.run`: `nest_asyncio.apply()` (called by the database readers in
    # the same test process) replaces it by a version that takes the thread's
    # implicit event loop and never closes it, leaking one per Polars worker thread.
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.mark.usefixtures("no_unclosed_event_loops")
def test_lazyframe_resolver_runs_in_the_callers_context() -> None:
    r = ContextResolver(pl.LazyFrame({"a": [1]}))
    r.seen = []
    token = _CALLER.set("main")
    try:
        r.lazy().collect()
        pl.collect_all([r.lazy()])
        _run(_collect_async_as("async", r))
    finally:
        _CALLER.reset(token)
    assert r.seen == ["main", "main", "async"]


async def _collect_async_as(name: str, r: ContextResolver) -> None:
    _CALLER.set(name)
    await r.lazy().collect_async()


class ContextEqResolver(LazyFrameResolver):  # noqa: D101
    def __init__(self, n: int) -> None:
        self.n = n

    def schema(self) -> Any:
        return {"x": pl.Int64}

    def resolve_lazyframe(self, **kwargs: Any) -> Any:
        return pl.LazyFrame({"x": [self.n]})

    def cse_eq(self, other: object) -> bool:
        # Equal only in the caller's context that asks for it.
        return _CALLER.get() == "merge" and isinstance(other, ContextEqResolver)


def _context_eq_query() -> pl.LazyFrame:
    return pl.concat([ContextEqResolver(1).lazy(), ContextEqResolver(2).lazy()])


@pytest.mark.usefixtures("no_unclosed_event_loops")
def test_lazyframe_resolver_cse_eq_runs_in_the_callers_context() -> None:
    results: dict[str, list[int]] = {}

    async def fetch(name: str, merge: bool) -> None:
        _CALLER.set("merge" if merge else "distinct")
        results[f"async-{name}"] = (await _context_eq_query().collect_async())[
            "x"
        ].to_list()
        results[f"all-{name}"] = (await pl.collect_all_async([_context_eq_query()]))[0][
            "x"
        ].to_list()

    for merge in (False, True):
        name = "merge" if merge else "distinct"
        token = _CALLER.set(name)
        try:
            results[f"sync-{name}"] = _context_eq_query().collect()["x"].to_list()
        finally:
            _CALLER.reset(token)
        _run(fetch(name, merge))
    for name in ("sync", "async", "all"):
        assert results[f"{name}-distinct"] == [1, 2]
    for name in ("sync", "async", "all"):
        assert len(results[f"{name}-merge"]) == 2
    assert results["async-merge"] == results["sync-merge"]
    assert results["all-merge"] == results["sync-merge"]


def test_lazyframe_resolver_cse_eq_runs_in_the_callers_context_for_batches() -> None:
    for name in ("distinct", "merge"):
        token = _CALLER.set(name)
        try:
            expected = _context_eq_query().collect()["x"].to_list()
            for lazy in (False, True):
                batches = _context_eq_query().collect_batches(lazy=lazy)
                assert [x for df in batches for x in df["x"].to_list()] == expected
        finally:
            _CALLER.reset(token)
        assert expected == ([1, 1] if name == "merge" else [1, 2])


def test_collect_batches_polled_while_holding_the_gil() -> None:
    # The workers must not need the GIL to start: a consumer of the Arrow C stream
    # may call `get_next` with the GIL held.
    code = """
import ctypes, polars as pl

class Stream(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in
                ("get_schema", "get_next", "get_last_error", "release", "private_data")]

it = pl.LazyFrame({"a": [1, 2]}).collect_batches(lazy=True)
cap = it.__arrow_c_stream__()
get = ctypes.pythonapi.PyCapsule_GetPointer
get.restype = ctypes.c_void_p
get.argtypes = [ctypes.py_object, ctypes.c_char_p]
p = ctypes.cast(get(cap, b"arrow_array_stream"), ctypes.POINTER(Stream))
get_next = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.POINTER(Stream), ctypes.c_void_p)
buf = ctypes.create_string_buffer(256)
print("rc", get_next(p.contents.get_next)(p, ctypes.cast(buf, ctypes.c_void_p)))
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert out.stdout.strip() == "rc 0", out.stderr


def test_collect_batches_polled_while_holding_the_gil_does_not_hang() -> None:
    # A consumer that holds the GIL between polls (as `PyArrowCStreamReader` does) takes
    # a batch and polls for the next one: the worker that produced it must not wait for
    # the GIL meanwhile, or the two wait for each other.
    code = """
import polars as pl
import polars._plr as plr

lf = pl.LazyFrame({"a": range(300)})
reader = plr.PyArrowCStreamReader(lf.collect_batches(chunk_size=1))
n = 0
while reader.next_batch(None) is not None:
    n += 1
print("batches", n)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert out.stdout.strip() == "batches 300", out.stderr


class AfterResolveResolver(InMemoryLazyFrameResolver):  # noqa: D101
    calls: list[int]

    def _after_resolve(self) -> None:
        self.calls.append(threading.get_ident())
        msg = "stop before executing"
        raise ComputeError(msg)


def test_after_resolve_runs_on_the_caller_before_execution(tmp_path: Path) -> None:
    path = tmp_path / "out.parquet"
    r = AfterResolveResolver(pl.LazyFrame({"a": [1]}))
    r.calls = []
    with pytest.raises(ComputeError, match="stop before executing"):
        r.lazy().sink_parquet(path)
    assert not path.exists()
    # A lazy `collect_batches` plans when it starts; the resolvers are told on the
    # thread of the first poll.
    r = AfterResolveResolver(pl.LazyFrame({"a": [1]}))
    r.calls = []
    batches = r.lazy().collect_batches(lazy=True)
    assert r.calls == []
    with pytest.raises(ComputeError, match="stop before executing"):
        next(batches)
    assert r.calls == [threading.get_ident()]
    # No resolver, nothing to call.
    pl.LazyFrame({"a": [1]}).collect()


class PollingResolver(InMemoryLazyFrameResolver):  # noqa: D101
    batches: Iterator[pl.DataFrame]

    def _after_resolve(self) -> None:
        next(self.batches)


def test_collect_batches_hook_polling_its_own_iterator_raises() -> None:
    r = PollingResolver(pl.LazyFrame({"a": [1]}))
    r.batches = batches = r.lazy().collect_batches(lazy=True)
    errors: list[BaseException] = []

    def poll() -> None:
        try:
            next(batches)
        except BaseException as e:
            errors.append(e)

    # A daemon thread: a deadlock must fail the test, not hang the run.
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive(), "polling the iterator from its own hook hung"
    assert len(errors) == 1
    assert re.search("cannot poll a `collect_batches` iterator", str(errors[0]))


_UNPOLLED_BATCHES_SCRIPT = """
import threading
import polars as pl
from polars.lazyframe.resolver import LazyFrameResolver

class One(LazyFrameResolver):
    def __init__(self):
        self.resolved = threading.Event()
    def schema(self):
        return {"v": pl.Int64}
    def resolve_lazyframe(self, **kwargs):
        self.resolved.set()
        return pl.LazyFrame({"v": [1]})
    def _after_resolve(self):
        pass

a, b = One(), One()
first = a.lazy().collect_batches()
assert a.resolved.wait(30), "the first query never planned"
# The first query is planned but not polled: it must not hold a blocking worker, or the
# schema callback of this one has none left.
assert [df.rows() for df in b.lazy().collect_batches()] == [[(1,)]]
assert [df.rows() for df in first] == [[(1,)]]
"""


def test_unpolled_collect_batches_does_not_hold_a_blocking_worker() -> None:
    env = {**os.environ, "POLARS_MAX_BLOCKING_THREAD_COUNT": "2"}
    # A subprocess: the size of the blocking pool is read once, at startup.
    try:
        subprocess.run(
            [sys.executable, "-c", _UNPOLLED_BATCHES_SCRIPT],
            env=env,
            check=True,
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("a second query hung behind an unpolled collect_batches")


class WarningResolver(InMemoryLazyFrameResolver):  # noqa: D101
    events: list[str]
    tag = ""

    def _after_resolve(self) -> None:
        on_main = threading.get_ident() == threading.main_thread().ident
        self.events.append(f"{self.tag}warn:{on_main}")
        warnings.warn("planning warning", UserWarning, stacklevel=2)


def _warning_query(r: WarningResolver) -> pl.LazyFrame:
    def execute(s: pl.Series) -> pl.Series:
        r.events.append(f"{r.tag}execute")
        return s

    return r.lazy().select(pl.col("a").map_batches(execute, return_dtype=pl.Int64))


def test_collect_batches_warns_on_the_first_poll_before_executing() -> None:
    r = WarningResolver(pl.LazyFrame({"a": [1]}))
    r.events = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batches = _warning_query(r).collect_batches()
        assert r.events == []
        assert next(batches)["a"].to_list() == [1]
        assert [str(w.message) for w in caught] == ["planning warning"]
    assert r.events == ["warn:True", "execute"]


def test_collect_batches_warning_as_error_stops_before_executing() -> None:
    r = WarningResolver(pl.LazyFrame({"a": [1]}))
    r.events = []
    batches = _warning_query(r).collect_batches()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="planning warning"):
            next(batches)
    # Exhausted once the worker has exited: it did not execute.
    assert list(batches) == []
    assert r.events == ["warn:True"]


def test_collect_batches_arrow_c_stream_warns_before_executing() -> None:
    pa = pytest.importorskip("pyarrow")
    r = WarningResolver(pl.LazyFrame({"a": [1]}))
    r.events = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reader = pa.RecordBatchReader.from_stream(_warning_query(r).collect_batches())
        assert reader.read_all().column("a").to_pylist() == [1]
    # Layers above also notify when `__arrow_c_stream__` fetches the schema.
    assert {str(w.message) for w in caught} == {"planning warning"}
    assert set(r.events[:-1]) == {"warn:True"}
    assert r.events[-1] == "execute"


def test_collect_in_a_plan_time_callback_notifies_before_it_executes() -> None:
    events: list[str] = []
    inner = WarningResolver(pl.LazyFrame({"a": [1]}))
    inner.events, inner.tag = events, "inner:"
    outer = WarningResolver(pl.LazyFrame({"a": [1]}))
    outer.events = events

    def collect_inner(lf: pl.LazyFrame, schema: pl.Schema) -> pl.LazyFrame:
        _warning_query(inner).collect()
        return lf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batches = _warning_query(outer).pipe_with_schema(collect_inner)
        list(batches.collect_batches())
    # The inner query is an entry of its own, on the planning worker: it does not
    # leave its warning to the outer one's first poll.
    # (Layers above also notify after the schema pass: collapse the repeats.)
    seen = [e for i, e in enumerate(events) if i == 0 or e != events[i - 1]]
    assert seen == ["inner:warn:False", "inner:execute", "warn:True", "execute"]


@pytest.mark.usefixtures("no_unclosed_event_loops")
def test_collect_batches_does_not_plan_on_the_calling_thread() -> None:
    class LoopSchemaResolver(LazyFrameResolver):
        def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
            self.loop = loop

        def schema(self) -> SchemaDict:
            # Served by the loop of the caller of `collect_batches`.
            future = asyncio.run_coroutine_threadsafe(self._fetch(), self.loop)
            return future.result(timeout=2)

        async def _fetch(self) -> SchemaDict:
            return {"a": pl.Int64}

        def resolve_lazyframe(self, **kwargs: Any) -> pl.LazyFrame:
            return pl.LazyFrame({"a": [1]})

    async def run() -> None:
        lf = LoopSchemaResolver(asyncio.get_running_loop()).lazy()
        batches = lf.collect_batches()
        out = await asyncio.to_thread(list, batches)
        assert [b["a"].to_list() for b in out] == [[1]]

    _run(run())


@pytest.mark.usefixtures("no_unclosed_event_loops")
def test_lazyframe_resolver_query_in_a_udf_keeps_its_own_context() -> None:
    inner = ContextResolver(pl.LazyFrame({"a": [1]}))
    inner.seen = []

    def udf(s: pl.Series) -> pl.Series:
        _CALLER.set("inner")
        inner.lazy().collect()
        return s

    async def run() -> None:
        _CALLER.set("outer")
        await (
            pl.LazyFrame({"a": [1]})
            .select(pl.col("a").map_batches(udf))
            .collect_async()
        )

    _run(run())
    assert set(inner.seen) == {"inner"}


@pytest.mark.usefixtures("no_unclosed_event_loops")
def test_lazyframe_resolver_async_query_in_a_udf_keeps_its_own_context() -> None:
    inner = ContextResolver(pl.LazyFrame({"a": [1]}))
    inner.seen = []

    def udf(s: pl.Series) -> pl.Series:
        _run(_collect_async_as("inner", inner))
        return s

    async def run() -> None:
        _CALLER.set("outer")
        await (
            pl.LazyFrame({"a": [1]})
            .select(pl.col("a").map_batches(udf))
            .collect_async()
        )

    _run(run())
    assert set(inner.seen) == {"inner"}


class ColorReader(LazyFrameResolver):  # noqa: D101
    def schema(self) -> SchemaDict:
        return {"x": pl.String}

    def resolve_lazyframe(self, **kwargs: Any) -> Any:
        return pl.LazyFrame({"x": [_COLOR.get()]})


_COLOR: ContextVar[str] = ContextVar("color", default="gray")


def _query_collecting_in_an_empty_context() -> pl.LazyFrame:
    def callback(lf: pl.LazyFrame, schema: SchemaDict) -> pl.LazyFrame:
        return Context().run(ColorReader().lazy().collect).lazy()

    return pl.LazyFrame({"x": ["unused"]}).pipe_with_schema(callback)


@pytest.mark.usefixtures("no_unclosed_event_loops")
def test_lazyframe_resolver_nested_query_keeps_an_explicitly_empty_context() -> None:
    seen = []

    async def run() -> None:
        _COLOR.set("blue")
        seen.append(_query_collecting_in_an_empty_context().collect().item())
        seen.append(
            (await _query_collecting_in_an_empty_context().collect_async()).item()
        )
        batches = _query_collecting_in_an_empty_context().collect_batches()
        seen.append(pl.concat(list(batches)).item())

    _run(run())
    assert seen == ["gray", "gray", "gray"]


@pytest.mark.parametrize("fails", [False, True])
def test_collect_batches_stopped_early_releases_a_request_held_by_a_context(
    fails: bool,
) -> None:
    request_var: ContextVar[object] = ContextVar("request")

    def source(*_: Any, **__: Any) -> Iterator[pl.DataFrame]:
        yield pl.DataFrame({"a": [0]})
        yield pl.DataFrame({"a": [1]})
        if fails:
            # The worker then waits to hand the error over: the iterator is stopped.
            msg = "source failed"
            raise ValueError(msg)
        yield pl.DataFrame({"a": [2]})

    class Request:
        def __init__(self, poll: bool) -> None:
            request_var.set(self)  # The copy of the context Polars keeps holds it.
            lf = register_io_source(source, schema={"a": pl.Int64})
            self.batches = lf.collect_batches(chunk_size=1, lazy=True)
            if poll:
                try:
                    next(self.batches)  # Then the worker waits for the next poll.
                except ValueError:
                    # The in-memory engine runs the whole source before any batch.
                    assert fails

    def make(poll: bool) -> weakref.ref[Request]:
        return weakref.ref(Request(poll))

    refs = [Context().run(make, poll) for poll in (False, True)]
    for _ in range(500):
        gc.collect()
        if all(ref() is None for ref in refs):
            break
        time.sleep(0.01)
    assert [ref() for ref in refs] == [None, None]


def test_lazyframe_resolver_nesting() -> None:

    class NestedResolver(LazyFrameResolver):
        def __init__(self, depth: int, level_width: int) -> None:
            self.depth = depth
            self.level_width = level_width

        def schema(self) -> SchemaDict:
            return {"x": pl.Int64}

        def resolve_lazyframe(
            self,
            *,
            projection: list[str] | None,
            limit: int | None,
            filters: list[FilterExpr],
            filter_columns: list[str],
            filter_drop_columns_idx: int | None,
            existing_resolved_version_key: str | None,
        ) -> pl.LazyFrame | tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
            if self.depth <= 0:
                return pl.LazyFrame({"x": 0})

            return pl.concat(
                [
                    NestedResolver(self.depth - 1, self.level_width).lazy()
                    for _ in range(self.level_width)
                ]
            )

    q = NestedResolver(200, 1).lazy()
    assert q.collect().item() == 0

    q = NestedResolver(1, 200).lazy()
    assert_frame_equal(
        q.collect().group_by("x").agg(pl.len()),
        pl.DataFrame(
            {"x": 0, "len": 200},
            schema_overrides={"len": pl.get_index_type()},
        ),
    )


def test_lazyframe_versioned_resolver_incorrect_returns() -> None:
    class Resolver(LazyFrameResolver):
        def schema(self) -> SchemaDict:
            return {}

        def resolve_lazyframe(
            self, **kwargs: Any
        ) -> pl.LazyFrame | tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
            raise NotImplementedError

    resolver = Resolver()
    q = resolver.lazy()

    resolver.resolve_lazyframe = lambda **kw: (  # type: ignore[method-assign]
        pl.LazyFrame(height=3),
        ResolvedLazyFrameProps(version_key="1"),
    )

    assert q.collect().shape == (3, 0)

    resolver.resolve_lazyframe = lambda **kw: (  # type: ignore[method-assign]
        None,
        ResolvedLazyFrameProps(version_key="2"),
    )

    with pytest.raises(
        ComputeError,
        match=r"returned None.*version key does not match or was not found",
    ):
        q.collect()

    resolver = Resolver()
    q = resolver.lazy()

    resolver.resolve_lazyframe = lambda **kw: (  # type: ignore[method-assign]
        None,
        ResolvedLazyFrameProps(version_key="1"),
    )

    with pytest.raises(
        ComputeError,
        match=r"returned None.*version key does not match or was not found",
    ):
        q.collect()

    resolver.resolve_lazyframe = lambda **kw: (  # type: ignore[method-assign]
        pl.LazyFrame(height=3),
        ResolvedLazyFrameProps(version_key="1"),
    )

    assert q.collect().shape == (3, 0)

    resolver.resolve_lazyframe = lambda **kw: (  # type: ignore[method-assign]
        pl.LazyFrame(height=1),
        ResolvedLazyFrameProps(version_key="1"),
    )

    assert q.collect().shape == (1, 0)

    resolver.resolve_lazyframe = lambda **kw: (  # type: ignore[method-assign]
        None,
        ResolvedLazyFrameProps(version_key="1"),
    )

    assert q.collect().shape == (1, 0)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_returns_sink_29910(engine: Any) -> None:
    sink = pl.LazyFrame({"a": [1]}).sink_parquet("a.parquet", lazy=True)

    class SinkResolver(LazyFrameResolver):
        def schema(self) -> SchemaDict:
            return {}

        def resolve_lazyframe(self, **kwargs: Any) -> pl.LazyFrame:
            return sink

    for q in [SinkResolver().lazy(), SinkResolver().lazy().select(pl.len())]:
        with pytest.raises(
            pl.exceptions.InvalidOperationError,
            match="resolver cannot return a sink",
        ):
            q.collect(engine=engine)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_row_index_then_projection(engine: Any) -> None:
    # a node above the unresolved resolver (a row index) cached its full schema, while
    # the resolved plan outputs only the projected columns, in projection order: the
    # streaming projection picked columns by stale indices
    df = pl.DataFrame({"id": [1, 2, 3], "g": [10, 20, 30], "d": ["x", "y", "z"]})
    lf = InMemoryLazyFrameResolver(df.lazy()).lazy()
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda lf: lf.with_row_index("ri").select("ri", "d"),
        lambda lf: lf.with_row_index("ri").select("g", "id", "ri"),
        lambda lf: lf.with_row_index("ri").filter(pl.col("g") > 10).select("g", "ri"),
        lambda lf: lf.with_row_index("ri").sort("g", descending=True).select("d", "ri"),
    ]
    for q in queries:
        assert_frame_equal(q(lf).collect(engine=engine), q(df.lazy()).collect())


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_cse_temporary_not_frame_height(engine: Any) -> None:
    # CSE ran inside the nested optimize of the resolved plan, so the late projection
    # pushdown took its temporary for a frame-height column and pushed `len()` to the
    # scan
    base = pl.LazyFrame({"x": [1, 2, 3, 4, 5]})
    inner = base.select(pl.col("x").sum() * pl.col("x").sum())
    nested = InMemoryLazyFrameResolver(inner).lazy()

    for lf in [
        InMemoryLazyFrameResolver(inner).lazy(),
        InMemoryLazyFrameResolver(nested).lazy(),  # nested resolver
    ]:
        q = lf.select(pl.len())
        assert q.collect(engine=engine).item() == 1
        assert lf.collect(engine=engine).item() == 225


def test_lazyframe_resolver_cse_applies_once_to_resolved_plan() -> None:
    base = pl.LazyFrame({"x": [1, 2, 3, 4, 5]})
    inner = base.select(pl.col("x").sum() * pl.col("x").sum())
    lf = InMemoryLazyFrameResolver(InMemoryLazyFrameResolver(inner).lazy()).lazy()

    # CSE still applies to the resolved plan, once: one temporary
    plan = lf.explain(engine="in-memory")
    assert len(set(re.findall(r"__POLARS_CSER_\w+", plan))) == 1
    assert lf.collect().item() == 225


class RecursiveQueryResolver(LazyFrameResolver):  # noqa: D101
    def __init__(self, query: str, **tables: pl.LazyFrame) -> None:
        self.query = query
        self.tables = tables

    def schema(self) -> SchemaDict:
        return pl.SQLContext(self.tables).execute(self.query).collect_schema()

    def resolve_lazyframe(self, **kwargs: Any) -> pl.LazyFrame:
        return pl.SQLContext(self.tables).execute(self.query)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_recursive_query_cse(engine: Any) -> None:
    # The recursive query runs on streaming, so the late CSE must use its mode, where a
    # temporary is broadcast to every row
    resolver = RecursiveQueryResolver(
        """
        WITH RECURSIVE t AS (
          SELECT SUM(x) AS a, SUM(x) + 1 AS b FROM src
          UNION ALL
          SELECT a + 1, b + 1 FROM t WHERE a < 7
        )
        SELECT * FROM t ORDER BY a
        """,
        src=pl.LazyFrame({"x": [1, 2, 3]}),
    )
    assert resolver.lazy().collect(engine=engine).rows() == [(6, 7), (7, 8)]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_recursive_query_keeps_step_cache(engine: Any) -> None:
    # The step reads a single-reader cache every round: the late projection pushdown
    # must not unlink it
    calls: list[None] = []

    def stamp(_: pl.DataFrame) -> pl.DataFrame:
        calls.append(None)
        return pl.DataFrame({"x": [len(calls)]})

    src = pl.LazyFrame({"x": [0]}).map_batches(stamp, schema={"x": pl.Int64}).cache()
    resolver = RecursiveQueryResolver(
        """
        WITH RECURSIVE t AS (
          SELECT 0 AS n, CAST(0 AS BIGINT) AS x
          UNION ALL
          SELECT n + 1, src.x FROM t CROSS JOIN src WHERE n < 2
        )
        SELECT * FROM t ORDER BY n
        """,
        src=src,
    )
    assert resolver.lazy().collect(engine=engine).rows() == [(0, 0), (1, 1), (2, 1)]
    assert len(calls) == 1


class JoinOrderResolver(InMemoryLazyFrameResolver, _ResolveBeforeJoinOrder):  # noqa: D101
    pass


def test_lazyframe_resolver_resolved_before_join_order() -> None:
    n = 1000
    frames = {
        "a": pl.DataFrame(
            {"k": [i % 5 for i in range(n)], "x": range(n), "unused": range(n)}
        ),
        "b": pl.DataFrame({"k": [i % 5 for i in range(n)], "y": range(n)}),
        "d": pl.DataFrame({"k": range(5), "flag": [True] + 4 * [False]}),
    }

    def query(scan: Callable[[str], pl.LazyFrame]) -> pl.LazyFrame:
        return (
            scan("a")
            .join(scan("b"), on="k")
            .join(scan("d").filter(pl.col("flag")), on="k")
            .select("x", "y", "flag")
        )

    def join_columns(lf: pl.LazyFrame) -> list[str]:
        # The columns scanned, in plan order.
        return [
            line.strip().split("[")[-1]
            for line in lf.explain().splitlines()
            if "DF " in line
        ]

    in_memory = query(lambda name: frames[name].lazy())
    # Join ordering joins the filtered small table first.
    expected = join_columns(in_memory)
    assert expected != join_columns(
        frames["a"]
        .lazy()
        .join(frames["b"].lazy(), on="k")
        .join(frames["d"].lazy().filter(pl.col("flag")), on="k", maintain_order="left")
    )

    early: dict[str, JoinOrderResolver] = {
        name: JoinOrderResolver(df.lazy()) for name, df in frames.items()
    }
    early_calls: dict[str, Mock] = {}
    for name, r in early.items():
        early_calls[name] = Mock(wraps=r.resolve_lazyframe)
        r.resolve_lazyframe = early_calls[name]  # type: ignore[method-assign]
    lf = query(lambda name: early[name].lazy())

    # The resolved statistics reach join ordering.
    assert join_columns(lf) == expected
    assert_frame_equal(lf.collect(), in_memory.collect(), check_row_order=False)
    # Called once per collect: early, and not again late.
    fresh = JoinOrderResolver(frames["a"].lazy())
    fresh.resolve_lazyframe = Mock(wraps=fresh.resolve_lazyframe)  # type: ignore[method-assign]
    fresh.lazy().join(early["b"].lazy(), on="k").collect()
    assert fresh.resolve_lazyframe.call_count == 1

    # Resolved before projection pushdown: the projection is not passed.
    assert early_calls["a"].call_args.kwargs["projection"] is None
    # Pushdown still prunes the resolved plan.
    assert 'PROJECT["k", "x"] 2/3 COLUMNS' in lf.explain()

    # A resolver that does not opt in is resolved late, with the projection pushed.
    late = {name: InMemoryLazyFrameResolver(df.lazy()) for name, df in frames.items()}
    late_calls: dict[str, Mock] = {}
    for name, lr in late.items():
        late_calls[name] = Mock(wraps=lr.resolve_lazyframe)
        lr.resolve_lazyframe = late_calls[name]  # type: ignore[method-assign]
    lf = query(lambda name: late[name].lazy())
    assert join_columns(lf) != expected
    assert sorted(late_calls["a"].call_args.kwargs["projection"]) == [
        "k",
        "x",
    ]


class CappedSourceResolver(LazyFrameResolver, _ResolveBeforeJoinOrder):  # noqa: D101
    def schema(self) -> SchemaDict:
        return {"k": pl.Int64}

    def resolve_lazyframe(  # type: ignore[override]
        self,
        *,
        filters: list[FilterExpr],
        **_: Any,
    ) -> tuple[pl.LazyFrame, ResolvedLazyFrameProps]:
        def source(
            with_columns: list[str] | None,
            predicate: pl.Expr | None,
            n_rows: int | None,
            batch_size: int | None,
        ) -> Iterator[pl.DataFrame]:
            df = pl.DataFrame({"k": range(10)})
            yield df if n_rows is None else df.head(n_rows)

        lf = pl.io.plugins.register_io_source(source, schema={"k": pl.Int64}).head(2)
        return lf, ResolvedLazyFrameProps(applied_filters=set(range(len(filters))))


@pytest.mark.parametrize("join_order", [True, False])
def test_lazyframe_resolver_slice_retry_keeps_smaller_limit(join_order: bool) -> None:
    lf = (
        CappedSourceResolver()
        .lazy()
        .filter(pl.col("k") >= 0)
        .head(10)
        .join(pl.LazyFrame({"k": range(10)}), on="k")
    )
    out = lf.collect(optimizations=pl.QueryOptFlags(join_order=join_order))
    assert out.height == 2


class RecursiveJoinResolver(RecursiveQueryResolver, _ResolveBeforeJoinOrder):  # noqa: D101
    pass


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_recursive_query_resolved_before_join_order(
    engine: Any,
) -> None:
    # The step reads a single-reader cache every round: the projection pushdown that
    # follows the early resolution must not unlink it
    calls: list[None] = []

    def stamp(_: pl.DataFrame) -> pl.DataFrame:
        calls.append(None)
        return pl.DataFrame({"x": [len(calls)]})

    src = pl.LazyFrame({"x": [0]}).map_batches(stamp, schema={"x": pl.Int64}).cache()
    resolver = RecursiveJoinResolver(
        """
        WITH RECURSIVE t AS (
          SELECT 0 AS n, CAST(0 AS BIGINT) AS x
          UNION ALL
          SELECT n + 1, src.x FROM t CROSS JOIN src WHERE n < 2
        )
        SELECT * FROM t ORDER BY n
        """,
        src=src,
    )
    lf = resolver.lazy().join(pl.LazyFrame({"n": [0, 1, 2]}), on="n")
    assert lf.collect(engine=engine).sort("n").rows() == [(0, 0), (1, 1), (2, 1)]
    assert len(calls) == 1


class ReorderingResolver(InMemoryLazyFrameResolver):  # noqa: D101
    def resolve_lazyframe(self, **kwargs: Any) -> pl.LazyFrame:  # type: ignore[override]
        lf = super().resolve_lazyframe(**kwargs)
        assert isinstance(lf, pl.LazyFrame)
        if kwargs["projection"] is None:
            lf = lf.select(reversed(lf.collect_schema().names()))
        return lf


class ReorderingJoinOrderResolver(ReorderingResolver, _ResolveBeforeJoinOrder):  # noqa: D101
    pass


@pytest.mark.parametrize("cls", [ReorderingResolver, ReorderingJoinOrderResolver])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazyframe_resolver_resolved_column_order_differs(
    cls: type[ReorderingResolver], engine: Any
) -> None:
    # The resolved plan orders the columns differently from the declared schema: the
    # parents (cached the declared order) must keep seeing the declared order.
    df = pl.DataFrame({"a": [1, 2], "k": [1, 2], "b": ["x", "y"]})
    small = pl.LazyFrame({"k": [1, 2], "c": [10, 20]})
    lf = cls(df.lazy()).lazy().join(small, on="k")
    expected = df.join(small.collect(), on="k")
    assert lf.collect_schema().names() == expected.columns
    out = lf.collect(engine=engine)
    assert out.columns == expected.columns
    assert_frame_equal(out, expected, check_row_order=False)


def test_lazyframe_resolver_shared_node_under_and_outside_join() -> None:
    # A resolver (not CSE-equal to itself) reached both under a join and outside
    # one must be resolved once per parent, not once for both.
    calls = 0

    class CountingResolver(JoinOrderResolver):
        def resolve_lazyframe(self, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return pl.LazyFrame({"k": [1], "v": [calls]})

    lf = CountingResolver(pl.LazyFrame({"k": [1], "v": [0]})).lazy()
    keys = pl.LazyFrame({"k": [1]})
    out = pl.concat([lf.join(keys, on="k"), lf]).collect()
    assert out["v"].to_list() == [1, 2]
    assert calls == 2


@pytest.mark.parametrize(
    "predicate",
    [pl.col("s").struct.field("a") == 1, pl.col("c") == 1],
    ids=["struct", "plain"],
)
def test_lazyframe_resolver_applied_filter_not_in_projection(
    predicate: pl.Expr,
) -> None:
    df = pl.DataFrame({"k": [7], "c": [1], "s": [{"a": 1}]})
    r = InMemoryLazyFrameResolver(df.lazy(), use_filter_drop_columns_idx=True)
    out = r.lazy().filter(predicate).select("k").collect()
    assert out.to_dict(as_series=False) == {"k": [7]}


def test_lazyframe_resolver_shared_cse_equal_node_still_resolved_early() -> None:
    # A resolver that is CSE-equal to itself may share one result across parents,
    # so a use outside a join does not take away its early resolution.
    resolver = JoinOrderResolver(
        pl.LazyFrame({"k": [1, 2], "v": [3, 4]}),
        cse_eq=lambda a, b: a is b,
    )
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]
    lf = resolver.lazy()
    keys = pl.LazyFrame({"k": [1]})
    q = pl.concat([lf.join(keys, on="k").select("v"), lf.select("v")])
    # Without CSE the uses are separate nodes sharing one cache.
    out = q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False))
    assert out["v"].to_list() == [3, 3, 4]
    calls = resolver.resolve_lazyframe.call_args_list
    assert None in [c.kwargs["projection"] for c in calls]


def test_lazyframe_resolver_cached_versioned_resolves_are_bounded() -> None:
    class Versioned(InMemoryLazyFrameResolver):
        def resolve_lazyframe(self, **kwargs: Any) -> Any:
            lf = super().resolve_lazyframe(**kwargs)
            return lf, ResolvedLazyFrameProps(version_key="1")

    lf = Versioned(pl.LazyFrame({"k": range(200)})).lazy()
    for i in range(100):
        assert lf.filter(pl.col("k") == i).collect().item() == i
    match = re.search(r"cached_resolves: (\d+)", lf.explain())
    assert match is not None
    assert int(match.group(1)) == 64


def test_lazyframe_resolver_unversioned_resolves_are_kept() -> None:
    # An unversioned resolver is not called again for arguments it has answered, however
    # many other filters shared it: it may return another result for a changed source.
    resolver = InMemoryLazyFrameResolver(pl.LazyFrame({"k": range(200)}))
    resolver.resolve_lazyframe = Mock(wraps=resolver.resolve_lazyframe)  # type: ignore[method-assign]
    lf = resolver.lazy()
    held = lf.filter(pl.col("k") == 0)
    assert held.collect().item() == 0
    for i in range(1, 100):
        assert lf.filter(pl.col("k") == i).collect().item() == i
    calls = resolver.resolve_lazyframe.call_count
    assert held.collect().item() == 0
    assert resolver.resolve_lazyframe.call_count == calls


def test_lazyframe_resolver_unchanged_version_survives_concurrent_newer_insert() -> (
    None
):
    class VersionedResolver(LazyFrameResolver):
        def __init__(self) -> None:
            self.version = 1
            self.nested = False
            self.lf: pl.LazyFrame | None = None

        def schema(self) -> SchemaDict:
            return {"a": pl.Int64}

        def resolve_lazyframe(
            self, *, existing_resolved_version_key: str | None, **kwargs: Any
        ) -> tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
            key = str(self.version)
            if existing_resolved_version_key == key:
                if not self.nested:
                    # Another collection finds a newer version meanwhile.
                    self.nested = True
                    self.version = 2
                    assert self.lf is not None
                    self.lf.collect()
                return None, ResolvedLazyFrameProps(version_key=key)
            return pl.LazyFrame({"a": [self.version]}), ResolvedLazyFrameProps(
                version_key=key
            )

    resolver = VersionedResolver()
    resolver.lf = lf = resolver.lazy()
    assert lf.collect().item() == 1
    # Unchanged version: this collection keeps the plan it was told to reuse.
    assert lf.collect().item() == 1
    assert lf.collect().item() == 2

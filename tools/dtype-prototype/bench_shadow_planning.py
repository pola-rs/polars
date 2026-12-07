"""Time the monitored planning interval, not LazyFrame.collect wall time."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import polars as pl
import polars._plr as plr
from polars._dependencies import polars_cloud


class PlanningClock:
    def __init__(self):
        self.started = []
        self.planned = []
        self.control_ir = None

    def on_query_started(self, query_id):
        self.started.append((query_id, perf_counter_ns()))

    def on_query_planned(self, query_id, metrics, ir, physical):
        self.planned.append((query_id, perf_counter_ns(), ir))


def release_digest():
    if plr._debug:
        raise RuntimeError("debug runtime: use make build-release with dtype-shadow")
    root = Path(__file__).resolve().parents[2]
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib = root / "target" / "release" / f"lib_polars_runtime.{ext}"
    with lib.open("rb") as f, Path(plr.__file__).open("rb") as loaded:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if hashlib.file_digest(loaded, "sha256").hexdigest() != digest:
            raise RuntimeError(f"loaded runtime differs from {lib}")
    return digest


def measure(query, engine, clock, iterations, enabled):
    clock.started.clear()
    clock.planned.clear()
    comparisons = 0
    if enabled:
        plr._dtype_shadow_start()
    try:
        for _ in range(iterations):
            result = query.collect(engine=engine)
            if result.schema["cov_ab"] != pl.Float64 or result.item() != 1.0:
                raise RuntimeError(f"unexpected covariance result: {result}")
    finally:
        if enabled:
            report = json.loads(plr._dtype_shadow_finish())
    if enabled:
        matches = [
            r["query"]
            for r in report["records"]
            if r["output"] == "cov_ab"
            and r["engine"] == engine.name
            and r["phase"] == "returned"
            and r["oracle"] == r["planned"] == r["actual"] == "Float64"
        ]
        if report["collects"] != iterations or sorted(matches) != list(
            range(1, iterations + 1)
        ):
            raise RuntimeError("expected one complete mixed covariance per query")
        comparisons = len(matches)

    if len(clock.started) != iterations or len(clock.planned) != iterations:
        raise RuntimeError("expected one start and one planned callback per query")
    elapsed = 0
    for (q1, start), (q2, end, ir) in zip(clock.started, clock.planned, strict=True):
        if q1 != q2 or end <= start:
            raise RuntimeError("mismatched planning callbacks")
        if clock.control_ir is None and not enabled:
            clock.control_ir = ir
        if not ir or ir != clock.control_ir:
            raise RuntimeError(
                "optimized logical plan differs from the disabled control"
            )
        elapsed += end - start
    return {"planning_ns_per_query": elapsed / iterations, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", choices=["in-memory", "streaming"], default="in-memory"
    )
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--pairs", type=int, default=10)
    args = parser.parse_args()
    if args.iterations < 1 or args.pairs < 2:
        parser.error("need at least one query per batch and two paired batches")
    digest = release_digest()
    query = pl.LazyFrame(
        {"a": [1.0, 2.0], "b": [1.0, 3.0]}, schema_overrides={"a": pl.Float32}
    ).select(cov_ab=pl.cov("a", "b"))
    clock = PlanningClock()
    # Keep both the clock and its cost identical; never register a remote receiver.
    receiver = SimpleNamespace(
        authenticate=lambda: None, QueryCloudObserver=lambda **kwargs: clock
    )
    engine_cls = pl.StreamingEngine if args.engine == "streaming" else pl.InMemoryEngine
    pairs = []
    with patch.dict(sys.modules, {polars_cloud.__name__: receiver}):
        engine = engine_cls(monitoring=True)
        for index in range(args.pairs + 1):
            pair = {}
            for enabled in (False, True) if index % 2 == 0 else (True, False):
                pair["on" if enabled else "off"] = measure(
                    query, engine, clock, args.iterations, enabled
                )
            if index:  # discard the warm-up pair
                pairs.append(pair)
    print(
        json.dumps(
            {
                "release_sha256": digest,
                "platform": platform.platform(),
                "threads": pl.thread_pool_size(),
                **vars(args),
                "samples": pairs,
                "median_paired_delta_ns": median(
                    p["on"]["planning_ns_per_query"] - p["off"]["planning_ns_per_query"]
                    for p in pairs
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

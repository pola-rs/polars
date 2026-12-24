"""Interleave legacy and opt-in planning in the same release runtime."""

import json
from functools import partial
from statistics import median
from timeit import Timer

import polars as pl


def queries():
    schema = {f"i{n}": pl.Int16 for n in range(64)}
    schema.update(j=pl.Int32, a=pl.Decimal(10, 2), b=pl.Decimal(20, 6))
    frame = pl.LazyFrame(schema=schema)
    products = [pl.col(f"i{n}") * pl.col("j") for n in range(64)]
    yield "signed", frame.select(products[0])
    yield "native_decimal", frame.select(pl.col("a") * pl.col("b"))
    yield "sql_decimal", frame.select(pl.sql_expr("a * b"))
    yield "wide", frame.select(products)
    yield "deep", frame.select(sum(products[1:], products[0]))
    yield "repeated", frame.select(products[0].alias(f"p{n}") for n in range(64))


def measure(query):
    # explain optimizes a fresh plan without retaining collect_schema's shared arenas.
    plan = query.explain
    _, events = pl._plr._with_arithmetic_consumer(plan, trace=True)
    assert {"native", "sql"}.intersection(events), events
    assert set(events) <= {"native", "sql", "unsupported"}, events
    timer = Timer(plan)
    number = max(1, int(0.05 / (timer.timeit(50) / 50)))
    batch = partial(timer.timeit, number)
    samples = {"legacy": [], "consumer": []}
    for i in range(20):
        for mode in samples if i % 2 else reversed(samples):
            if mode == "consumer":
                elapsed, _ = pl._plr._with_arithmetic_consumer(batch)
            else:
                elapsed = batch()
            samples[mode].append(elapsed * 1e6 / number)
    return {
        "calls_per_batch": number,
        "median_us": {mode: median(times) for mode, times in samples.items()},
        "samples_us": samples,
    }


if __name__ == "__main__":
    print(json.dumps({name: measure(query) for name, query in queries()}))

# T6 validation tools

## What the optional CI run covers

[Test dtype shadow](../../../.github/workflows/test-dtype-shadow.yml) is manual
(`workflow_dispatch`; GitHub requires registration on the default branch before dispatch). It does
not change ordinary tests, runtime features or publication. One Linux CPython 3.14 job builds a
debug rt32 with `dtype-trace` (lowering tests), `dtype-shadow` (observed collects) and `numa`
(Python CI parity), plus the private adapter. It checks the resolver and shadow consumer with
reduced Cargo features. There is no second runtime build between engine lanes.

1. Run all `check_*.py` focused tests on the default affinity and on `in-memory`. Do not activate
   the pytest plugin globally here: focused tests exercise the resolver independently, and observer
   tests manage their own sessions.
2. Run the unmodified mixed-float covariance/correlation test on the same runtime without the
   plugin. With `-p dtype_shadow`, require two complete comparisons in **each** of its four
   covariance cases (both operand orders × both explicit engines). Missing node IDs, losing either
   select or group comparison, and unexpected disagreements are errors. No generic per-test minimum
   applies elsewhere.
3. Run **all eligible existing** `py-polars/tests/unit` tests under xdist with the plugin. Run the
   default affinity (not a forced `streaming` env override), then `in-memory`, including when the
   first unit lane fails. This follows the normal Linux 3.14, 100000-morsel Python CI selection:
   `-m "not release and not benchmark and not docs"`. Slow, write-disk, CI-only and hypothesis cases
   are eligible. This is neither the faster no-arguments developer selection nor the full local
   `-m ""` run, which also selects release, benchmark and docs markers. Platform, build and optional
   dependency skips can still apply. The lane installs the CI requirements and both IO plugins.
4. Each full invocation requires complete comparisons including the demonstrated covariance family.
   The command is blocking: ordinary failures and plugin failures both propagate through `tee`
   (Actions `shell: bash` sets `pipefail`). Download `dtype-shadow-reports` for per-affinity JSON
   reports and pytest output. A failing run is evidence for triage, **not** a new baseline. A
   report-only diagnostic run cannot validate CI.

The workflow's commands are also the reproduction recipe. Run pytest with the checkout's
interpreter; from `py-polars`, make the plugin importable with
`PYTHONPATH="$PWD/../tools/dtype-prototype"`. An unchanged test that never reaches a supported hook
does not attest to agreement. Do not equate the number of tested nodes with resolver coverage.

## Measuring planning rather than collection

In a dedicated Linux or macOS checkout, create its environment if needed. From the root:

```sh
make requirements PYTHON=python3.14  # fresh checkout only; this clears .venv
make build-release ARGS='--features polars-python/dtype-shadow'
POLARS_MAX_THREADS=1 .venv/bin/python tools/dtype-prototype/bench_shadow_planning.py \
  --engine in-memory --iterations 200 --pairs 10 > planning-in-memory.json
POLARS_MAX_THREADS=1 .venv/bin/python tools/dtype-prototype/bench_shadow_planning.py \
  --engine streaming --iterations 200 --pairs 10 > planning-streaming.json
```

Use an idle machine and save the commit, toolchain and machine alongside those JSON files. The
script rejects debug builds and compares the SHA-256 of the loaded library to the one in this
checkout's `target/release`. Both arms use that **one** library, frame, query, engine, thread count
and local query-monitoring receiver. The workload is one root covariance over two nonempty, mixed
Float32/Float64 columns; it does not estimate overhead for arbitrary plans or broad pytest sessions.

The clock runs from `on_query_started` to `on_query_planned` for the **same query ID** during a real
collect. For both engines this includes the optimized IR and the shadow capture/planned hooks. For
streaming it also includes building the streaming graph; for in-memory the callback precedes
executor construction. Both arms include the same monitoring machinery (plan description,
serialization and Python callback crossing); neither includes executing the rows, checking the
returned dtype, finishing the shadow session or parsing JSON. This is a monitored planning span, not
the time for `collect_schema()`, the full `collect()`, or all shadow bookkeeping.

Every batch checks the returned value and dtype, the optimized logical plan against the first
disabled control, one matching pair of timing callbacks per query, and, with shadowing enabled, one
completed `cov_ab` comparison per query ID. Samples alternate on/off order, discard the first pair
and report raw batch means, actual comparison counts and the median of the paired differences in
ns/query. The benchmark is not a pass/fail latency threshold.

## Local checks (T2 observer + T3 signatures snapshot)

- On arm64 macOS and CPython 3.14, built this checkout's rt32 with both diagnostic features and
  installed the private adapter. Each focused engine run passed **86 tests, 7 expected failures**.
  Reduced native resolver tests (4) and the no-default-features `polars-lazy/dtype-shadow` check
  passed. The local runtime omitted CI's Linux-specific `numa` flag.
- The same unmodified covariance/correlation test passed 12 cases without the plugin. With `-n 2`
  and the exact four covariance node IDs, pytest reported **4 passed, 8 three-way comparisons**.
  Raising the requirement to 3 for `in-memory-expr0` produced the intended teardown error (2
  comparisons); no test or resolver mutation was kept.
- With both IO plugins installed and importable, CI marker discovery on this machine selected 58,500
  unit nodes in 460 files (`--collect-only`, not a test run). Running the unmodified
  `test_statistics.py` with these markers, `-n 2` and the T2 plugin passed all 48 cases on each
  affinity: 9 complete comparisons, 2 unsupported records, 1,280 collects without records and 1 test
  without a local collect per lane.
- Parsed workflow YAML, checked every `run` body with `bash -n`, and ran actionlint 1.7.12. This is
  not a hosted CI run. The two broad commands depend on the T6 plugin's aggregate flags and JSON
  output, not present in the T2 snapshot; no full-suite pass is inferred from this tooling check.

### Release timing smoke, not an idle-machine estimate

Ran both benchmark commands above on Apple M5 Pro, macOS 27.2.1, CPython 3.14.10 and rustc
`1.100.0-nightly (0dfb098f3)`, at `840f65fb23` plus the T3 signature changes. Loaded rt32 and Cargo
release artifact both hashed to `03156d737ba45124a0375dd45df30b147fa0f1c96f9c3903956f61e9a718f874`.
The script refused the earlier debug build. Each measured enabled batch had 200 complete
comparisons; disabled and enabled each planned and returned the expected result 2,000 times per
engine, excluding warm-up.

Batch means in ns/query, in acquisition order (odd pairs on first, even pairs off first):

| Pair | In-memory off | In-memory on | Streaming off | Streaming on |
| ---: | ------------: | -----------: | ------------: | -----------: |
|    1 |      9288.940 |    18440.420 |     96042.270 |   125145.435 |
|    2 |      8956.050 |    10498.520 |    199193.740 |   121402.085 |
|    3 |     10405.415 |    13500.800 |     67853.750 |    84650.845 |
|    4 |      9046.845 |    10815.035 |     72912.510 |    64844.965 |
|    5 |     10615.000 |    12281.860 |    170214.140 |    79746.090 |
|    6 |      9052.500 |    13307.915 |    181818.140 |   175065.215 |
|    7 |     11266.020 |    11799.335 |    154089.745 |   246457.085 |
|    8 |     10856.030 |    10297.110 |    213535.260 |   114902.820 |
|    9 |     10021.870 |    11920.675 |    145734.990 |   126700.205 |
|   10 |     10901.630 |    12190.005 |    125903.750 |   118469.020 |

Median paired on − off: **+1.718 µs** in-memory and **−7.751 µs** streaming. The host was heavily
contended (one-minute load > 290 on 18 logical CPUs after the run), and the streaming differences
change sign and dwarf the median. These numbers verify the measurement path, not a speedup,
regression threshold, or cost of the broader T6 implementation. Repeat on an idle host with the
integrated observer before making a performance decision.

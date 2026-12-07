# T6 validation tools

## What the optional CI run covers

[Test dtype shadow](../../../.github/workflows/test-dtype-shadow.yml) is manual
(`workflow_dispatch`; GitHub requires registration on the default branch before dispatch). It does
not change ordinary tests, runtime features or publication. One Linux CPython 3.14 job builds a
debug rt32 with `dtype-trace` (lowering tests), `dtype-shadow` (observed collects) and `numa`
(Python CI parity), plus the private adapter. It checks the resolver and shadow consumer with
reduced Cargo features. There is no second runtime build between engine lanes.

1. Run all `check_*.py` focused tests on both affinities with `-n 2 -p dtype_shadow`. The
   [T6 focused gate](VALIDATION.md#t6-activate-gate-and-reproduce) requires complete comparisons for
   covariance, literal, structural, arithmetic and domain in **each** engine lane. Resolver-only
   tests need not issue a collect.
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
4. Each full invocation requires complete comparisons in all five families demonstrated by the
   [marker-matched witnesses](#existing-unit-suite-witnesses) below. The command is blocking:
   ordinary failures and plugin failures both propagate through `tee` (Actions `shell: bash` sets
   `pipefail`). Download `dtype-shadow-reports` for per-affinity JSON summaries, `.json.jsonl`
   per-test details and pytest logs from both suites. A failing run is evidence for triage, **not**
   a new baseline. A report-only diagnostic run cannot validate CI.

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

## Integrated T6 release measurement

The T6 observer, including the T5 fixes, was built from worker version
`c24a21df-4624-4bc9-8982-0248abe28106.1332401` with `CARGO_BUILD_JOBS=2 make build-release` and the
shadow feature as above. Loaded rt32 matched the release library SHA-256
`eab6575080ec30134d586710a0f41efffef91d13217800a791dd9152745e879c`. The T2 measurements below are
from a **different implementation** and are not the disabled baseline.

Used the same Apple M5 Pro, CPython 3.14.10 and rustc nightly `0dfb098f3`, in a separate time slot
with other broad validation paused. Before/after load averages were 2.71, 8.45, 49.75 (1, 5, 15 min;
18 logical CPUs). One Polars thread; 200 queries per batch, 10 measured pairs per engine. The on arm
verified 200 complete records in every batch; both modes checked every optimized logical plan and
returned value. All 10 pairs had longer planning intervals in the on arm, in each engine.

| Engine    | Median off (µs/query) | Median on (µs/query) | Median paired on − off (µs/query) |
| --------- | --------------------: | -------------------: | --------------------------------: |
| In-memory |                 6.448 |                9.167 |                            +2.761 |
| Streaming |                11.585 |               14.308 |                            +2.698 |

Raw batch means in ns/query (odd pairs on first, even pairs off first):

| Pair | In-memory off | In-memory on | Streaming off | Streaming on |
| ---: | ------------: | -----------: | ------------: | -----------: |
|    1 |      6701.640 |     9426.625 |     12020.190 |    15058.530 |
|    2 |      6426.270 |     9440.010 |     11712.330 |    14731.090 |
|    3 |      6492.260 |     9549.775 |     11841.870 |    14362.235 |
|    4 |      6674.175 |     9116.035 |     11375.415 |    14420.625 |
|    5 |      6421.880 |     9219.835 |     11484.950 |    14239.805 |
|    6 |      6470.445 |     9150.255 |     11769.405 |    14124.355 |
|    7 |      6365.400 |     9029.995 |     11343.485 |    14680.000 |
|    8 |      6277.035 |     9112.530 |     11611.860 |    14253.730 |
|    9 |      6473.350 |     9167.895 |     11558.115 |    14081.035 |
|   10 |      6223.370 |     9166.615 |     11365.050 |    13994.185 |

This is the cost of enabling shadowing in the monitored planning interval for the specified query.
It is not a suite-wide overhead estimate, a collection-time measurement, or an adoption threshold.

### Integrated focused gate

On the same source, built the private adapter and a debug rt32 with the workflow's three features.
Executed the focused and covariance Bash steps from the workflow on macOS, with this checkout's
environment. Default and in-memory each gave **181 passed, 10 expected failures** with
`report_only: false`, 0 unexpected records, 26 known records and no coverage errors. Each summary
reported **90 complete comparisons**: arithmetic 43, covariance 8, domain 4, literal 23, structural
12. Each `.json.jsonl` sidecar contained 191 per-test payloads. The unchanged covariance/correlation
control passed 12 tests off, and the four required cases passed with the plugin on (8 complete, 16
plan-only). These are focused and sentinel runs, not broad unit-suite results.

### Existing unit-suite witnesses

The discovery report identified five unchanged tests selected by
`-m "not release and not benchmark and not docs"`. Ran just these nodes under each broad lane's
command with `PYTEST_XDIST_AUTO_NUM_WORKERS=2`, substituting their node IDs for the directory. The
default lane left `POLARS_ENGINE_AFFINITY` unset; the second set it to `in-memory`. Both passed all
five tests with all five family requirements, no unexpected records or coverage errors, and 13
complete comparisons. Counts below are three-way records, not thresholds. The covariance parameter
explicitly selects in-memory under either affinity; the separate covariance probe gates both
explicit engines. CI still runs **the entire eligible suite**, not these five nodes.

| Family     | Node ID (from `py-polars`)                                                                    | Default | In-memory |
| ---------- | --------------------------------------------------------------------------------------------- | ------: | --------: |
| Structural | `tests/unit/datatypes/test_struct.py::test_struct_cols`                                       |       6 |         6 |
| Arithmetic | `tests/unit/datatypes/test_decimal.py::test_decimal_integer_ops_mixed_scale`                  |       1 |         1 |
| Domain     | `tests/unit/datatypes/test_map.py::test_map_get_inexact_literal_key_keeps_the_shape`          |       2 |         2 |
| Literal    | `tests/unit/functions/as_datatype/test_concat_list.py::test_concat_list_with_lit`             |       2 |         2 |
| Covariance | `tests/unit/operations/test_statistics.py::test_cov_corr_mixed_float_schema[in-memory-expr0]` |       2 |         2 |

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

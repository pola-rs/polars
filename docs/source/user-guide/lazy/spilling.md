# Spilling to disk

The streaming engine can process data that does not fit in memory. Operations that must hold a lot
of data at once, such as sorts, joins, group-bys and window functions, keep their data in memory
while it fits. When the memory in use goes over a budget, Polars writes some of that data to disk
(it _spills_) and reads it back when it is needed. The benefit over swap is that this can be done
more intelligently.

Spilling is on by default. It only applies to the streaming engine, which is the default engine for
`LazyFrame.collect()`. Note that a `collect` materializes the result to an in-memory `DataFrame`
that needs to fit into memory. If your final result does not fit into memory, make sure to `sink` to
a file.

## Memory budget

The streaming engine starts spilling when the memory used by Polars goes over the _memory budget_.
The budget is the smaller of:

- `POLARS_OOC_MEMORY_BUDGET_FRACTION` times the total memory, and
- `POLARS_OOC_MEMORY_BUDGET_MB`, if set.

The total memory is the smallest of the physical memory and any cgroup memory limit, so Polars
respects the memory limit of a container (e.g. Docker or Kubernetes).

Set a fixed budget in megabytes (1 MB = 1,000,000 bytes) with `Config.set_memory_budget`, either for
the whole session or for one query:

```python
pl.Config.set_memory_budget(4_000)  # 4 GB for the whole session

with pl.Config(memory_budget=4_000):  # 4 GB for this block only
    result = lf.collect()

pl.Config.set_memory_budget(None)  # back to the default
```

Or with environment variables, before Polars is imported:

```bash
export POLARS_OOC_MEMORY_BUDGET_MB=4000
# or as a fraction of the total memory
export POLARS_OOC_MEMORY_BUDGET_FRACTION=0.5
```

The budget is a target, not a hard limit. If you run more than one Polars process on the same
machine, give each process its own share of the memory.

## Spill location

Spill files are written to a directory on local disk. The default is:

| Platform | Default spill directory                      |
| -------- | -------------------------------------------- |
| Linux    | `/var/tmp/polars-$USER/spill`                |
| macOS    | `$TMPDIR/polars-$USER/spill`                 |
| Windows  | `%TEMP%\polars-%USERNAME%\spill`             |
| Other    | the system temporary directory, as for macOS |

On Linux, `/var/tmp` is used instead of `/tmp` because `/tmp` is often a `tmpfs`, which lives in
memory: spilling to it would not free any memory.

Set `POLARS_OOC_SPILL_DIR` to spill somewhere else, for example a fast local NVMe drive:

```bash
export POLARS_OOC_SPILL_DIR=/mnt/nvme/polars-spill
```

The directory is read the first time Polars spills, so set it before running a query. Each process
writes into its own subdirectory, named after its process id, that only the current user can read.
Spill files are removed as soon as they are no longer needed. If a process is killed and leaves
files behind, the next Polars process to spill cleans them up.

## Disk budget

`POLARS_OOC_DISK_BUDGET_MB` limits how much data a process can have spilled to disk at one time. If
it is not set, the budget is 80% of the disk space that was available in the spill directory when
the process first spilled, or 64,000 MB (64 GB) if that can't be determined. Spilling also always
leaves at least `POLARS_OOC_MIN_FREE_DISK_MB` free on that disk, 1,000 MB (1 GB) by default. When a
query needs more disk space than either limit allows, it is stopped with an error:

```text
ComputeError: query aborted: out of disk space for spilling, see POLARS_OOC_DISK_BUDGET_MB and POLARS_OOC_MIN_FREE_DISK_MB
```

To set the budget yourself:

```bash
export POLARS_OOC_DISK_BUDGET_MB=500000  # 500 GB
```

## Compression

Spilled data is written as Arrow IPC, compressed with zstd. `POLARS_OOC_SPILL_COMPRESSION_LEVEL`
sets the zstd level (default `1`). Set it to `0` to turn compression off, which can be faster on
fast disks with data that does not compress well. Higher levels use less disk and disk bandwidth,
but more CPU.

## Inspecting spilling

Set `POLARS_OOC_LOG_METRICS=1` to print spill statistics to stderr for each operator that can spill,
when it finishes:

```text
spill_stats(sort): relief_mb_s(123.55), io(spill=1.80s, unspill=1.15s), spill(succ=100.0%, n=72), ...
prefetch_stats(sort): file_mb(written=21.1, read=21.1), unspill(demand=72/76.3mb, prefetch=0/0.0mb), ...
```

`file_mb` shows how much data an operator wrote to and read from disk. If an operator spills a lot,
a larger memory budget or a faster spill disk will speed up the query. Set `POLARS_VERBOSE=1` to
also print the total memory Polars detected.

## Hard memory limit

The memory budget makes Polars spill, but it does not stop a query that uses more memory than it. To
guard against a query using too much memory, for example on a shared machine, you can set a hard
limit:

```bash
export POLARS_OOMKILL_THRESHOLD_MB=16000
# or as a fraction of the total memory
export POLARS_OOMKILL_THRESHOLD_FRACTION=0.95
```

When Polars' memory use goes over this limit, the process is stopped immediately. This is off by
default. Set it well above the memory budget, otherwise queries that would have succeeded by
spilling are stopped.

## Reference

| Environment variable                     | Default   | Description                                                                                           |
| ---------------------------------------- | --------- | ----------------------------------------------------------------------------------------------------- |
| `POLARS_OOC_MEMORY_BUDGET_MB`            | not set   | Memory budget in MB. Also set by `Config.set_memory_budget`.                                          |
| `POLARS_OOC_MEMORY_BUDGET_FRACTION`      | `0.8`     | Memory budget as a fraction of the total memory. The smaller of the two budgets is used.              |
| `POLARS_OOC_SPILL_DIR`                   | see above | Directory to write spill files to.                                                                    |
| `POLARS_OOC_DISK_BUDGET_MB`              | see above | Most data a process can have spilled at once, in MB. A query that needs more fails.                   |
| `POLARS_OOC_MIN_FREE_DISK_MB`            | `1000`    | Disk space in MB that spilling leaves free in the spill directory. A query that needs more fails.     |
| `POLARS_OOC_SPILL_COMPRESSION_LEVEL`     | `1`       | zstd level of spill files. `0` turns compression off.                                                 |
| `POLARS_OOC_LOG_METRICS`                 | `0`       | Print spill statistics per operator.                                                                  |
| `POLARS_OOC_MEMORY_PREFETCH_FRACTION`    | `0.5`     | Spilled data is read back ahead of time while memory use is below this fraction of the memory budget. |
| `POLARS_OOC_MAX_PARALLEL_SPILL_TASKS`    | `64`      | Most spill writes at once. Read once per process.                                                     |
| `POLARS_OOC_MAX_PARALLEL_PREFETCH_TASKS` | `64`      | Most spill reads ahead of time at once. Read once per process.                                        |
| `POLARS_OOMKILL_THRESHOLD_MB`            | not set   | Stop the process when its memory use goes over this many MB.                                          |
| `POLARS_OOMKILL_THRESHOLD_FRACTION`      | not set   | Stop the process when its memory use goes over this fraction of the total memory.                     |

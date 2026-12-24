"""Trace paired pipe_with_schema calls on Windows with an instrumented Polars build."""

import argparse
import ctypes
import json
import mmap
import os
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter
from pathlib import Path

FORCE_GROW = "POLARS_PIPE_FORCE_GROW"
CONDITIONS = ("control", "forced")
TRIALS = 32
CHILD_TIMEOUT = 12
TOTAL_TIMEOUT = 300
PHASE_MARKER = "PIPE_TRACE_CONDITION "
WORKER_STACK_BYTES = 4 * 1024 * 1024
TEMP_MAPPING_BYTES = 64 * 1024 * 1024


class Sentinel:
    __slots__ = ("__weakref__",)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def relation(baseline, sample):
    if baseline["tid"] != sample["tid"]:
        return "thread_change"

    low, high = baseline["stack"]
    sample_low, sample_high = sample["stack"]
    if (low, high) == (sample_low, sample_high):
        return "same"
    if sample_low >= high:
        return "above"
    if sample_high <= low:
        return "below"
    return "overlap"


class StackTrace:
    def __init__(self):
        self.stack_limits = ctypes.WinDLL("kernel32").GetCurrentThreadStackLimits
        self.stack_limits.argtypes = [ctypes.POINTER(ctypes.c_size_t)] * 2
        self.stack_limits.restype = None
        self.probes = []

    def sample(self, condition, phase):
        tid = threading.get_native_id()
        low, high = ctypes.c_size_t(), ctypes.c_size_t()
        self.stack_limits(ctypes.byref(low), ctypes.byref(high))
        destroyed = []

        def record(_):
            destroyed.append((time.perf_counter_ns(), threading.get_native_id()))

        sentinel = Sentinel()
        sentinel_ref = weakref.ref(sentinel, record)
        drop_ns = time.perf_counter_ns()
        del sentinel
        immediate = destroyed[0] if destroyed else None
        sample = {
            "condition": condition,
            "phase": phase,
            "tid": tid,
            "stack": [low.value, high.value],
            "drop_ns": drop_ns,
            "observed_ns": time.perf_counter_ns(),
            "immediate": immediate is not None,
            "destroyed": immediate,
        }
        # Keep the weak reference registered without reading its referent.
        self.probes.append((sample, sentinel_ref, destroyed))
        emit("sample", **sample)
        if not 0 < low.value < high.value:
            raise RuntimeError(f"Invalid Windows stack bounds in {condition}/{phase}")
        return sample

    def finish(self):
        for sample, _, destroyed in self.probes:
            event = destroyed[0] if destroyed else None
            if sample["immediate"]:
                state = "immediate"
            else:
                state = "delayed" if event is not None else "pending"
            emit(
                "weakref_final",
                condition=sample["condition"],
                phase=sample["phase"],
                observed_ns=time.perf_counter_ns(),
                state=state,
                destroyed=event,
            )


def condition_order(trial):
    return CONDITIONS if trial % 2 == 0 else CONDITIONS[::-1]


def run_child(trial):
    import polars as pl

    order = condition_order(trial)
    emit(
        "trial_start",
        trial=trial,
        pid=os.getpid(),
        order=order,
        python=sys.version,
        polars=pl.__version__,
    )
    trace = StackTrace()
    expected = {"x": pl.Int64}
    passed = True
    for condition in order:
        callback_samples = []

        def identity(lf, _schema):
            emit(
                "callback_enter",
                condition=condition,
                time_ns=time.perf_counter_ns(),
            )
            callback_samples.append(trace.sample(condition, "callback"))
            emit(
                "callback_return",
                condition=condition,
                time_ns=time.perf_counter_ns(),
            )
            return lf

        frame = pl.LazyFrame({"x": [1]}).pipe_with_schema(identity)
        print(f"{PHASE_MARKER}{condition}", file=sys.stderr, flush=True)
        before = trace.sample(condition, "before")
        if condition == "forced":
            os.environ[FORCE_GROW] = "1"
        try:
            schema = frame.collect_schema()
            collect_return_ns = time.perf_counter_ns()
        finally:
            os.environ.pop(FORCE_GROW, None)
            after = trace.sample(condition, "after")

        schema_ok = dict(schema) == expected
        passed &= schema_ok and len(callback_samples) == 1
        emit(
            "condition_result",
            condition=condition,
            schema={name: str(dtype) for name, dtype in schema.items()},
            schema_ok=schema_ok,
            collect_return_ns=collect_return_ns,
            callback_count=len(callback_samples),
            before_to_callback=[
                relation(before, sample) for sample in callback_samples
            ],
            callback_to_after=[relation(sample, after) for sample in callback_samples],
            before_to_after=relation(before, after),
        )

    trace.finish()
    emit("trial_end", passed=passed)
    return 0 if passed else 1


def grow_markers(path):
    condition = "unattributed"
    counts = dict.fromkeys((*CONDITIONS, condition), 0)
    with path.open(encoding="utf-8", errors="replace") as stderr:
        for line in stderr:
            if line.startswith(PHASE_MARKER):
                condition = line.removeprefix(PHASE_MARKER).strip()
            elif line.startswith("PIPE_GROW "):
                counts[condition] += 1
    return counts


def run_worker(trial):
    main_tid = threading.get_native_id()
    ready = threading.Event()
    status = 1
    with mmap.mmap(-1, TEMP_MAPPING_BYTES) as mapping:

        def target():
            nonlocal status
            ready.wait()
            # Python is already executing on the worker's native stack here.
            mapping.close()
            emit(
                "worker_start",
                main_tid=main_tid,
                worker_tid=threading.get_native_id(),
                stack_size_requested=WORKER_STACK_BYTES,
                released_allocation="anonymous_mmap",
                released_bytes=TEMP_MAPPING_BYTES,
            )
            status = run_child(trial)

        worker = threading.Thread(target=target)
        previous_size = threading.stack_size(WORKER_STACK_BYTES)
        try:
            worker.start()
        finally:
            threading.stack_size(previous_size)
            ready.set()
        worker.join()
    return status


def run_trial(trial, directory, env, timeout, *, worker=False):
    stdout_path = directory / f"{trial:02d}.jsonl"
    stderr_path = directory / f"{trial:02d}.stderr"
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--trial",
        str(trial),
    ]
    if worker:
        command.append("--worker")
    returncode = None
    error = None
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            result = subprocess.run(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout,
                check=False,
            )
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            error = "timeout"
        except OSError as exc:
            error = str(exc)

    with stdout_path.open(encoding="utf-8", errors="replace") as stdout:
        records = []
        for line in stdout:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                error = error or "invalid JSONL from child"

    results = [row for row in records if row["event"] == "condition_result"]
    markers = grow_markers(stderr_path)
    passed = (
        error is None
        and returncode == 0
        and records[-1:] == [{"event": "trial_end", "passed": True}]
        and [row["condition"] for row in results] == list(condition_order(trial))
        and markers == {"control": 0, "forced": 1, "unattributed": 0}
    )
    return {
        "trial": trial,
        "passed": passed,
        "returncode": returncode,
        "error": error,
        "grow_markers": markers,
        "conditions": results,
        "weakrefs": [row for row in records if row["event"] == "weakref_final"],
        "stdout": stdout_path.name,
        "stderr": stderr_path.name,
    }


def run_driver(output_dir, *, worker=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="pipe-schema-", dir=output_dir.resolve()))
    mode = "worker" if worker else "main"
    emit("evidence_dir", path=str(directory), mode=mode)
    env = os.environ.copy()
    env.pop(FORCE_GROW, None)
    env["PYTHONIOENCODING"] = "utf-8"
    deadline = time.monotonic() + TOTAL_TIMEOUT
    trials = []
    with (directory / "trials.jsonl").open("w", encoding="utf-8") as ledger:
        for trial in range(TRIALS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            result = run_trial(
                trial, directory, env, min(remaining, CHILD_TIMEOUT), worker=worker
            )
            trials.append(result)
            print(json.dumps(result), file=ledger, flush=True)

    relations = {condition: Counter() for condition in CONDITIONS}
    weakrefs = {
        condition: {phase: Counter() for phase in ("before", "callback", "after")}
        for condition in CONDITIONS
    }
    markers = Counter()
    for trial in trials:
        markers.update(trial["grow_markers"])
        if not trial["passed"]:
            continue
        for result in trial["conditions"]:
            relations[result["condition"]].update(result["before_to_callback"])
        for probe in trial["weakrefs"]:
            weakrefs[probe["condition"]][probe["phase"]][probe["state"]] += 1

    passed_count = sum(trial["passed"] for trial in trials)
    summary = {
        "mode": mode,
        "requested_trials": TRIALS,
        "attempted_trials": len(trials),
        "passed_trials": passed_count,
        "failed_trials": [trial["trial"] for trial in trials if not trial["passed"]],
        "unattempted_trials": list(range(len(trials), TRIALS)),
        "grow_markers": markers,
        "before_to_callback": relations,
        "weakrefs": weakrefs,
        "passed": passed_count == TRIALS,
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    emit("summary", **summary)
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker", action="store_true", help="run each pair on a 4 MiB worker stack"
    )
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("this diagnostic requires Windows")
    if args.trial is not None:
        os.environ.pop(FORCE_GROW, None)
        if args.worker:
            return run_worker(args.trial)
        return run_child(args.trial)
    return run_driver(args.output_dir, worker=args.worker)


if __name__ == "__main__":
    sys.exit(main())

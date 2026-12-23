"""Observe the Windows credential helper in CI slot 31226."""

from contextlib import contextmanager, nullcontext
import gc
from itertools import count
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import FrameType, GeneratorType
from unittest.mock import patch

try:
    import pytest
except ModuleNotFoundError as exc:
    if exc.name != "pytest":
        raise
    pytest = None


CLOUD_TESTS = "tests/unit/io/cloud/"
CREDENTIAL_TESTS = CLOUD_TESTS + "test_credential_provider.py"
PROCESS_TESTS = {
    "test_credential_provider_aws_expiry",
    "test_sql_reads_aws_profile_through_boto3",
    "test_sql_plan_keeps_default_credential_provider",
    "test_sql_statements_use_default_credential_provider",
    "test_sql_leaves_out_custom_default_credential_provider",
}

# Only query the launcher and its direct children. The virtual environment's
# launcher can stay alive while the actual Python interpreter is blocked.
WINDOWS_SNAPSHOT = """
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$WarningPreference = 'SilentlyContinue'
function Show-ProcessState($processId, $role, $parentId) {
    try {
        $process = Get-Process -Id $processId -ErrorAction Stop
    } catch {
        Write-Output "role=$role pid=$processId parent_pid=$parentId state=gone_or_unavailable"
        return
    }
    $cpu = $process.CPU
    Write-Output "role=$role pid=$processId parent_pid=$parentId state=present cpu_seconds=$cpu"
    try {
        foreach ($thread in $process.Threads) {
            $threadId = $thread.Id
            $state = $thread.ThreadState
            $reason = '-'
            if ($state -eq 'Wait') {
                try { $reason = $thread.WaitReason } catch { $reason = 'unavailable' }
            }
            Write-Output "role=$role pid=$processId tid=$threadId state=$state wait_reason=$reason"
        }
    } catch {
        Write-Output "role=$role pid=$processId threads=unavailable"
    }
}
Show-ProcessState $launcherId 'launcher' $workerId
try {
    $children = @(Get-CimInstance -ClassName Win32_Process -Property ProcessId `
        -Filter "ParentProcessId = $launcherId" -OperationTimeoutSec 3)
    Write-Output "launcher_pid=$launcherId children=$($children.Count)"
    foreach ($child in $children) {
        Show-ProcessState $child.ProcessId 'child' $launcherId
    }
} catch {
    Write-Output "launcher_pid=$launcherId children=unavailable"
}
"""


def pytest_collection_modifyitems(config, items):
    result = yield
    if os.environ.get("POLARS_SQL_HELPER_TRACE_PREFIX") == "1":
        cloud_end = max(
            (
                index
                for index, item in enumerate(items)
                if item.nodeid.startswith(CLOUD_TESTS)
            ),
            default=-1,
        )
        if cloud_end < 0:
            raise pytest.UsageError("Windows helper diagnostic found no cloud tests")
        prefix = items[: cloud_end + 1]
        deselected = []
        for item in items[cloud_end + 1 :]:
            if item.get_closest_marker("xdist_group") is not None:
                prefix.append(item)
            else:
                deselected.append(item)
        config.hook.pytest_deselected(items=deselected)
        items[:] = prefix
    return result


def windows_snapshot(launcher_pid, worker_pid, mark):
    script = (
        f"$launcherId = {launcher_pid}\n$workerId = {worker_pid}\n" + WINDOWS_SNAPSHOT
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=8,
            text=True,
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired:
        mark("windows-snapshot-timeout")
    except OSError:
        mark("windows-snapshot-unavailable")
    else:
        for line in result.stdout.splitlines():
            mark(f"windows {line}")
        mark(f"windows-snapshot-end returncode={result.returncode}")


# Serialize changes to subprocess's Windows class attributes across traced launches.
_launch_lock = threading.Lock()


class WindowsHandleTrace:
    def __init__(self):
        self.events = []
        self.pairs = []
        self.flushed = 0
        self.pairs_flushed = False
        self.flush_lock = threading.Lock()
        self.get_handles_code = subprocess.Popen._get_handles.__code__
        self.popen_id = None

    @contextmanager
    def instrument(self):
        with _launch_lock:
            original_handle = subprocess.Handle
            make_inheritable = subprocess.Popen._make_inheritable
            launch_thread = threading.get_ident()
            handle_ids = count(1)

            class HandleType(type):
                def __instancecheck__(cls, instance):
                    # Windows subprocess uses this check in error cleanup.
                    return isinstance(instance, original_handle)

            class TracedHandle(original_handle, metaclass=HandleType):
                def __new__(cls, value):
                    if threading.get_ident() != launch_thread:
                        return original_handle(value)
                    handle = original_handle.__new__(cls, value)
                    handle.trace_id = next(handle_ids)
                    return handle

                def Close(self, *args, **kwargs):
                    was_open = not self.closed
                    original_handle.Close(self, *args, **kwargs)
                    if was_open:
                        record("close", self)

                def __del__(self):
                    was_open = not self.closed
                    original_handle.__del__(self)
                    if was_open:
                        record("finalize-close", self)

                def Detach(self):
                    value = original_handle.Detach(self)
                    record("detach", self)
                    return value

            def record(action, handle):
                self.events.append(
                    (time.monotonic_ns(), action, int(handle), handle.trace_id)
                )

            def duplicate(process, handle):
                result = make_inheritable(process, handle)
                if threading.get_ident() == launch_thread:
                    self.popen_id = id(process)
                    original_id = (
                        handle.trace_id if type(handle) is TracedHandle else None
                    )
                    self.pairs.append(
                        (
                            time.monotonic_ns(),
                            int(handle),
                            original_id,
                            int(result),
                            result.trace_id,
                        )
                    )
                return result

            self.handle_type_id = id(TracedHandle)
            with (
                patch.object(subprocess, "Handle", TracedHandle),
                patch.object(subprocess.Popen, "_make_inheritable", duplicate),
            ):
                yield

    def flush(self, mark):
        with self.flush_lock:
            roles = {}
            for index, (
                ns,
                original,
                original_id,
                duplicate,
                duplicate_id,
            ) in enumerate(self.pairs):
                if not self.pairs_flushed:
                    mark(
                        f"handle-pair index={index} event_ns={ns} "
                        f"original={original} original_id={original_id} "
                        f"duplicate={duplicate} duplicate_id={duplicate_id}"
                    )
                if original_id is not None:
                    roles[original, original_id] = (index, "original")
                roles[duplicate, duplicate_id] = (index, "duplicate")

            self.pairs_flushed = True

            # A finalizer can append more events from a different thread.
            end = len(self.events)
            for ns, action, value, identity in self.events[self.flushed : end]:
                role = roles.get((value, identity))
                if role is not None:
                    index, kind = role
                    mark(
                        f"handle-{action} index={index} kind={kind} "
                        f"value={value} id={identity} event_ns={ns}"
                    )
            self.flushed = end

    def inspect_gc(self):
        tracked_ids = {
            (value, identity)
            for _, original, original_id, duplicate, duplicate_id in self.pairs
            for value, identity in ((original, original_id), (duplicate, duplicate_id))
            if identity is not None
        }
        observations = []
        objects = gc.get_objects()
        for obj in objects:
            if (
                id(type(obj)) == self.handle_type_id
                and (int(obj), getattr(obj, "trace_id", None)) in tracked_ids
            ):
                referrers = sorted(
                    {
                        referrer_name(ref)
                        for ref in gc.get_referrers(obj)
                        if ref is not objects
                    }
                )
                observations.append(
                    f"gc-handle value={int(obj)} id={obj.trace_id} "
                    f"closed={obj.closed} referrers={','.join(referrers) or '-'}"
                )
            elif (
                type(obj) is FrameType
                and obj.f_code is self.get_handles_code
                and id(obj.f_locals.get("self")) == self.popen_id
            ):
                observations.append(f"gc-frame code=_get_handles id={id(obj)}")
        return observations


def referrer_name(ref):
    if type(ref) is FrameType:
        name = ref.f_code.co_name
    elif type(ref) is GeneratorType:
        name = ref.gi_code.co_name
    else:
        name = type(ref).__name__
    return (
        name if name.isascii() and name.isidentifier() and len(name) <= 64 else "other"
    )


@contextmanager
def trace_provider(mark, worker_pid):
    """Trace matching botocore credential processes, writing diagnostic lines via mark."""
    from botocore.credentials import ProcessProvider

    helper_count = 0
    original_retrieve = ProcessProvider._retrieve_credentials_using

    def retrieve(provider, credential_process):
        original_popen = provider._popen

        def popen(argv, *args, **kwargs):
            nonlocal helper_count
            if (
                len(argv) != 3
                or argv[1] != "-c"
                or os.path.normcase(argv[0]) != os.path.normcase(sys.executable)
                or not argv[2].startswith(
                    ("print(open(", "from pathlib import Path; print(Path(")
                )
            ):
                mark("helper-skipped unmatched fixture command")
                return original_popen(argv, *args, **kwargs)

            helper_count += 1
            label = f"helper={helper_count}"

            def snapshot(event):
                mark(f"{event} {label}")

            handles = WindowsHandleTrace() if os.name == "nt" else None
            snapshot("launch-begin")
            try:
                with handles.instrument() if handles else nullcontext():
                    process = original_popen(argv, *args, **kwargs)
            except BaseException:
                snapshot("launch-error")
                if handles:
                    handles.flush(snapshot)
                raise
            label += f" pid={process.pid}"
            snapshot("launch-end")
            if handles:
                handles.flush(snapshot)
            original_communicate = process.communicate

            def communicate(*args, **kwargs):
                del process.communicate
                done = threading.Event()

                def sample():
                    captured_windows_state = False
                    captured_gc = False
                    while not done.wait(5):
                        poll = process.poll()
                        stdout = getattr(process, "stdout_thread", None)
                        stderr = getattr(process, "stderr_thread", None)
                        stdout_alive = stdout.is_alive() if stdout else None
                        stderr_alive = stderr.is_alive() if stderr else None
                        snapshot(
                            f"waiting poll={poll} stdout_reader_alive={stdout_alive} "
                            f"stderr_reader_alive={stderr_alive}"
                        )
                        if handles:
                            handles.flush(snapshot)
                            if (
                                poll == 0
                                and stdout_alive
                                and stderr_alive
                                and not captured_gc
                            ):
                                captured_gc = True
                                observations = handles.inspect_gc()
                                for observation in observations:
                                    snapshot(observation)
                                snapshot(
                                    f"gc-collect-begin retained={len(observations)}"
                                )
                                collected = gc.collect()
                                snapshot(f"gc-collect-end collected={collected}")
                                handles.flush(snapshot)
                            if not captured_windows_state:
                                captured_windows_state = True
                                snapshot("windows-snapshot-begin")
                                windows_snapshot(process.pid, worker_pid, snapshot)

                threading.Thread(target=sample, daemon=True).start()
                mark(f"communicate-begin {label}")
                try:
                    result = original_communicate(*args, **kwargs)
                except BaseException:
                    mark(f"communicate-error {label}")
                    raise
                else:
                    mark(f"communicate-end {label} returncode={process.returncode}")
                    return result
                finally:
                    done.set()
                    if handles:
                        handles.flush(snapshot)

            process.communicate = communicate
            return process

        with patch.object(provider, "_popen", popen):
            return original_retrieve(provider, credential_process)

    with patch.object(ProcessProvider, "_retrieve_credentials_using", retrieve):
        yield


def pytest_runtest_call(item):
    path, _, test = item.nodeid.partition("::")
    if not (path.endswith(CREDENTIAL_TESTS) and test.split("@", 1)[0] in PROCESS_TESTS):
        return (yield)

    directory = Path(
        os.environ.get(
            "POLARS_SQL_HELPER_TRACE_DIR",
            str(Path(tempfile.gettempdir()) / "polars-sql-helper-trace"),
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    worker_pid = os.getpid()
    fd, name = tempfile.mkstemp(prefix=f"{worker}-", suffix=".log", dir=directory)
    os.close(fd)
    trace_path = Path(name)
    start_ns = time.monotonic_ns()

    def mark(event):
        elapsed = (time.monotonic_ns() - start_ns) / 1e9
        try:
            with trace_path.open("a", encoding="ascii") as out:
                out.write(f"{elapsed:.6f} {event}\n")
        except (OSError, UnicodeError):
            pass

    mark(f"test-begin test={test} worker_pid={worker_pid}")
    try:
        with trace_provider(mark, worker_pid):
            return (yield)
    finally:
        mark("test-end")


if pytest is not None:
    pytest_collection_modifyitems = pytest.hookimpl(wrapper=True, tryfirst=True)(
        pytest_collection_modifyitems
    )
    pytest_runtest_call = pytest.hookimpl(wrapper=True)(pytest_runtest_call)

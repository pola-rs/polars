"""Observe the Windows credential helper in CI slot 31226."""

from contextlib import contextmanager, nullcontext
import gc
import heapq
from itertools import count
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import CellType, FrameType, GeneratorType, TracebackType
from unittest.mock import patch
from weakref import ref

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


class DeallocationSentinel:
    __slots__ = ("__weakref__",)


class WindowsDeallocationTrace:
    def __init__(self):
        import ctypes

        self.probes = []
        self.skipped_launches = 0
        self.stack_limits = ctypes.windll.kernel32.GetCurrentThreadStackLimits
        # PULONG_PTR points to an unsigned pointer-sized integer.
        self.stack_limits.argtypes = [ctypes.POINTER(ctypes.c_size_t)] * 2
        self.stack_limits.restype = None

    def sample(self, phase, mark, helper=None):
        import ctypes

        if helper is not None and helper > 8:
            self.skipped_launches += 1
            return
        location = f"phase={phase} helper={helper if helper is not None else '-'}"
        tid = threading.get_native_id()
        low = ctypes.c_size_t()
        high = ctypes.c_size_t()
        self.stack_limits(ctypes.byref(low), ctypes.byref(high))
        sentinel = DeallocationSentinel()
        destroyed = []

        def record(_):
            destroyed.append((time.monotonic_ns(), threading.get_native_id()))

        sentinel_ref = ref(sentinel, record)
        del sentinel
        event = destroyed[0] if destroyed else None
        # Keep the callback registered through test end, without reading the referent.
        self.probes.append((location, sentinel_ref, destroyed, event is not None))
        outcome = (
            f"destroyed_ns={event[0]} destroyed_tid={event[1]}"
            if event is not None
            else "destroyed_ns=- destroyed_tid=-"
        )
        mark(
            f"deallocation {location} tid={tid} stack_low={low.value:#x} "
            f"stack_high={high.value:#x} immediate={event is not None} {outcome}"
        )

    def finish(self, mark):
        self.sample("test-end", mark)
        for location, _, destroyed, immediate in self.probes:
            if not immediate:
                event = destroyed[0] if destroyed else None
                if event is None:
                    mark(f"deallocation-pending {location} observed_at=test-end")
                else:
                    mark(
                        f"deallocation-delayed {location} destroyed_ns={event[0]} "
                        f"destroyed_tid={event[1]} observed_at=test-end"
                    )
        if self.skipped_launches:
            mark(f"deallocation-launch-limit skipped={self.skipped_launches}")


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

            self.handle_type = ref(TracedHandle)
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

    def find_writers(self, process):
        # CPython duplicates stdin, stdout, stderr in this order.
        if id(process) != self.popen_id or len(self.pairs) != 3:
            return None
        handle_type = self.handle_type()
        if handle_type is None:
            return None
        for frame in gc.get_objects():
            if (
                type(frame) is not FrameType
                or frame.f_code is not self.get_handles_code
            ):
                continue
            local = frame.f_locals
            if local.get("self") is not process:
                continue
            close_fds = local.get("err_close_fds")
            if type(close_fds) is not list:
                continue
            writers = []
            for index, name in ((1, "c2pwrite"), (2, "errwrite")):
                _, value, trace_id, dup_value, dup_id = self.pairs[index]
                duplicate = local.get(name)
                if not (
                    type(duplicate) is handle_type
                    and duplicate.trace_id == dup_id
                    and int(duplicate) == dup_value
                    and duplicate.closed
                ):
                    break
                matches = [
                    fd
                    for fd in close_fds
                    if type(fd) is handle_type
                    and fd.trace_id == trace_id
                    and int(fd) == value
                ]
                if len(matches) != 1:
                    break
                writers.append(matches[0])
            if len(writers) == 2 and writers[0] is not writers[1]:
                return frame, close_fds, *writers
        return None

    def inspect_writers(self, process):
        match = self.find_writers(process)
        if match is None:
            return None, ["writer-match found=False"]
        frame, close_fds, stdout, stderr = match
        identity = tuple(map(id, match))
        observations = [
            f"writer-match frame_id={id(frame)} list_id={id(close_fds)} "
            f"stdout_id={stdout.trace_id} stdout_open={not stdout.closed} "
            f"stderr_id={stderr.trace_id} stderr_open={not stderr.closed} "
            f"frame_trace_present={frame.f_trace is not None}"
        ]
        observations.extend(referrer_graph(frame, close_fds, id(match)))
        return identity, observations

    def probe_stall(self, process, done, mark):
        identity, observations = self.inspect_writers(process)
        for observation in observations:
            mark(observation)
        # The inspection returns only IDs and log strings. Drop every inspection
        # reference before collecting so diagnostic objects cannot keep pipes open.
        mark(f"gc-collect-begin enabled={gc.isenabled()} debug_flags={gc.get_debug()}")
        collected = gc.collect()
        mark(f"gc-collect-end collected={collected}")
        self.flush(mark)
        match = self.find_writers(process) if identity is not None else None
        if match is None or tuple(map(id, match)) != identity:
            mark("writer-post-gc same_match=False")
            return

        frame, close_fds, stdout, stderr = match
        mark(
            f"writer-post-gc same_match=True stdout_open={not stdout.closed} "
            f"stderr_open={not stderr.closed}"
        )
        stdout_reader = process.stdout_thread
        stderr_reader = process.stderr_thread
        if (
            stdout.closed
            or stderr.closed
            or not stdout_reader.is_alive()
            or not stderr_reader.is_alive()
            or process.poll() != 0
            or done.is_set()
        ):
            return

        for name, writer, reader in (
            ("stderr", stderr, stderr_reader),
            ("stdout", stdout, stdout_reader),
        ):
            if (
                done.is_set()
                or writer.closed
                or not reader.is_alive()
                or frame.f_locals.get("err_close_fds") is not close_fds
                or not any(fd is writer for fd in close_fds)
            ):
                mark(f"writer-probe-skipped stream={name}")
                return
            try:
                writer.Close()
            except OSError:
                mark(f"writer-probe-close-error stream={name}")
                return
            self.flush(mark)
            reader.join(timeout=1)
            mark(
                f"writer-probe-after-close stream={name} "
                f"stdout_reader_alive={stdout_reader.is_alive()} "
                f"stderr_reader_alive={stderr_reader.is_alive()}"
            )


def safe_type_name(obj_type):
    name = type.__dict__["__name__"].__get__(obj_type, type)
    return (
        name if name.isascii() and name.isidentifier() and len(name) <= 64 else "other"
    )


def node_label(obj):
    obj_type = type(obj)
    label = f"type={safe_type_name(obj_type)} id={id(obj)}"
    line = None
    if obj_type is FrameType:
        frame = obj
    elif obj_type is TracebackType:
        frame = obj.tb_frame
        line = obj.tb_lineno
    elif obj_type is GeneratorType:
        frame = obj.gi_frame
    else:
        frame = None
    if frame is not None:
        code = frame.f_code.co_name
        if code.isascii() and code.isidentifier() and len(code) <= 64:
            label += f" code={code}"
        label += f" line={frame.f_lineno if line is None else line}"
    return label


def referrer_graph(frame, close_fds, match_id):
    # The pending heap stores IDs only. Ignore the map that owns the pending
    # objects and all diagnostic frames above this call.
    pending = {id(frame): frame, id(close_fds): close_fds}
    diagnostic = {id(pending), match_id}
    diagnostic_frame = sys._getframe(1)
    while diagnostic_frame is not None:
        diagnostic.add(id(diagnostic_frame))
        diagnostic_frame = diagnostic_frame.f_back
    seen = set(pending)
    queue = [(0, 0, id(frame)), (0, 0, id(close_fds))]
    heapq.heapify(queue)
    deadline = time.monotonic() + 10
    scans = 0
    edges = 0
    observations = []
    while queue and scans < 32 and edges < 128 and time.monotonic() < deadline:
        _, depth, identity = heapq.heappop(queue)
        node = pending.pop(identity)
        if depth == 12:
            continue
        scans += 1
        referrers = gc.get_referrers(node)
        for parent in referrers:
            if time.monotonic() >= deadline or edges >= 128:
                break
            parent_id = id(parent)
            if parent_id in diagnostic:
                continue
            parent_type = type(parent)
            if parent_type is FrameType or parent_type is TracebackType:
                priority = 0
            elif (
                parent_type is CellType
                or parent_type is GeneratorType
                or issubclass(parent_type, BaseException)
            ):
                priority = 1
            elif any(
                parent_type is container
                for container in (dict, list, tuple, set, frozenset)
            ):
                priority = 2
            else:
                priority = 3
            observations.append(
                f"gc-edge depth={depth + 1} from_id={identity} {node_label(parent)}"
            )
            edges += 1
            if parent_id not in seen:
                seen.add(parent_id)
                pending[parent_id] = parent
                heapq.heappush(queue, (priority, depth + 1, parent_id))
        del referrers
    observations.append(f"gc-graph-end scans={scans} edges={edges}")
    return observations


@contextmanager
def trace_provider(mark, worker_pid, deallocation=None):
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
            helper = helper_count
            label = f"helper={helper}"

            def snapshot(event):
                mark(f"{event} {label}")

            handles = WindowsHandleTrace() if os.name == "nt" else None
            snapshot("launch-begin")
            try:
                with handles.instrument() if handles else nullcontext():
                    if deallocation is not None:
                        deallocation.sample("pre-popen", mark, helper)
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
                sample_log_lock = threading.Lock()
                sample_log_open = True

                def sample_mark(event):
                    with sample_log_lock:
                        if sample_log_open:
                            snapshot(event)

                def sample():
                    captured_windows_state = False
                    captured_gc = False
                    while not done.wait(5):
                        poll = process.poll()
                        stdout = getattr(process, "stdout_thread", None)
                        stderr = getattr(process, "stderr_thread", None)
                        stdout_alive = stdout.is_alive() if stdout else None
                        stderr_alive = stderr.is_alive() if stderr else None
                        sample_mark(
                            f"waiting poll={poll} stdout_reader_alive={stdout_alive} "
                            f"stderr_reader_alive={stderr_alive}"
                        )
                        if handles:
                            handles.flush(sample_mark)
                            if (
                                poll == 0
                                and stdout_alive
                                and stderr_alive
                                and not captured_gc
                            ):
                                captured_gc = True
                                handles.probe_stall(process, done, sample_mark)
                            if (
                                not captured_windows_state
                                and not done.is_set()
                                and (
                                    not captured_gc
                                    or (stdout is not None and stdout.is_alive())
                                    or (stderr is not None and stderr.is_alive())
                                )
                            ):
                                captured_windows_state = True
                                sample_mark("windows-snapshot-begin")
                                windows_snapshot(process.pid, worker_pid, sample_mark)

                def sample_safely():
                    try:
                        sample()
                    except BaseException as exc:
                        sample_mark(f"sampler-error type={safe_type_name(type(exc))}")

                sampler = threading.Thread(target=sample_safely, daemon=True)
                sampler.start()
                snapshot("communicate-begin")
                succeeded = False
                try:
                    result = original_communicate(*args, **kwargs)
                    succeeded = True
                    return result
                finally:
                    done.set()
                    sampler.join(timeout=25)
                    with sample_log_lock:
                        sample_log_open = False
                    if sampler.is_alive():
                        snapshot("sampler-join-timeout")
                    elif handles:
                        handles.flush(snapshot)
                    if succeeded:
                        snapshot(f"communicate-end returncode={process.returncode}")
                    else:
                        snapshot("communicate-error")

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
    deallocation = WindowsDeallocationTrace() if os.name == "nt" else None
    if deallocation is not None:
        deallocation.sample("test-entry", mark)
    try:
        with trace_provider(mark, worker_pid, deallocation):
            return (yield)
    finally:
        if deallocation is not None:
            deallocation.finish(mark)
        mark("test-end")


if pytest is not None:
    pytest_collection_modifyitems = pytest.hookimpl(wrapper=True, tryfirst=True)(
        pytest_collection_modifyitems
    )
    pytest_runtest_call = pytest.hookimpl(wrapper=True)(pytest_runtest_call)

"""Observe the Windows credential helper in CI slot 31226."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import pytest


CLOUD_TESTS = "tests/unit/io/cloud/"
CREDENTIAL_TESTS = CLOUD_TESTS + "test_credential_provider.py"
PROCESS_TESTS = {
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


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    result = yield
    if os.environ.get("POLARS_SQL_HELPER_TRACE_PREFIX") == "1":
        cloud_end = max(
            (index for index, item in enumerate(items) if item.nodeid.startswith(CLOUD_TESTS)),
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
        f"$launcherId = {launcher_pid}\n$workerId = {worker_pid}\n"
        + WINDOWS_SNAPSHOT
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


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    path, _, test = item.nodeid.partition("::")
    if not (path.endswith(CREDENTIAL_TESTS) and test.split("@", 1)[0] in PROCESS_TESTS):
        return (yield)

    from botocore.credentials import ProcessProvider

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
    helper_count = 0
    original_retrieve = ProcessProvider._retrieve_credentials_using

    def mark(event):
        elapsed = (time.monotonic_ns() - start_ns) / 1e9
        try:
            with trace_path.open("a", encoding="ascii") as out:
                out.write(f"{elapsed:.6f} {event}\n")
        except (OSError, UnicodeError):
            pass

    def retrieve(provider, credential_process):
        original_popen = provider._popen

        def popen(argv, *args, **kwargs):
            nonlocal helper_count
            if (
                len(argv) != 3
                or argv[1] != "-c"
                or os.path.normcase(argv[0]) != os.path.normcase(sys.executable)
                or not argv[2].startswith("print(open(")
            ):
                mark("helper-skipped unmatched fixture command")
                return original_popen(argv, *args, **kwargs)

            helper_count += 1
            label = f"helper={helper_count}"
            mark(f"launch-begin {label}")
            try:
                process = original_popen(argv, *args, **kwargs)
            except BaseException:
                mark(f"launch-error {label}")
                raise
            label += f" pid={process.pid}"
            mark(f"launch-end {label}")
            original_communicate = process.communicate

            def communicate(*args, **kwargs):
                del process.communicate
                done = threading.Event()

                def snapshot(event):
                    mark(f"{event} {label}")

                def sample():
                    captured_windows_state = False
                    while not done.wait(5):
                        stdout = getattr(process, "stdout_thread", None)
                        stderr = getattr(process, "stderr_thread", None)
                        snapshot(
                            f"waiting poll={process.poll()} "
                            f"stdout_reader_alive={stdout.is_alive() if stdout else None} "
                            f"stderr_reader_alive={stderr.is_alive() if stderr else None}"
                        )
                        if os.name == "nt" and not captured_windows_state:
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

            process.communicate = communicate
            return process

        with patch.object(provider, "_popen", popen):
            return original_retrieve(provider, credential_process)

    mark(f"test-begin test={test} worker_pid={worker_pid}")
    try:
        with patch.object(ProcessProvider, "_retrieve_credentials_using", retrieve):
            return (yield)
    finally:
        mark("test-end")

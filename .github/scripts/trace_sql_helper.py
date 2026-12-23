"""Trace the Windows SQL credential-process test without logging credentials."""

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import pytest


TEST_NODE = (
    "tests/unit/io/cloud/test_credential_provider.py"
    "::test_sql_statements_use_default_credential_provider"
)


def child_program(program, marker_path, start_ns):
    return f"""
import atexit as _trace_atexit, os as _trace_os, sys as _trace_sys, time as _trace_time
def _trace_mark(event):
    try:
        with open({str(marker_path)!r}, "a", encoding="ascii") as out:
            elapsed = (_trace_time.monotonic_ns() - {start_ns}) / 1e9
            out.write(f"{{elapsed:.6f}} {{event}} pid={{_trace_os.getpid()}} parent_pid={{_trace_os.getppid()}}\\n")
    except OSError:
        pass
def _trace_exit():
    try:
        _trace_sys.stdout.flush()
    except OSError:
        _trace_mark("stdout-flush-error")
    else:
        _trace_mark("stdout-flushed")
    _trace_mark("exit-hook")
_trace_atexit.register(_trace_exit)
_trace_mark("child-start")
{program}
_trace_mark("payload-returned")
"""


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    if not (item.nodeid == TEST_NODE or item.nodeid.endswith("/" + TEST_NODE)):
        return (yield)

    from botocore.credentials import ProcessProvider
    from polars import SQLContext

    directory = Path(
        os.environ.get(
            "POLARS_SQL_HELPER_TRACE_DIR",
            str(Path(tempfile.gettempdir()) / "polars-sql-helper-trace"),
        )
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    fd, name = tempfile.mkstemp(prefix=f"{worker}-", suffix=".log", dir=directory)
    os.close(fd)
    parent_path = Path(name)
    start_ns = time.monotonic_ns()
    sql_count = 0
    child_count = 0
    original_execute = SQLContext.execute
    original_retrieve = ProcessProvider._retrieve_credentials_using

    def mark(event):
        try:
            elapsed = (time.monotonic_ns() - start_ns) / 1e9
            with parent_path.open("a", encoding="ascii") as out:
                out.write(f"{elapsed:.6f} {event}\n")
        except OSError:
            pass

    def execute(ctx, *args, **kwargs):
        nonlocal sql_count
        sql_count += 1
        sql = sql_count
        mark(f"sql-begin index={sql}")
        try:
            result = original_execute(ctx, *args, **kwargs)
        except BaseException:
            mark(f"sql-error index={sql}")
            raise
        mark(f"sql-end index={sql}")
        return result

    def retrieve(provider, credential_process):
        original_popen = provider._popen

        def popen(argv, *args, **kwargs):
            nonlocal child_count
            if (
                len(argv) != 3
                or argv[1] != "-c"
                or os.path.normcase(argv[0]) != os.path.normcase(sys.executable)
                or not argv[2].startswith("print(open(")
            ):
                mark("helper-skipped unmatched fixture command")
                return original_popen(argv, *args, **kwargs)

            child_count += 1
            child = child_count
            marker_path = parent_path.with_suffix(f".child-{child}.log")
            instrumented = [*argv[:2], child_program(argv[2], marker_path, start_ns)]
            mark(f"launch-begin helper={child}")
            try:
                process = original_popen(instrumented, *args, **kwargs)
            except BaseException:
                mark(f"launch-error helper={child}")
                raise
            mark(f"launch-end helper={child} pid={process.pid}")
            original_communicate = process.communicate

            def communicate(*args, **kwargs):
                del process.communicate
                done = threading.Event()

                def sample():
                    while not done.wait(10):
                        stdout = getattr(process, "stdout_thread", None)
                        stderr = getattr(process, "stderr_thread", None)
                        mark(
                            f"waiting helper={child} pid={process.pid} "
                            f"poll={process.poll()} "
                            f"stdout_reader_alive={stdout.is_alive() if stdout else None} "
                            f"stderr_reader_alive={stderr.is_alive() if stderr else None}"
                        )

                watcher = threading.Thread(target=sample, daemon=True)
                mark(f"communicate-begin helper={child}")
                watcher.start()
                try:
                    result = original_communicate(*args, **kwargs)
                except BaseException:
                    mark(f"communicate-error helper={child}")
                    raise
                else:
                    mark(
                        f"communicate-end helper={child} returncode={process.returncode}"
                    )
                    return result
                finally:
                    done.set()
                    watcher.join(timeout=0.1)

            process.communicate = communicate
            return process

        with patch.object(provider, "_popen", popen):
            return original_retrieve(provider, credential_process)

    with (
        patch.object(SQLContext, "execute", execute),
        patch.object(ProcessProvider, "_retrieve_credentials_using", retrieve),
    ):
        return (yield)

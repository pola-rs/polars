"""Exercise the SQL test's credential helper through boto3 alone."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import boto3

from trace_sql_helper import trace_provider


MAX_TRIALS = 500
MAX_SECONDS = 120


def configure_profile(directory):
    # Match the credential_process command and JSON in _process_profile_bucket.
    credentials = directory / "credentials.json"
    credentials.write_text(
        '{"Version": 1, "AccessKeyId": "process-key", "SecretAccessKey": "x"}',
        encoding="ascii",
    )
    program = f"print(open('{credentials.as_posix()}').read())"
    config = directory / "config"
    config.write_text(
        "[profile p]\nregion = us-east-1\n"
        f'credential_process = "{sys.executable}" -c "{program}"\n',
        encoding="utf-8",
    )
    for name in list(os.environ):
        if name.startswith("AWS_"):
            del os.environ[name]
    os.environ.update(
        AWS_CONFIG_FILE=str(config),
        AWS_SHARED_CREDENTIALS_FILE=str(directory / "absent"),
        AWS_PROFILE="p",
        AWS_EC2_METADATA_DISABLED="true",
        BOTO_CONFIG=str(directory / "absent"),
    )
    return [sys.executable, "-c", program]


def get_credentials_retaining_setup_frame(session, command, mark):
    """Keep the matching pipe setup frame alive until the provider returns."""
    retained_frames = []
    get_handles_code = subprocess.Popen._get_handles.__code__
    popen_init_code = subprocess.Popen.__init__.__code__
    previous_profile = sys.getprofile()

    def capture(frame, event, result):
        if event != "return" or frame.f_code is not get_handles_code or result is None:
            return
        caller = frame.f_back
        if caller.f_code is popen_init_code and caller.f_locals["args"] == command:
            sys.setprofile(previous_profile)
            retained_frames.append(frame)
            mark("synthetic-retention-capture")

    sys.setprofile(capture)
    try:
        credentials = session.get_credentials()
        if len(retained_frames) != 1:
            mark(f"unexpected-synthetic-capture-count captures={len(retained_frames)}")
            raise RuntimeError("Expected one synthetic setup frame capture")
        return credentials
    finally:
        sys.setprofile(previous_profile)
        retained_frames.clear()


def observed_retention_probe(events):
    """Check the sampler's ordered evidence before accepting the synthetic trial."""
    expected = [
        ("waiting", {"poll=0", "stdout_reader_alive=True", "stderr_reader_alive=True"}),
        ("writer-match", {"stdout_open=True", "stderr_open=True"}),
        ("writer-post-gc", {"same_match=True", "stdout_open=True", "stderr_open=True"}),
        (
            "writer-probe-after-close",
            {"stream=stderr", "stdout_reader_alive=True", "stderr_reader_alive=False"},
        ),
        (
            "writer-probe-after-close",
            {"stream=stdout", "stdout_reader_alive=False", "stderr_reader_alive=False"},
        ),
        ("communicate-end", {"returncode=0"}),
    ]
    milestones = {name for name, _ in expected}
    errors = {"sampler-error", "sampler-join-timeout"}
    step = 0
    for event in events:
        name, *fields = event.split()
        if name in errors:
            return False
        if name == "waiting" and (step > 0 or not expected[0][1].issubset(fields)):
            continue
        if name in milestones:
            if step == len(expected):
                return False
            expected_name, required_fields = expected[step]
            if name != expected_name or not required_fields.issubset(fields):
                return False
            step += 1
    return step == len(expected)


def run(trial_limit, trace_path, retain_setup_frame=False):
    started = time.monotonic()
    attempted = completed = launches = communications = 0
    retention_events = [] if retain_setup_frame else None

    def mark(event):
        nonlocal launches, communications
        name = event.split(" ", 1)[0]
        launches += name == "launch-begin"
        communications += name == "communicate-end"
        if retention_events is not None:
            retention_events.append(event)
        with trace_path.open("a", encoding="utf-8") as out:
            out.write(f"{time.monotonic() - started:.6f} {event}\n")

    status = "error"
    mode = "synthetic-retention" if retain_setup_frame else "normal"
    try:
        mark(
            f"control-begin mode={mode} pid={os.getpid()} trial_limit={trial_limit}"
        )
        with tempfile.TemporaryDirectory(prefix="polars-boto-control-") as directory:
            command = configure_profile(Path(directory))
            with trace_provider(mark, os.getpid()):
                deadline = time.monotonic() + MAX_SECONDS
                # Leave a stuck communicate visible until the CI step times out.
                for trial in range(1, trial_limit + 1):
                    if not retain_setup_frame and time.monotonic() >= deadline:
                        status = "time-limit"
                        break
                    attempted = trial
                    mark(f"trial-begin trial={trial}")
                    session = boto3.Session()
                    if retain_setup_frame:
                        credentials = get_credentials_retaining_setup_frame(
                            session, command, mark
                        )
                    else:
                        credentials = session.get_credentials()
                    if credentials is None or credentials.access_key != "process-key":
                        mark("unexpected-credentials")
                        break
                    if launches != trial or communications != trial:
                        mark("unexpected-helper-counts")
                        break
                    if retention_events is not None and not observed_retention_probe(
                        retention_events
                    ):
                        mark("unexpected-synthetic-retention-evidence")
                        break
                    completed = trial
                    mark(f"trial-end trial={trial}")
                else:
                    status = "trial-limit"
    except Exception as error:
        status = "error"
        mark(f"control-error type={type(error).__name__}")
    finally:
        summary = (
            f"summary status={status} mode={mode} elapsed={time.monotonic() - started:.6f} "
            f"attempted={attempted} completed={completed} "
            f"expected_launches={attempted} launches={launches} "
            f"expected_communications={attempted} communications={communications}"
        )
        mark(summary)
        print(summary, flush=True)
    return int(status == "error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--trials", type=int, default=MAX_TRIALS)
    trials.add_argument(
        "--retain-setup-frame",
        action="store_true",
        help="Run one trial with synthetic retention of the subprocess setup frame.",
    )
    args = parser.parse_args()
    if not 1 <= args.trials <= MAX_TRIALS:
        parser.error(f"--trials must be between 1 and {MAX_TRIALS}")
    if args.retain_setup_frame and sys.implementation.name != "cpython":
        parser.error("--retain-setup-frame requires CPython")

    directory = Path(
        os.environ.get(
            "POLARS_SQL_HELPER_TRACE_DIR",
            str(Path(tempfile.gettempdir()) / "polars-sql-helper-trace"),
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "boto-control-retained-" if args.retain_setup_frame else "boto-control-"
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".log", dir=directory)
    os.close(fd)
    trial_limit = 1 if args.retain_setup_frame else args.trials
    return run(trial_limit, Path(name), retain_setup_frame=args.retain_setup_frame)


if __name__ == "__main__":
    sys.exit(main())

"""Exercise the SQL test's credential helper through boto3 alone."""

import argparse
import os
from pathlib import Path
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


def run(trial_limit, trace_path):
    started = time.monotonic()
    attempted = completed = launches = communications = 0

    def mark(event):
        nonlocal launches, communications
        name = event.split(" ", 1)[0]
        launches += name == "launch-begin"
        communications += name == "communicate-end"
        with trace_path.open("a", encoding="utf-8") as out:
            out.write(f"{time.monotonic() - started:.6f} {event}\n")

    status = "error"
    try:
        mark(f"control-begin pid={os.getpid()} trial_limit={trial_limit}")
        with tempfile.TemporaryDirectory(prefix="polars-boto-control-") as directory:
            configure_profile(Path(directory))
            with trace_provider(mark, os.getpid()):
                deadline = time.monotonic() + MAX_SECONDS
                # Leave a stuck communicate visible until the CI step times out.
                for trial in range(1, trial_limit + 1):
                    if time.monotonic() >= deadline:
                        status = "time-limit"
                        break
                    attempted = trial
                    mark(f"trial-begin trial={trial}")
                    credentials = boto3.Session().get_credentials()
                    if credentials is None or credentials.access_key != "process-key":
                        mark("unexpected-credentials")
                        break
                    if launches != trial or communications != trial:
                        mark("unexpected-helper-counts")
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
            f"summary status={status} elapsed={time.monotonic() - started:.6f} "
            f"attempted={attempted} completed={completed} "
            f"expected_launches={attempted} launches={launches} "
            f"expected_communications={attempted} communications={communications}"
        )
        mark(summary)
        print(summary, flush=True)
    return int(status == "error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=MAX_TRIALS)
    args = parser.parse_args()
    if not 1 <= args.trials <= MAX_TRIALS:
        parser.error(f"--trials must be between 1 and {MAX_TRIALS}")

    directory = Path(
        os.environ.get(
            "POLARS_SQL_HELPER_TRACE_DIR",
            str(Path(tempfile.gettempdir()) / "polars-sql-helper-trace"),
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="boto-control-", suffix=".log", dir=directory)
    os.close(fd)
    return run(args.trials, Path(name))


if __name__ == "__main__":
    sys.exit(main())

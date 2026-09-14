import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def process_exists(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def summary_complete(path):
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as stream:
            return "selected_full_run" in json.load(stream)
    except (OSError, json.JSONDecodeError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-summary", required=True)
    parser.add_argument("--wait-pid-file", required=True)
    parser.add_argument("--pid-file", default=None)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        raise ValueError("A command is required after the scheduler arguments")
    if args.pid_file:
        with open(args.pid_file, "w", encoding="utf-8") as stream:
            stream.write(f"{os.getpid()}\n")

    summary_path = Path(args.wait_summary)
    with open(args.wait_pid_file, "r", encoding="utf-8") as stream:
        wait_pid = int(stream.read().strip())
    print(
        f"WAIT pid={wait_pid} summary={summary_path} poll={args.poll_seconds}s",
        flush=True,
    )
    while not summary_complete(summary_path):
        if not process_exists(wait_pid):
            raise RuntimeError(
                f"Upstream process {wait_pid} exited before completing {summary_path}"
            )
        time.sleep(args.poll_seconds)

    print(f"UPSTREAM_DONE launching: {' '.join(args.command)}", flush=True)
    result = subprocess.run(args.command, env=os.environ.copy())
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

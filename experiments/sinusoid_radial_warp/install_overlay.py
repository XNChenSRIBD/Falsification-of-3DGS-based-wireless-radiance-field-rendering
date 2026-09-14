#!/usr/bin/env python3
"""Install the sinusoidal radial-warp audit into a clean WRF-GS+ checkout."""

import argparse
import filecmp
import hashlib
import shutil
import subprocess
from pathlib import Path


BASE_COMMIT = "e564f31"
HERE = Path(__file__).resolve().parent
EXPECTED_REPLACEMENTS = {
    "gaussian_renderer/__init__.py": (
        "35396240bc3c2241a57be0a8586d2ba4dd6462d6fdf0d5825862c6f34eaa3f57"
    ),
    "train_gsrf_metrics.py": (
        "dfe1f5b0c73d82e2613b850010991e6226cc2853de3bc87f0ceb8c83c09dc030"
    ),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrfgsplus-root", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit(root):
    if not (root / ".git").exists():
        return None
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def classify_overlay(root):
    states = []
    for source in sorted((HERE / "overlay").rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(HERE / "overlay")
        destination = root / relative
        if not destination.exists():
            state = "new"
        elif filecmp.cmp(source, destination, shallow=False):
            state = "already-installed"
        elif sha256(destination) == EXPECTED_REPLACEMENTS.get(relative.as_posix()):
            state = "verified-replacement"
        else:
            state = "conflict"
        states.append((relative, state))
    return states


def copy_overlay(root):
    for source in sorted((HERE / "overlay").rglob("*")):
        if not source.is_file():
            continue
        destination = root / source.relative_to(HERE / "overlay")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main():
    args = parse_args()
    root = args.wrfgsplus_root.resolve()
    if not (root / "train.py").exists() or not (root / "gaussian_renderer").exists():
        raise FileNotFoundError(f"Not a WRF-GS+ checkout: {root}")

    commit = git_commit(root)
    if commit is not None and not commit.startswith(BASE_COMMIT) and not args.force:
        raise RuntimeError(
            f"Expected WRF-GS+ {BASE_COMMIT}, found {commit[:12]}; "
            "use --force only after auditing the overlay"
        )

    states = classify_overlay(root)
    conflicts = [relative for relative, state in states if state == "conflict"]
    print(f"base={root}")
    print(f"commit={commit or 'not-a-standalone-git-checkout'}")
    for relative, state in states:
        print(f"{state}: {relative.as_posix()}")
    if conflicts and not args.force:
        raise RuntimeError(
            "Overlay conflicts with unrecognized local files; review them or use --force"
        )
    if args.check_only:
        return

    copy_overlay(root)
    print("installed=true")
    print("checkpoint weights and datasets are intentionally not copied")


if __name__ == "__main__":
    main()

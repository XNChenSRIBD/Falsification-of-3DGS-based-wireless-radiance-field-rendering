#!/usr/bin/env python3
"""Install the strict WRF-2DGS overlay into a clean WRF-GS+ checkout."""

import argparse
import filecmp
import shutil
import subprocess
from pathlib import Path


BASE_COMMIT = "e564f31"
HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrfgsplus-root", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def git_commit(root):
    if not (root / ".git").exists():
        return None
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def patch_command(patch_file, dry_run=False, reverse=False):
    executable = shutil.which("patch")
    if executable is None:
        raise RuntimeError("GNU patch is required to install the CUDA overlay")
    # --forward prevents GNU patch from silently treating an already-applied
    # patch as a request to reverse it when running non-interactively.
    command = [
        executable,
        "--batch",
        "--forward",
        "-p1",
        "-i",
        str(patch_file),
    ]
    if dry_run:
        command.insert(1, "--dry-run")
    if reverse:
        command.insert(1, "-R")
    return command


def patch_state(root, patch_file):
    forward = subprocess.run(
        patch_command(patch_file, dry_run=True),
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if forward.returncode == 0:
        return "ready"
    reverse = subprocess.run(
        patch_command(patch_file, dry_run=True, reverse=True),
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if reverse.returncode == 0:
        return "already-applied"
    return "conflict"


def overlay_conflicts(root):
    conflicts = []
    for source in sorted((HERE / "overlay").rglob("*")):
        if not source.is_file():
            continue
        destination = root / source.relative_to(HERE / "overlay")
        if destination.exists() and not filecmp.cmp(source, destination, shallow=False):
            conflicts.append(destination)
    return conflicts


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
    if not (root / "train.py").exists() or not (root / "submodules").exists():
        raise FileNotFoundError(f"Not a WRF-GS+ checkout: {root}")

    commit = git_commit(root)
    if commit is not None and not commit.startswith(BASE_COMMIT) and not args.force:
        raise RuntimeError(
            f"Expected WRF-GS+ {BASE_COMMIT}, found {commit[:12]}; use --force only after auditing the patch"
        )

    patch_file = HERE / "patches" / "direct_2d_rasterizer.patch"
    state = patch_state(root, patch_file)
    if state == "conflict":
        raise RuntimeError("CUDA patch does not apply cleanly to this WRF-GS+ tree")

    conflicts = overlay_conflicts(root)
    if conflicts and not args.force:
        formatted = "\n".join(f"  {path}" for path in conflicts)
        raise RuntimeError(f"Overlay would replace existing files:\n{formatted}\nUse --force after review.")

    print(f"base={root}")
    print(f"commit={commit or 'not-a-standalone-git-checkout'}")
    print(f"cuda_patch={state}")
    print(f"overlay_files={sum(path.is_file() for path in (HERE / 'overlay').rglob('*'))}")
    if args.check_only:
        return

    if state == "ready":
        subprocess.run(patch_command(patch_file), cwd=root, check=True)
    copy_overlay(root)
    print("installed=true")
    print("next: pip install -v ./submodules/diff-gaussian-rasterization")


if __name__ == "__main__":
    main()

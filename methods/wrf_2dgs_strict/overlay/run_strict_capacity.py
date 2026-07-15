import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-index", required=True)
    parser.add_argument("--test-index", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument(
        "--capacities", nargs="+", type=int, default=[20_000, 50_000, 100_000, 200_000]
    )
    parser.add_argument("--coarse-iterations", type=int, default=5_000)
    parser.add_argument("--full-iterations", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def run_training(args, capacity, iterations, label):
    output_dir = Path(args.output_root) / f"M{capacity:06d}" / label
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        print(f"SKIP existing {metrics_path}", flush=True)
        return metrics_path

    command = [
        sys.executable,
        str(Path(args.project_root) / "train_strict_wrf_2dgs.py"),
        "--data-root",
        args.data_root,
        "--train-index",
        args.train_index,
        "--test-index",
        args.test_index,
        "--output-dir",
        str(output_dir),
        "--gpu",
        "0",
        "--seed",
        str(args.seed),
        "--iterations",
        str(iterations),
        "--initial-gaussians",
        str(capacity),
        "--save-every",
        str(iterations),
        "--log-every",
        "50",
        "--timing-warmup",
        "20",
        "--timing-repeats",
        "100",
    ]
    print(
        f"START split={args.split_name} capacity={capacity} "
        f"iterations={iterations} output={output_dir}",
        flush=True,
    )
    result = subprocess.run(command, cwd=args.project_root, env=os.environ.copy())
    if result.returncode != 0 or not metrics_path.exists():
        raise RuntimeError(
            f"FAILED split={args.split_name} capacity={capacity} returncode={result.returncode}"
        )
    print(
        f"DONE split={args.split_name} capacity={capacity} iterations={iterations}",
        flush=True,
    )
    return metrics_path


def load_result(metrics_path, initial_capacity, stage):
    with open(metrics_path, "r", encoding="utf-8") as stream:
        metrics = json.load(stream)
    return {
        "stage": stage,
        "initial_gaussians": initial_capacity,
        "final_gaussians": metrics["num_gaussians"],
        "mse_p50": metrics["metrics"]["MSE"]["p50"],
        "mse_mean": metrics["metrics"]["MSE"]["mean"],
        "psnr_p50_db": metrics["metrics"]["PSNR_dB"]["p50"],
        "ssim_p50": metrics["metrics"]["SSIM"]["p50"],
        "ms_per_tx": metrics["timing"]["cuda_event_ms_per_tx"],
        "total_parameters": metrics["total_parameters"],
        "metrics_path": str(metrics_path),
    }


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "queue.pid", "w", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\n")
    results = []
    for capacity in args.capacities:
        metrics_path = run_training(
            args,
            capacity,
            args.coarse_iterations,
            f"seed{args.seed}_coarse{args.coarse_iterations // 1000}k",
        )
        results.append(load_result(metrics_path, capacity, "coarse"))
        with open(output_root / "capacity_summary.json", "w", encoding="utf-8") as stream:
            json.dump({"split": args.split_name, "runs": results}, stream, indent=2)

    best = min(results, key=lambda row: row["mse_p50"])
    best_capacity = best["initial_gaussians"]
    print(
        f"SELECT split={args.split_name} capacity={best_capacity} "
        f"coarse_mse_p50={best['mse_p50']:.9f}",
        flush=True,
    )
    metrics_path = run_training(
        args,
        best_capacity,
        args.full_iterations,
        f"seed{args.seed}_full{args.full_iterations // 1000}k",
    )
    full_result = load_result(metrics_path, best_capacity, "full")
    summary = {
        "split": args.split_name,
        "coarse_iterations": args.coarse_iterations,
        "full_iterations": args.full_iterations,
        "selected_initial_gaussians": best_capacity,
        "runs": results,
        "selected_full_run": full_result,
    }
    with open(output_root / "capacity_summary.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

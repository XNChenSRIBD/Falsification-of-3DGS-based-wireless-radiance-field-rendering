from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


C1_RX = (-160.00000000000003, -251.0333209967908, 1.5)
C1_TX = (-134.0, -206.0, 1.5)
C1_CENTER = (-134.0, -206.0, 1.5)


VARIANTS = [
    {
        "name": "v0_specular_depth3",
        "label": "LOS+specular, depth=3",
        "args": [
            "--no-diffuse-reflection",
            "--no-refraction",
            "--no-diffraction",
            "--no-edge-diffraction",
            "--max-depth",
            "3",
        ],
    },
    {
        "name": "v1_diffuse_refraction_depth3",
        "label": "diffuse+refraction, depth=3",
        "args": [
            "--diffuse-reflection",
            "--refraction",
            "--no-diffraction",
            "--no-edge-diffraction",
            "--max-depth",
            "3",
        ],
    },
    {
        "name": "v2_diffuse_refraction_depth6",
        "label": "diffuse+refraction, depth=6",
        "args": [
            "--diffuse-reflection",
            "--refraction",
            "--no-diffraction",
            "--no-edge-diffraction",
            "--max-depth",
            "6",
            "--max-num-paths-per-src",
            "20000",
        ],
    },
    {
        "name": "v3_full_depth6",
        "label": "diffuse+refraction+diffraction, depth=6",
        "args": [
            "--diffuse-reflection",
            "--refraction",
            "--diffraction",
            "--edge-diffraction",
            "--max-depth",
            "6",
            "--max-num-paths-per-src",
            "20000",
        ],
    },
    {
        "name": "v4_full_depth8",
        "label": "diffuse+refraction+diffraction, depth=8",
        "args": [
            "--diffuse-reflection",
            "--refraction",
            "--diffraction",
            "--edge-diffraction",
            "--max-depth",
            "8",
            "--max-num-paths-per-src",
            "30000",
        ],
    },
]


def summarize_variant(out_dir: Path, variant: dict) -> dict:
    path_summary = json.loads((out_dir / "path_summary.json").read_text(encoding="utf-8"))
    peak = path_summary.get("top_peaks", [{}])[0]
    return {
        "name": variant["name"],
        "label": variant["label"],
        "output_dir": str(out_dir),
        "num_paths_axis": int(path_summary["cir"]["num_paths_axis"]),
        "los_like_columns": int(path_summary.get("los_like_columns", -1)),
        "nlos_like_columns": int(path_summary.get("nlos_like_columns", -1)),
        "pseudospectrum_mean": float(path_summary.get("pseudospectrum_mean", float("nan"))),
        "h_ant_abs_mean": float(path_summary.get("h_ant_abs_mean", float("nan"))),
        "elapsed_s": float(path_summary.get("elapsed_s", float("nan"))),
        "peak_azimuth_deg": float(peak.get("azimuth_deg", float("nan"))),
        "peak_elevation_deg": float(peak.get("elevation_deg", float("nan"))),
        "peak_value": float(peak.get("value", float("nan"))),
    }


def save_heatmap_montage(root: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(rows), figsize=(4.0 * len(rows), 3.2), dpi=180, squeeze=False)
    for ax, row in zip(axes[0], rows):
        spectrum = np.load(Path(row["output_dir"]) / "pseudospectrum_phase.npy")
        im = ax.imshow(
            spectrum,
            origin="lower",
            aspect="auto",
            extent=[0, 360, 0, 90],
            cmap="turbo",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(
            f"{row['label']}\npaths={row['num_paths_axis']}, peak=({row['peak_azimuth_deg']:.0f},{row['peak_elevation_deg']:.0f})",
            fontsize=8,
        )
        ax.set_xlabel("Azimuth")
        ax.set_ylabel("Elevation")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01)
    fig.savefig(root / "c1_mechanism_heatmap_montage.png", bbox_inches="tight")
    plt.close(fig)


def save_hemisphere_montage(root: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.4), dpi=180, squeeze=False)
    for ax, row in zip(axes[0], rows):
        image = plt.imread(Path(row["output_dir"]) / "pseudospectrum_hemisphere.png")
        ax.imshow(image)
        ax.set_title(
            f"{row['label']}\npaths={row['num_paths_axis']}",
            fontsize=8,
        )
        ax.axis("off")
    fig.savefig(root / "c1_mechanism_hemisphere_montage.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    root = Path("outputs/candidate_regions/c1_mechanism_sweep")
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []

    for variant in VARIANTS:
        out_dir = root / variant["name"]
        cmd = [
            sys.executable,
            "smoke_pseudospectrum.py",
            "--rx-position",
            *[str(v) for v in C1_RX],
            "--tx-position",
            *[str(v) for v in C1_TX],
            "--tx-region-center",
            *[str(v) for v in C1_CENTER],
            "--output-dir",
            str(out_dir),
            *variant["args"],
        ]
        print("RUN", " ".join(cmd), flush=True)
        completed = subprocess.run(cmd)
        if completed.returncode != 0:
            failures.append({"name": variant["name"], "returncode": completed.returncode})
            continue
        rows.append(summarize_variant(out_dir, variant))

    result = {
        "c1_rx_xyz": C1_RX,
        "c1_tx_probe_xyz": C1_TX,
        "rows": rows,
        "failures": failures,
    }
    (root / "c1_mechanism_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    if rows:
        save_heatmap_montage(root, rows)
        save_hemisphere_montage(root, rows)

    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

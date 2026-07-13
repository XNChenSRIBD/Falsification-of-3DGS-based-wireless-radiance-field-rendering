from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


GROUND_KEYWORDS = (
    "ground",
    "floor",
    "road",
    "street",
    "terrain",
    "pavement",
    "sidewalk",
)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(value: Any) -> float:
    arr = np.asarray(value).reshape(-1)
    return float(arr[0]) if arr.size else float(value)


def bbox_xyz(obj: Any) -> dict[str, np.ndarray] | None:
    if hasattr(obj, "mi_mesh") and hasattr(obj.mi_mesh, "bbox"):
        bbox = obj.mi_mesh.bbox()
        return {
            "min": np.array([to_float(bbox.min[0]), to_float(bbox.min[1]), to_float(bbox.min[2])], dtype=np.float64),
            "max": np.array([to_float(bbox.max[0]), to_float(bbox.max[1]), to_float(bbox.max[2])], dtype=np.float64),
        }
    return None


def scene_bounds_xyz(scene: Any) -> dict[str, np.ndarray]:
    mins = []
    maxs = []
    for obj in getattr(scene, "objects", {}).values():
        box = bbox_xyz(obj)
        if box is None:
            continue
        mins.append(box["min"])
        maxs.append(box["max"])
    return {"min": np.min(np.stack(mins), axis=0), "max": np.max(np.stack(maxs), axis=0)}


def load_scene_unmerged(scene_name: str):
    import inspect
    import sionna.rt
    from sionna.rt import load_scene

    scene_ref = getattr(sionna.rt.scene, scene_name)
    kwargs = {}
    if "merge_shapes" in inspect.signature(load_scene).parameters:
        kwargs["merge_shapes"] = False
    return load_scene(scene_ref, **kwargs)


def collect_objects(scene: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, obj in getattr(scene, "objects", {}).items():
        box = bbox_xyz(obj)
        if box is None:
            continue
        bmin = box["min"]
        bmax = box["max"]
        span = np.maximum(bmax - bmin, 0.0)
        lower = name.lower()
        is_ground = any(key in lower for key in GROUND_KEYWORDS)
        rows.append(
            {
                "name": name,
                "min": bmin,
                "max": bmax,
                "center": 0.5 * (bmin + bmax),
                "span": span,
                "height": float(span[2]),
                "top_z": float(bmax[2]),
                "area": float(span[0] * span[1]),
                "is_ground_like": bool(is_ground),
            }
        )
    return rows


def intersects_xy(row: dict[str, Any], bounds_min: np.ndarray, bounds_max: np.ndarray) -> bool:
    bmin = row["min"]
    bmax = row["max"]
    return bool(
        bmax[0] >= bounds_min[0]
        and bmin[0] <= bounds_max[0]
        and bmax[1] >= bounds_min[1]
        and bmin[1] <= bounds_max[1]
    )


def plot_top_view(config: dict[str, Any], rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    rx = np.asarray(config["rx_position"], dtype=np.float64)
    tx = np.asarray(config["tx_position"], dtype=np.float64)
    region_center = np.asarray(config["tx_region_center"], dtype=np.float64)
    region_half = np.asarray(config["tx_region_half_extent_m"], dtype=np.float64)
    region_min = region_center - region_half
    region_max = region_center + region_half

    view_min = np.minimum.reduce([region_min[:2], rx[:2], tx[:2]]) - np.array([35.0, 35.0])
    view_max = np.maximum.reduce([region_max[:2], rx[:2], tx[:2]]) + np.array([35.0, 35.0])

    visible = [row for row in rows if intersects_xy(row, view_min, view_max)]
    building_like = [
        row
        for row in visible
        if (not row["is_ground_like"]) and row["height"] >= 2.0 and row["area"] >= 4.0
    ]
    top_z_values = np.array([row["top_z"] for row in building_like], dtype=np.float64)
    if top_z_values.size == 0:
        top_z_values = np.array([0.0, 1.0])
    z_min = float(np.percentile(top_z_values, 5))
    z_max = float(np.percentile(top_z_values, 95))
    if z_max <= z_min:
        z_max = z_min + 1.0
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=z_min, vmax=z_max)

    fig, ax = plt.subplots(figsize=(8.4, 8.2), dpi=190)
    for row in building_like:
        bmin = row["min"]
        span = row["span"]
        color = cmap(norm(row["top_z"]))
        rect = Rectangle(
            (bmin[0], bmin[1]),
            span[0],
            span[1],
            facecolor=color,
            edgecolor=(0.18, 0.18, 0.18, 0.75),
            linewidth=0.45,
            alpha=0.72,
        )
        ax.add_patch(rect)

    region_rect = Rectangle(
        (region_min[0], region_min[1]),
        2.0 * region_half[0],
        2.0 * region_half[1],
        facecolor=(1.0, 0.55, 0.0, 0.09),
        edgecolor="#ff8c00",
        linewidth=2.0,
        linestyle="--",
        label="Tx sampling window",
    )
    ax.add_patch(region_rect)

    ax.plot([rx[0], region_center[0]], [rx[1], region_center[1]], color="#444444", linewidth=1.0, linestyle=":")
    ax.plot([rx[0], tx[0]], [rx[1], tx[1]], color="#b22222", linewidth=1.0, linestyle="--", alpha=0.8)
    ax.scatter(rx[0], rx[1], marker="*", s=180, color="#1f77b4", edgecolor="white", linewidth=0.8, zorder=6, label="Fixed Rx")
    ax.scatter(tx[0], tx[1], marker="o", s=90, color="#d62728", edgecolor="white", linewidth=0.8, zorder=6, label="Smoke Tx")
    ax.scatter(region_center[0], region_center[1], marker="x", s=90, color="#ff8c00", linewidth=2.0, zorder=7, label="Tx region center")

    ax.annotate("Rx", xy=(rx[0], rx[1]), xytext=(6, 6), textcoords="offset points", fontsize=9, color="#1f77b4")
    ax.annotate("Tx", xy=(tx[0], tx[1]), xytext=(6, 6), textcoords="offset points", fontsize=9, color="#d62728")
    ax.annotate("Tx window", xy=(region_min[0], region_max[1]), xytext=(5, -15), textcoords="offset points", fontsize=9, color="#b36b00")

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Object top-z / m")

    ax.set_title("Munich local region: building footprints and current Rx/Tx setup")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_xlim(view_min[0], view_max[0])
    ax.set_ylim(view_min[1], view_max[1])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    png_path = output_dir / "region_building_footprints.png"
    pdf_path = output_dir / "region_building_footprints.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "view_min_xy": view_min.tolist(),
        "view_max_xy": view_max.tolist(),
        "tx_region_min_xyz": region_min.tolist(),
        "tx_region_max_xyz": region_max.tolist(),
        "num_visible_objects": len(visible),
        "num_visible_building_like_objects": len(building_like),
        "top_z_percentile_5": z_min,
        "top_z_percentile_95": z_max,
        "top_buildings": [
            {
                "name": row["name"],
                "center_xyz": row["center"].tolist(),
                "height_m": row["height"],
                "top_z_m": row["top_z"],
                "footprint_area_m2": row["area"],
            }
            for row in sorted(building_like, key=lambda item: item["area"], reverse=True)[:12]
        ],
    }


def render_perspective(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    import sionna.rt
    from sionna.rt import Camera, Receiver, Transmitter, load_scene

    scene_ref = getattr(sionna.rt.scene, config["scene_name"])
    scene = load_scene(scene_ref)
    if hasattr(scene, "frequency"):
        scene.frequency = float(config["frequency_hz"])

    rx_pos = np.asarray(config["rx_position"], dtype=np.float64)
    tx_pos = np.asarray(config["tx_position"], dtype=np.float64)
    center = np.asarray(config["tx_region_center"], dtype=np.float64)
    mid = 0.5 * (rx_pos + center)
    look_at = [float(mid[0]), float(mid[1]), float(max(12.0, mid[2] + 8.0))]
    camera_pos = [float(mid[0] - 70.0), float(mid[1] + 90.0), float(max(70.0, mid[2] + 70.0))]

    tx = Transmitter(name="smoke-tx", position=tx_pos.tolist(), display_radius=3)
    rx = Receiver(name="fixed-rx", position=rx_pos.tolist(), display_radius=3)
    scene.add(tx)
    scene.add(rx)
    tx.look_at(rx)
    rx.look_at(center.tolist())

    out_path = output_dir / "region_scene_render.png"
    cam = Camera(position=camera_pos, look_at=look_at)
    scene.render_to_file(camera=cam, filename=str(out_path), resolution=[1050, 760], num_samples=128)
    return {"render_file": str(out_path), "camera_position": camera_pos, "look_at": look_at}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("outputs/smoke_munich_synth_wide_offset_pair/config.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/region_visualization"))
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    config = load_config(args.config)
    scene = load_scene_unmerged(str(config["scene_name"]))
    rows = collect_objects(scene)
    bounds = scene_bounds_xyz(scene)
    summary = {
        "scene_name": config["scene_name"],
        "scene_bounds_xyz": {"min": bounds["min"].tolist(), "max": bounds["max"].tolist()},
        "num_scene_objects": len(rows),
        "top_view": plot_top_view(config, rows, output_dir),
    }
    if not args.skip_render:
        try:
            summary["perspective_render"] = render_perspective(config, output_dir)
        except Exception as exc:  # Keep top-view artifact even if path tracing render fails.
            summary["perspective_render_error"] = repr(exc)

    (output_dir / "region_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

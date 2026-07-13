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


def to_float(value: Any) -> float:
    arr = np.asarray(value).reshape(-1)
    return float(arr[0]) if arr.size else float(value)


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def load_scene_unmerged(scene_name: str):
    import inspect
    import sionna.rt
    from sionna.rt import load_scene

    scene_ref = getattr(sionna.rt.scene, scene_name)
    kwargs = {}
    if "merge_shapes" in inspect.signature(load_scene).parameters:
        kwargs["merge_shapes"] = False
    return load_scene(scene_ref, **kwargs)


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


def collect_building_boxes(scene: Any) -> list[dict[str, Any]]:
    dedup: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for name, obj in getattr(scene, "objects", {}).items():
        box = bbox_xyz(obj)
        if box is None:
            continue
        bmin = box["min"]
        bmax = box["max"]
        span = np.maximum(bmax - bmin, 0.0)
        lower = name.lower()
        if any(key in lower for key in GROUND_KEYWORDS):
            continue
        if span[2] < 2.0 or span[0] * span[1] < 8.0:
            continue
        key = tuple(np.round(np.r_[bmin[:2], bmax[:2]] * 2.0).astype(int).tolist())
        item = {
            "name": name,
            "min": bmin,
            "max": bmax,
            "center": 0.5 * (bmin + bmax),
            "span": span,
            "height": float(span[2]),
            "top_z": float(bmax[2]),
            "area": float(span[0] * span[1]),
        }
        old = dedup.get(key)
        if old is None or item["top_z"] > old["top_z"]:
            dedup[key] = item
    return list(dedup.values())


def intersects_xy(row: dict[str, Any], mn: np.ndarray, mx: np.ndarray) -> bool:
    bmin = row["min"]
    bmax = row["max"]
    return bool(bmax[0] >= mn[0] and bmin[0] <= mx[0] and bmax[1] >= mn[1] and bmin[1] <= mx[1])


def point_inside_any(points_xy: np.ndarray, boxes: list[dict[str, Any]]) -> np.ndarray:
    inside = np.zeros(points_xy.shape[0], dtype=bool)
    if points_xy.size == 0:
        return inside
    px = points_xy[:, 0]
    py = points_xy[:, 1]
    for row in boxes:
        bmin = row["min"]
        bmax = row["max"]
        inside |= (px >= bmin[0]) & (px <= bmax[0]) & (py >= bmin[1]) & (py <= bmax[1])
    return inside


def coverage_fraction(center: np.ndarray, size_xy: float, boxes: list[dict[str, Any]], n: int = 24) -> float:
    half = 0.5 * size_xy
    xs = np.linspace(center[0] - half, center[0] + half, n)
    ys = np.linspace(center[1] - half, center[1] + half, n)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return float(point_inside_any(pts, boxes).mean())


def line_cover_fraction(a: np.ndarray, b: np.ndarray, boxes: list[dict[str, Any]], n: int = 80) -> float:
    t = np.linspace(0.0, 1.0, n)
    pts = a[None, :] * (1.0 - t[:, None]) + b[None, :] * t[:, None]
    return float(point_inside_any(pts, boxes).mean())


def nearest_open_point(center: np.ndarray, window_size: float, boxes: list[dict[str, Any]]) -> np.ndarray:
    half = 0.5 * window_size
    offsets = np.linspace(-half + 4.0, half - 4.0, 13)
    candidates = []
    for dx in offsets:
        for dy in offsets:
            p = center + np.array([dx, dy])
            candidates.append(p)
    pts = np.stack(candidates, axis=0)
    inside = point_inside_any(pts, boxes)
    open_pts = pts[~inside]
    if open_pts.size == 0:
        return center.copy()
    d = np.linalg.norm(open_pts - center[None, :], axis=1)
    return open_pts[int(np.argmin(d))]


def choose_rx_point(center: np.ndarray, tx_probe: np.ndarray, boxes: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
    radii = (52.0, 65.0, 78.0)
    angles = np.deg2rad(np.arange(0, 360, 30))
    candidates = []
    for r in radii:
        for ang in angles:
            p = center + r * np.array([math.cos(float(ang)), math.sin(float(ang))])
            if point_inside_any(p[None, :], boxes)[0]:
                continue
            line_cov = line_cover_fraction(p, tx_probe, boxes)
            # Prefer a mild amount of building intersection along the link,
            # which tends to produce a mixed LOS/NLOS neighborhood.
            target = 0.08
            score = abs(line_cov - target) + 0.001 * np.linalg.norm(p - center)
            candidates.append((score, line_cov, p))
    if not candidates:
        return center + np.array([0.0, 65.0]), 0.0
    _, line_cov, point = min(candidates, key=lambda item: item[0])
    return point, float(line_cov)


def propose_candidates(
    boxes: list[dict[str, Any]],
    search_min: np.ndarray,
    search_max: np.ndarray,
    window_size: float,
    count: int,
) -> list[dict[str, Any]]:
    centers_x = np.arange(search_min[0], search_max[0] + 1e-6, 18.0)
    centers_y = np.arange(search_min[1], search_max[1] + 1e-6, 18.0)
    raw = []
    for x in centers_x:
        for y in centers_y:
            center = np.array([float(x), float(y)], dtype=np.float64)
            window_cov = coverage_fraction(center, window_size, boxes)
            if window_cov > 0.34:
                continue
            expanded_cov = coverage_fraction(center, window_size + 55.0, boxes)
            ring_cov = max(0.0, expanded_cov - window_cov)
            mn = center - 0.5 * (window_size + 45.0)
            mx = center + 0.5 * (window_size + 45.0)
            near_count = sum(1 for row in boxes if intersects_xy(row, mn, mx))
            if near_count < 3 or expanded_cov < 0.05:
                continue
            # Large value means: window is open, surroundings are structured.
            score = (1.0 - window_cov) + 0.85 * min(expanded_cov, 0.55) + 0.015 * min(near_count, 20)
            tx_probe = nearest_open_point(center, window_size, boxes)
            rx_point, line_cov = choose_rx_point(center, tx_probe, boxes)
            raw.append(
                {
                    "center_xy": center,
                    "window_coverage": window_cov,
                    "expanded_coverage": expanded_cov,
                    "ring_coverage": ring_cov,
                    "nearby_building_count": int(near_count),
                    "score": float(score),
                    "tx_probe_xy": tx_probe,
                    "rx_xy": rx_point,
                    "rx_tx_line_coverage": line_cov,
                }
            )

    raw.sort(key=lambda item: item["score"], reverse=True)
    selected: list[dict[str, Any]] = []
    for item in raw:
        if all(np.linalg.norm(item["center_xy"] - old["center_xy"]) >= 75.0 for old in selected):
            item["candidate_id"] = len(selected) + 1
            selected.append(item)
        if len(selected) >= count:
            break
    return selected


def plot_candidate(
    candidate: dict[str, Any],
    boxes: list[dict[str, Any]],
    output_dir: Path,
    window_size: float,
    ax: Any | None = None,
    compact: bool = False,
) -> Any:
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6.2, 6.0), dpi=190)
    else:
        fig = ax.figure

    center = candidate["center_xy"]
    half = 0.5 * window_size
    mn = center - np.array([half + 50.0, half + 50.0])
    mx = center + np.array([half + 50.0, half + 50.0])
    visible = [row for row in boxes if intersects_xy(row, mn, mx)]
    top_z = np.array([row["top_z"] for row in visible], dtype=np.float64)
    if top_z.size == 0:
        top_z = np.array([0.0, 1.0])
    norm = plt.Normalize(vmin=float(np.percentile(top_z, 5)), vmax=float(np.percentile(top_z, 95)) + 1e-6)
    cmap = plt.get_cmap("viridis")

    for row in visible:
        bmin = row["min"]
        span = row["span"]
        rect = Rectangle(
            (bmin[0], bmin[1]),
            span[0],
            span[1],
            facecolor=cmap(norm(row["top_z"])),
            edgecolor=(0.18, 0.18, 0.18, 0.72),
            linewidth=0.35,
            alpha=0.70,
        )
        ax.add_patch(rect)

    win = Rectangle(
        (center[0] - half, center[1] - half),
        window_size,
        window_size,
        facecolor=(1.0, 0.55, 0.0, 0.08),
        edgecolor="#ff8c00",
        linewidth=1.8,
        linestyle="--",
    )
    ax.add_patch(win)

    rx = candidate["rx_xy"]
    tx = candidate["tx_probe_xy"]
    ax.plot([rx[0], tx[0]], [rx[1], tx[1]], color="#b22222", linewidth=1.0, linestyle="--", alpha=0.80)
    ax.scatter(rx[0], rx[1], marker="*", s=140 if compact else 180, color="#1f77b4", edgecolor="white", linewidth=0.75, zorder=6)
    ax.scatter(tx[0], tx[1], marker="o", s=70 if compact else 90, color="#d62728", edgecolor="white", linewidth=0.75, zorder=6)
    ax.scatter(center[0], center[1], marker="x", s=80 if compact else 100, color="#ff8c00", linewidth=2.0, zorder=7)

    title = (
        f"C{candidate['candidate_id']}  score={candidate['score']:.2f}\n"
        f"win_cov={candidate['window_coverage']:.2f}, near_bldg={candidate['nearby_building_count']}, "
        f"line_cov={candidate['rx_tx_line_coverage']:.2f}"
    )
    ax.set_title(title, fontsize=9 if compact else 10)
    ax.set_xlim(mn[0], mx[0])
    ax.set_ylim(mn[1], mx[1])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.22)
    if compact:
        ax.tick_params(labelsize=7)
    else:
        ax.set_xlabel("x / m")
        ax.set_ylabel("y / m")
        ax.annotate("Rx", xy=rx, xytext=(5, 5), textcoords="offset points", color="#1f77b4")
        ax.annotate("Tx probe", xy=tx, xytext=(5, 5), textcoords="offset points", color="#d62728")
        ax.annotate("Tx window", xy=(center[0] - half, center[1] + half), xytext=(4, -14), textcoords="offset points", color="#b36b00")

    if own_fig:
        fig.tight_layout()
        path = output_dir / f"candidate_{candidate['candidate_id']:02d}_top_view.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return ax


def plot_montage(candidates: list[dict[str, Any]], boxes: list[dict[str, Any]], output_dir: Path, window_size: float) -> None:
    rows = 2
    cols = int(math.ceil(len(candidates) / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.2 * rows), dpi=170)
    axes_arr = np.asarray(axes).reshape(-1)
    for ax, cand in zip(axes_arr, candidates):
        plot_candidate(cand, boxes, output_dir, window_size, ax=ax, compact=True)
    for ax in axes_arr[len(candidates):]:
        ax.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#1f77b4", markeredgecolor="white", markersize=12, label="Fixed Rx"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markeredgecolor="white", markersize=9, label="Tx probe"),
        plt.Line2D([0], [0], marker="x", color="#ff8c00", markersize=10, linestyle="None", markeredgewidth=2, label="Tx window center"),
        Rectangle((0, 0), 1, 1, facecolor=(1, 0.55, 0, 0.08), edgecolor="#ff8c00", linestyle="--", label="50m x 50m Tx window"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True)
    fig.suptitle("Munich candidate regions for fixed-Rx / moving-Tx pseudospectrum dataset", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output_dir / "candidate_regions_montage.png", bbox_inches="tight")
    fig.savefig(output_dir / "candidate_regions_montage.pdf", bbox_inches="tight")
    plt.close(fig)


def serializable_candidate(item: dict[str, Any], window_size: float) -> dict[str, Any]:
    center = item["center_xy"]
    half = 0.5 * window_size
    return {
        "candidate_id": int(item["candidate_id"]),
        "score": float(item["score"]),
        "tx_window_center_xyz": [float(center[0]), float(center[1]), 1.5],
        "tx_window_min_xyz": [float(center[0] - half), float(center[1] - half), 1.5],
        "tx_window_max_xyz": [float(center[0] + half), float(center[1] + half), 1.5],
        "tx_probe_xyz": [float(item["tx_probe_xy"][0]), float(item["tx_probe_xy"][1]), 1.5],
        "suggested_rx_xyz": [float(item["rx_xy"][0]), float(item["rx_xy"][1]), 1.5],
        "window_coverage_bbox_proxy": float(item["window_coverage"]),
        "expanded_coverage_bbox_proxy": float(item["expanded_coverage"]),
        "ring_coverage_bbox_proxy": float(item["ring_coverage"]),
        "nearby_building_count": int(item["nearby_building_count"]),
        "rx_tx_line_coverage_bbox_proxy": float(item["rx_tx_line_coverage"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="munich")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/candidate_regions"))
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--window-size", type=float, default=50.0)
    parser.add_argument("--search-min", type=float, nargs=2, default=(-260.0, -260.0))
    parser.add_argument("--search-max", type=float, nargs=2, default=(260.0, 260.0))
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    scene = load_scene_unmerged(args.scene)
    bounds = scene_bounds_xyz(scene)
    boxes = collect_building_boxes(scene)
    candidates = propose_candidates(
        boxes=boxes,
        search_min=np.asarray(args.search_min, dtype=np.float64),
        search_max=np.asarray(args.search_max, dtype=np.float64),
        window_size=float(args.window_size),
        count=int(args.count),
    )
    for cand in candidates:
        plot_candidate(cand, boxes, output_dir, float(args.window_size))
    plot_montage(candidates, boxes, output_dir, float(args.window_size))

    summary = {
        "scene": args.scene,
        "scene_bounds_xyz": {"min": bounds["min"], "max": bounds["max"]},
        "method": "bbox-footprint proxy; conservative for large or concave buildings",
        "window_size_m": float(args.window_size),
        "search_min_xy": args.search_min,
        "search_max_xy": args.search_max,
        "num_building_boxes_deduped": len(boxes),
        "candidates": [serializable_candidate(cand, float(args.window_size)) for cand in candidates],
    }
    (output_dir / "candidate_regions_summary.json").write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=json_default))


if __name__ == "__main__":
    main()

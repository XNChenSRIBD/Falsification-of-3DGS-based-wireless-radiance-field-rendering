from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from smoke_pseudospectrum import (
    SmokeConfig,
    collapse_cir_to_rx_antennas,
    configure_scene,
    json_default,
    phase_pseudospectrum,
    point3_to_numpy,
    top_peaks,
)


def classify_interactions(interactions: np.ndarray) -> np.ndarray:
    """Classify each path by the strongest non-LOS interaction type it contains."""
    nonzero_sets = []
    labels = []
    for p in range(interactions.shape[-1]):
        codes = sorted(int(v) for v in np.unique(interactions[..., p]) if int(v) != 0)
        nonzero_sets.append(codes)
        if not codes:
            labels.append("los")
        elif 8 in codes:
            labels.append("diffraction")
        elif 4 in codes:
            labels.append("diffuse_or_refraction")
        elif 1 in codes:
            labels.append("specular")
        else:
            labels.append("other_" + "_".join(str(c) for c in codes))
    return np.asarray(labels, dtype=object), nonzero_sets


def summarize_class(label: str, mask: np.ndarray, ant_path: np.ndarray, normalized_positions: np.ndarray) -> dict:
    if not np.any(mask):
        return {"label": label, "count": 0}

    class_paths = ant_path[:, mask]
    per_path_power = np.mean(np.abs(class_paths) ** 2, axis=0)
    coherent = class_paths.sum(axis=-1)
    spectrum, _, _ = phase_pseudospectrum(coherent, normalized_positions, 360, 90)
    peak = top_peaks(spectrum, count=1)[0]
    return {
        "label": label,
        "count": int(mask.sum()),
        "per_path_power_mean": float(per_path_power.mean()),
        "per_path_power_median": float(np.median(per_path_power)),
        "per_path_power_max": float(per_path_power.max()),
        "coherent_rx_abs_mean": float(np.abs(coherent).mean()),
        "coherent_rx_power_mean": float(np.mean(np.abs(coherent) ** 2)),
        "peak": peak,
    }


def spectrum_l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def main() -> None:
    cfg = SmokeConfig(
        max_depth=6,
        rx_position=(-160.00000000000003, -251.0333209967908, 1.5),
        tx_position=(-134.0, -206.0, 1.5),
        tx_region_center=(-134.0, -206.0, 1.5),
        diffuse_reflection=True,
        refraction=True,
        diffraction=True,
        edge_diffraction=True,
        max_num_paths_per_src=20000,
    )
    _, scene, PathSolver = configure_scene(cfg)
    solver = PathSolver()
    paths = solver(
        scene=scene,
        max_depth=cfg.max_depth,
        los=cfg.los,
        specular_reflection=cfg.specular_reflection,
        diffuse_reflection=cfg.diffuse_reflection,
        refraction=cfg.refraction,
        diffraction=cfg.diffraction,
        edge_diffraction=cfg.edge_diffraction,
        synthetic_array=cfg.synthetic_array,
        seed=cfg.seed,
        max_num_paths_per_src=cfg.max_num_paths_per_src,
        samples_per_src=cfg.samples_per_src,
    )
    a, _ = paths.cir(num_time_steps=1, normalize_delays=False, out_type="numpy")
    arr = np.asarray(a)
    h_total, cir_info = collapse_cir_to_rx_antennas(arr)
    ant_path = arr[0, :, 0, 0, :, 0]
    interactions = np.asarray(paths.interactions)
    labels, nonzero_sets = classify_interactions(interactions)
    normalized_positions = point3_to_numpy(scene.rx_array.normalized_positions)

    rows = []
    for label in ["los", "specular", "diffuse_or_refraction", "diffraction"]:
        rows.append(summarize_class(label, labels == label, ant_path, normalized_positions))

    total_spectrum, _, _ = phase_pseudospectrum(h_total, normalized_positions, 360, 90)
    has_code8 = np.asarray([8 in codes for codes in nonzero_sets], dtype=bool)
    combo_rows = []
    combo_masks = {
        "all_without_code8": ~has_code8,
        "only_code8_paths": has_code8,
        "los_plus_specular_only": (labels == "los") | (labels == "specular"),
        "los_plus_specular_plus_diffuse_or_refraction": labels != "diffraction",
    }
    for label, mask in combo_masks.items():
        combo = summarize_class(label, mask, ant_path, normalized_positions)
        if np.any(mask):
            h_combo = ant_path[:, mask].sum(axis=-1)
            combo_spectrum, _, _ = phase_pseudospectrum(h_combo, normalized_positions, 360, 90)
            combo["spectrum_l1_to_total"] = spectrum_l1(combo_spectrum, total_spectrum)
        combo_rows.append(combo)
    output = {
        "cir_info": cir_info,
        "interaction_unique_codes": sorted(int(v) for v in np.unique(interactions)),
        "interaction_code_sets": {
            str(tuple(codes)): int(sum(tuple(x) == tuple(codes) for x in nonzero_sets))
            for codes in sorted({tuple(codes) for codes in nonzero_sets})
        },
        "total_rx_abs_mean": float(np.abs(h_total).mean()),
        "total_rx_power_mean": float(np.mean(np.abs(h_total) ** 2)),
        "total_peak": top_peaks(total_spectrum, count=1)[0],
        "classes": rows,
        "combined_groups": combo_rows,
    }
    out_path = Path("outputs/candidate_regions/c1_mechanism_sweep/c1_path_class_analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, default=json_default), encoding="utf-8")
    print(json.dumps(output, indent=2, default=json_default), flush=True)


if __name__ == "__main__":
    main()

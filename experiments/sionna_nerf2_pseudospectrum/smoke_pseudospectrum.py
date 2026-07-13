from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class SmokeConfig:
    scene_name: str = "munich"
    seed: int = 20260622
    frequency_hz: float = 28e9
    max_depth: int = 3
    rx_position: tuple[float, float, float] = (45.0, 90.0, 1.5)
    tx_position: tuple[float, float, float] = (8.5, 21.0, 27.0)
    tx_region_center: tuple[float, float, float] = (8.5, 21.0, 27.0)
    tx_region_half_extent_m: tuple[float, float, float] = (25.0, 25.0, 0.0)
    rx_rows: int = 4
    rx_cols: int = 4
    rx_spacing_lambda: float = 0.5
    tx_rows: int = 1
    tx_cols: int = 1
    tx_spacing_lambda: float = 0.5
    tx_pattern: str = "tr38901"
    rx_pattern: str = "dipole"
    tx_polarization: str = "V"
    rx_polarization: str = "V"
    azimuth_size: int = 360
    elevation_size: int = 90
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = True
    refraction: bool = True
    diffraction: bool = False
    edge_diffraction: bool = False
    synthetic_array: bool = True
    max_num_paths_per_src: int = 3000
    samples_per_src: int = 1000000


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")


def import_sionna():
    import mitsuba as mi
    import sionna
    import sionna.rt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    return mi, sionna, PathSolver, PlanarArray, Receiver, Transmitter, load_scene


def configure_scene(cfg: SmokeConfig):
    mi, sionna, PathSolver, PlanarArray, Receiver, Transmitter, load_scene = import_sionna()

    scene_ref = getattr(sionna.rt.scene, cfg.scene_name)
    scene = load_scene(scene_ref)
    scene.frequency = cfg.frequency_hz
    scene.tx_array = PlanarArray(
        num_rows=cfg.tx_rows,
        num_cols=cfg.tx_cols,
        vertical_spacing=cfg.tx_spacing_lambda,
        horizontal_spacing=cfg.tx_spacing_lambda,
        pattern=cfg.tx_pattern,
        polarization=cfg.tx_polarization,
    )
    scene.rx_array = PlanarArray(
        num_rows=cfg.rx_rows,
        num_cols=cfg.rx_cols,
        vertical_spacing=cfg.rx_spacing_lambda,
        horizontal_spacing=cfg.rx_spacing_lambda,
        pattern=cfg.rx_pattern,
        polarization=cfg.rx_polarization,
    )

    tx = Transmitter(name="tx", position=list(cfg.tx_position), display_radius=2)
    rx = Receiver(name="rx", position=list(cfg.rx_position), display_radius=2)
    scene.add(tx)
    scene.add(rx)
    tx.look_at(rx)
    rx.look_at(list(cfg.tx_region_center))
    return mi, scene, PathSolver


def point3_to_numpy(point3) -> np.ndarray:
    arr = np.stack(
        [
            np.asarray(point3.x, dtype=np.float64),
            np.asarray(point3.y, dtype=np.float64),
            np.asarray(point3.z, dtype=np.float64),
        ],
        axis=-1,
    )
    return np.reshape(arr, (-1, 3))


def collapse_cir_to_rx_antennas(a: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return one complex narrowband measurement per Rx antenna."""
    arr = np.asarray(a)
    info: dict[str, Any] = {"raw_shape": list(arr.shape), "raw_dtype": str(arr.dtype)}
    if arr.ndim != 6:
        raise ValueError(f"Expected Sionna CIR shape [rx,rx_ant,tx,tx_ant,path,time], got {arr.shape}")
    ant_path = arr[0, :, 0, 0, :, 0]
    h_ant = ant_path.sum(axis=-1)
    info["ant_path_shape"] = list(ant_path.shape)
    info["num_rx_ant"] = int(h_ant.size)
    info["num_paths_axis"] = int(ant_path.shape[-1])
    info["per_antenna_power"] = (np.abs(h_ant) ** 2).astype(np.float64)
    return h_ant.astype(np.complex128), info


def unwrap_phase_relative(h_ant: np.ndarray) -> np.ndarray:
    ref = np.angle(h_ant[0])
    return np.angle(h_ant * np.exp(-1j * ref))


def phase_pseudospectrum(
    h_ant: np.ndarray,
    normalized_positions: np.ndarray,
    azimuth_size: int,
    elevation_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NeRF2/WRF-GS style phase-scan pseudospectrum.

    Sionna's PlanarArray lies in the local y-z plane and has boresight +x.
    We therefore define the local hemispherical direction as
    u = [sin(elevation), cos(elevation)cos(azimuth), cos(elevation)sin(azimuth)].
    The array coordinate is normalized by wavelength, so the model phase is
    2*pi*dot(position, u).
    """
    az_deg = np.arange(azimuth_size, dtype=np.float64)
    el_deg = np.arange(elevation_size, dtype=np.float64)
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)

    yy = normalized_positions[:, 1] - normalized_positions[0, 1]
    zz = normalized_positions[:, 2] - normalized_positions[0, 2]
    measured_phase = unwrap_phase_relative(h_ant)

    spectrum = np.zeros((elevation_size, azimuth_size), dtype=np.float64)
    for ei, beta in enumerate(el):
        cb = math.cos(float(beta))
        y_comp = cb * np.cos(az)
        z_comp = cb * np.sin(az)
        # Shape: [num_ant, num_az]
        model_phase = 2.0 * np.pi * (yy[:, None] * y_comp[None, :] + zz[:, None] * z_comp[None, :])
        aligned = np.exp(1j * (measured_phase[:, None] - model_phase))
        spectrum[ei, :] = np.abs(aligned.mean(axis=0)) ** 2

    spectrum -= spectrum.min()
    max_val = spectrum.max()
    if max_val > 0.0:
        spectrum /= max_val
    return spectrum.astype(np.float32), az_deg.astype(np.float32), el_deg.astype(np.float32)


def top_peaks(spectrum: np.ndarray, count: int = 8, min_separation_deg: int = 5) -> list[dict[str, float]]:
    work = spectrum.copy()
    peaks: list[dict[str, float]] = []
    h, w = work.shape
    for _ in range(count):
        flat = int(np.argmax(work))
        el_idx, az_idx = np.unravel_index(flat, work.shape)
        value = float(work[el_idx, az_idx])
        if value <= 0:
            break
        peaks.append({"azimuth_deg": float(az_idx), "elevation_deg": float(el_idx), "value": value})
        for de in range(-min_separation_deg, min_separation_deg + 1):
            for da in range(-min_separation_deg, min_separation_deg + 1):
                if de * de + da * da > min_separation_deg * min_separation_deg:
                    continue
                ee = el_idx + de
                aa = (az_idx + da) % w
                if 0 <= ee < h:
                    work[ee, aa] = -1.0
    return peaks


def save_heatmap(path: Path, spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 3.2), dpi=180)
    im = ax.imshow(
        spectrum,
        origin="lower",
        aspect="auto",
        extent=[0, 360, 0, 90],
        cmap="turbo",
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_title("Rx-array phase pseudospectrum")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Normalized power")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_hemisphere(path: Path, spectrum: np.ndarray) -> None:
    az = np.deg2rad(np.arange(spectrum.shape[1], dtype=np.float64))
    el = np.deg2rad(np.arange(spectrum.shape[0], dtype=np.float64))
    az_grid, el_grid = np.meshgrid(az, el)
    radius = np.cos(el_grid)
    x = radius * np.cos(az_grid)
    y = radius * np.sin(az_grid)
    z = np.sin(el_grid)

    fig = plt.figure(figsize=(6.2, 4.4), dpi=190)
    ax = fig.add_subplot(111, projection="3d")
    colors = plt.get_cmap("turbo")(np.clip(spectrum, 0.0, 1.0))
    ax.plot_surface(x, y, z, facecolors=colors, rstride=2, cstride=2, linewidth=0, antialiased=False, shade=False)
    ax.plot(np.cos(az), np.sin(az), np.zeros_like(az), color="0.20", linewidth=0.8)
    ax.view_init(elev=22, azim=-56)
    ax.set_box_aspect((1.0, 1.0, 0.42))
    ax.set_axis_off()
    ax.text(0.78, -0.56, 0.02, "Azimuth", fontsize=9)
    ax.text(-0.86, -0.58, 0.34, "Elevation", fontsize=9)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def summarize_paths(paths, cir_info: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"cir": cir_info}
    for name in ["tau", "valid", "interactions", "objects", "vertices", "theta_t", "phi_t", "theta_r", "phi_r"]:
        if not hasattr(paths, name):
            continue
        value = np.asarray(getattr(paths, name))
        item: dict[str, Any] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if name in {"tau", "theta_r", "phi_r"}:
            finite = value[np.isfinite(value)]
            if finite.size:
                item["min"] = float(finite.min())
                item["max"] = float(finite.max())
        if name == "valid":
            item["valid_count"] = int(np.asarray(value, dtype=bool).sum())
        if name == "interactions":
            item["unique"] = np.unique(value).astype(np.int64).tolist()
            arr = value
            # Heuristic for one Rx/Tx: collapse all non-depth singleton dimensions.
            if arr.ndim >= 2:
                flat = arr.reshape(arr.shape[0], -1)
                no_interaction = np.all(flat == 0, axis=0)
                summary["los_like_columns"] = int(no_interaction.sum())
                summary["nlos_like_columns"] = int((~no_interaction).sum())
        summary[name] = item
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smoke_munich_one_pair"))
    parser.add_argument("--rx-position", type=float, nargs=3, default=None)
    parser.add_argument("--tx-position", type=float, nargs=3, default=None)
    parser.add_argument("--tx-region-center", type=float, nargs=3, default=None)
    parser.add_argument("--diffuse-reflection", dest="diffuse_reflection", action="store_true")
    parser.add_argument("--no-diffuse-reflection", dest="diffuse_reflection", action="store_false")
    parser.set_defaults(diffuse_reflection=None)
    parser.add_argument("--refraction", dest="refraction", action="store_true")
    parser.add_argument("--no-refraction", dest="refraction", action="store_false")
    parser.set_defaults(refraction=None)
    parser.add_argument("--diffraction", dest="diffraction", action="store_true")
    parser.add_argument("--no-diffraction", dest="diffraction", action="store_false")
    parser.set_defaults(diffraction=None)
    parser.add_argument("--edge-diffraction", dest="edge_diffraction", action="store_true")
    parser.add_argument("--no-edge-diffraction", dest="edge_diffraction", action="store_false")
    parser.set_defaults(edge_diffraction=None)
    parser.add_argument("--synthetic-array", dest="synthetic_array", action="store_true")
    parser.add_argument("--physical-array", dest="synthetic_array", action="store_false")
    parser.set_defaults(synthetic_array=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--max-num-paths-per-src", type=int, default=None)
    parser.add_argument("--samples-per-src", type=int, default=None)
    args = parser.parse_args()

    start = time.time()
    cfg = SmokeConfig()
    if args.rx_position is not None:
        cfg.rx_position = tuple(float(v) for v in args.rx_position)
    if args.tx_position is not None:
        cfg.tx_position = tuple(float(v) for v in args.tx_position)
    if args.tx_region_center is not None:
        cfg.tx_region_center = tuple(float(v) for v in args.tx_region_center)
    if args.diffuse_reflection is not None:
        cfg.diffuse_reflection = bool(args.diffuse_reflection)
    if args.refraction is not None:
        cfg.refraction = bool(args.refraction)
    if args.diffraction is not None:
        cfg.diffraction = bool(args.diffraction)
    if args.edge_diffraction is not None:
        cfg.edge_diffraction = bool(args.edge_diffraction)
    if args.synthetic_array is not None:
        cfg.synthetic_array = bool(args.synthetic_array)
    if args.max_depth is not None:
        cfg.max_depth = int(args.max_depth)
    if args.max_num_paths_per_src is not None:
        cfg.max_num_paths_per_src = int(args.max_num_paths_per_src)
    if args.samples_per_src is not None:
        cfg.samples_per_src = int(args.samples_per_src)
    out_dir = ensure_dir(args.output_dir)
    save_json(out_dir / "config.json", asdict(cfg))

    mi, scene, PathSolver = configure_scene(cfg)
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

    a, tau = paths.cir(num_time_steps=1, normalize_delays=False, out_type="numpy")
    h_ant, cir_info = collapse_cir_to_rx_antennas(np.asarray(a))
    normalized_positions = point3_to_numpy(scene.rx_array.normalized_positions)
    if normalized_positions.shape[0] != h_ant.size:
        raise RuntimeError(
            f"Array position count {normalized_positions.shape[0]} does not match measurement count {h_ant.size}"
        )

    spectrum, az_deg, el_deg = phase_pseudospectrum(
        h_ant,
        normalized_positions,
        azimuth_size=cfg.azimuth_size,
        elevation_size=cfg.elevation_size,
    )

    np.save(out_dir / "array_measurement.npy", h_ant)
    np.save(out_dir / "rx_array_normalized_positions.npy", normalized_positions.astype(np.float32))
    np.save(out_dir / "pseudospectrum_phase.npy", spectrum)
    np.save(out_dir / "azimuth_deg.npy", az_deg)
    np.save(out_dir / "elevation_deg.npy", el_deg)
    save_heatmap(out_dir / "pseudospectrum_heatmap.png", spectrum)
    save_hemisphere(out_dir / "pseudospectrum_hemisphere.png", spectrum)

    path_summary = summarize_paths(paths, cir_info)
    path_summary.update(
        {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "mitsuba_variant": mi.variant(),
            "tau_shape_from_cir": list(np.asarray(tau).shape),
            "h_ant_abs_min": float(np.abs(h_ant).min()),
            "h_ant_abs_max": float(np.abs(h_ant).max()),
            "h_ant_abs_mean": float(np.abs(h_ant).mean()),
            "pseudospectrum_shape": list(spectrum.shape),
            "pseudospectrum_min": float(spectrum.min()),
            "pseudospectrum_max": float(spectrum.max()),
            "pseudospectrum_mean": float(spectrum.mean()),
            "top_peaks": top_peaks(spectrum, count=8),
            "elapsed_s": float(time.time() - start),
        }
    )
    save_json(out_dir / "path_summary.json", path_summary)

    print(json.dumps(path_summary, indent=2, default=json_default))
    print(f"outputs={out_dir.resolve()}")


if __name__ == "__main__":
    main()

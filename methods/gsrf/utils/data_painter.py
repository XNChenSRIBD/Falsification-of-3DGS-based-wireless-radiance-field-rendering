

from io import BytesIO
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import skimage

try:
    from PIL import Image, ImageChops
except ImportError:
    Image = None
    ImageChops = None

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.models._utils")


# ---- polar plot visualization ----
title_size = 30
metric_size = 18
font_prop_title = fm.FontProperties(size=title_size)
font_prop_metric = fm.FontProperties(size=metric_size)
cmap_temt = "jet"
shading_mode = "gouraud"


def _make_hemisphere_axis_font(size=12):
    font_path = os.environ.get("GSRF_HEMISPHERE_FONT")
    if font_path and os.path.exists(font_path):
        return fm.FontProperties(fname=font_path, size=size)

    try:
        fm.findfont("Times New Roman", fallback_to_default=False)
        return fm.FontProperties(family="Times New Roman", size=size)
    except ValueError:
        return fm.FontProperties(family="DejaVu Serif", size=size)


font_prop_hemisphere_axis = _make_hemisphere_axis_font(size=12)


# plot GT vs predicted spectrum in polar coordinates
def paint_spectrum(gt_spectrum, pred_spectrum, save_path=None):
    H, W = gt_spectrum.shape

    psnr_val = skimage.metrics.peak_signal_noise_ratio(gt_spectrum, pred_spectrum, data_range=1.0)
    ssim_val = skimage.metrics.structural_similarity(gt_spectrum, pred_spectrum, data_range=1.0)

    if shading_mode == "gouraud":
        r = np.linspace(0, 1, H)
        theta = np.linspace(0, 2.0 * np.pi, W)
    else:
        r = np.linspace(0, 1, H + 1)
        theta = np.linspace(0, 2.0 * np.pi, W + 1)

    r, theta = np.meshgrid(r, theta)

    title_color = 'black'

    fig, axs = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(6.4 * 2, 5.6))

    gt_data = np.flipud(gt_spectrum).T
    pred_data = np.flipud(pred_spectrum).T

    axs[0].grid(False)
    axs[0].pcolormesh(theta, r, gt_data, cmap=cmap_temt, shading=shading_mode)
    axs[0].axis('off')

    axs[1].grid(False)
    axs[1].pcolormesh(theta, r, pred_data, cmap=cmap_temt, shading=shading_mode)
    axs[1].axis('off')

    axs[0].text(0.5, -0.10, "GT", transform=axs[0].transAxes, ha='center', va='top',
                fontproperties=font_prop_title, color=title_color)

    axs[1].text(0.5, -0.10, "Synthesized", transform=axs[1].transAxes, ha='center', va='top',
                fontproperties=font_prop_title, color=title_color)

    axs[1].text(0.5, -0.20, f"PSNR: {psnr_val:.2f} dB  |  SSIM: {ssim_val:.4f}",
                transform=axs[1].transAxes, ha='center', va='top',
                fontproperties=font_prop_metric, color='dimgray')

    plt.tight_layout()

    plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=False)

    plt.close()


def _normalize_for_colormap(data, vmin=None, vmax=None):
    values = np.asarray(data, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    if vmin is None:
        vmin = float(np.min(values))
    if vmax is None:
        vmax = float(np.max(values))

    if vmax <= vmin:
        return np.zeros_like(values, dtype=np.float32)

    return np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)


def _save_trimmed_png(fig, save_path, dpi=300, pad_px=8):
    if Image is None or ImageChops is None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
        return

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.0)
    buffer.seek(0)

    image = Image.open(buffer).convert("RGB")
    bg = Image.new("RGB", image.size, "white")
    bbox = ImageChops.difference(image, bg).getbbox()
    if bbox is None:
        image.save(save_path)
        return

    left = max(bbox[0] - pad_px, 0)
    upper = max(bbox[1] - pad_px, 0)
    right = min(bbox[2] + pad_px, image.size[0])
    lower = min(bbox[3] + pad_px, image.size[1])
    image.crop((left, upper, right, lower)).save(save_path)


def paint_hemisphere_spectrum(spectrum,
                              save_path=None,
                              cmap=cmap_temt,
                              flip_elevation=True,
                              elev_max_degrees=90.0,
                              view_elev=24,
                              view_azim=-55):
    """Render an azimuth-elevation spectrum as a colored hemisphere."""
    spectrum = np.asarray(spectrum, dtype=np.float32)
    if spectrum.ndim != 2:
        raise ValueError(f"Expected a 2D spectrum, got shape {spectrum.shape}")

    H, W = spectrum.shape
    plot_data = np.flipud(spectrum) if flip_elevation else spectrum
    plot_data = np.concatenate([plot_data, plot_data[:, :1]], axis=1)

    azimuth = np.linspace(0.0, 2.0 * np.pi, W + 1)
    elevation = np.linspace(0.0, np.deg2rad(elev_max_degrees), H)
    az_grid, el_grid = np.meshgrid(azimuth, elevation)

    radius_xy = np.cos(el_grid)
    x = radius_xy * np.cos(az_grid)
    y = radius_xy * np.sin(az_grid)
    z = np.sin(el_grid)

    color_values = _normalize_for_colormap(plot_data)
    facecolors = plt.get_cmap(cmap)(color_values)
    facecolors[..., -1] = 0.92

    fig = plt.figure(figsize=(5.4, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot_surface(x, y, z,
                    facecolors=facecolors,
                    rstride=1,
                    cstride=1,
                    linewidth=0,
                    antialiased=True,
                    shade=False)

    outline_t = np.linspace(0.0, 2.0 * np.pi, 241)
    ax.plot(np.cos(outline_t), np.sin(outline_t), np.zeros_like(outline_t),
            color="black", linewidth=0.8, alpha=0.45)

    az_arc = np.linspace(np.deg2rad(-35), np.deg2rad(55), 64)
    az_r = 1.11
    ax.plot(az_r * np.cos(az_arc), az_r * np.sin(az_arc), np.zeros_like(az_arc),
            color="black", linewidth=1.2)
    az_end = az_arc[-1]
    ax.quiver(az_r * np.cos(az_end), az_r * np.sin(az_end), 0.0,
              -np.sin(az_end), np.cos(az_end), 0.0,
              length=0.11, normalize=True, color="black", linewidth=1.1,
              arrow_length_ratio=0.45)
    ax.text(0.70, 0.86, 0.03, "Azimuth",
            fontproperties=font_prop_hemisphere_axis, color="black")

    el_arc = np.linspace(np.deg2rad(3), np.deg2rad(72), 64)
    el_az = np.deg2rad(-150)
    el_r = 1.24
    el_x = el_r * np.cos(el_arc) * np.cos(el_az)
    el_y = el_r * np.cos(el_arc) * np.sin(el_az)
    el_z = el_r * np.sin(el_arc)
    ax.plot(el_x, el_y, el_z, color="black", linewidth=1.2)
    el_end = el_arc[-1]
    ax.quiver(el_r * np.cos(el_end) * np.cos(el_az),
              el_r * np.cos(el_end) * np.sin(el_az),
              el_r * np.sin(el_end),
              -np.sin(el_end) * np.cos(el_az),
              -np.sin(el_end) * np.sin(el_az),
              np.cos(el_end),
              length=0.11, normalize=True, color="black", linewidth=1.1,
              arrow_length_ratio=0.45)
    el_label_angle = np.deg2rad(42)
    el_label_r = 1.30
    ax.text(el_label_r * np.cos(el_label_angle) * np.cos(el_az),
            el_label_r * np.cos(el_label_angle) * np.sin(el_az),
            el_label_r * np.sin(el_label_angle),
            "Elevation",
            fontproperties=font_prop_hemisphere_axis, color="black",
            ha="right", va="center")

    ax.view_init(elev=view_elev, azim=view_azim)
    ax.set_xlim(-1.28, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_zlim(-0.06, 1.16)
    ax.set_box_aspect((1.0, 1.0, 0.46))
    ax.set_axis_off()
    ax.set_position([0.0, 0.0, 1.0, 1.0])

    if save_path is not None:
        _save_trimmed_png(fig, save_path, dpi=300, pad_px=8)
    plt.close()


# ---- metric plots (bar, CDF, histogram) ----

def plot_metric_bar(values, metric_name, save_path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(values)), values, color='steelblue', alpha=0.8, width=1.0)
    mean_val = np.mean(values)
    ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.4f}')
    ax.set_xlabel('Test Sample Index', fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f'{metric_name} per Test Sample (N={len(values)})', fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_metric_cdf(values, metric_name, save_path):
    sorted_vals = np.sort(values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sorted_vals, cdf, color='steelblue', linewidth=2)
    median_val = np.median(values)
    ax.axvline(x=median_val, color='red', linestyle='--', linewidth=1.5, label=f'Median: {median_val:.4f}')
    ax.set_xlabel(metric_name, fontsize=12)
    ax.set_ylabel('CDF', fontsize=12)
    ax.set_title(f'CDF of {metric_name} (N={len(values)})', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_metric_histogram(values, metric_name, save_path, bins=50):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(values, bins=bins, color='steelblue', alpha=0.8)
    ax.axvline(np.mean(values), color='red', linestyle='--',
               label=f'Mean: {np.mean(values):.2f}')
    ax.set_xlabel(metric_name); ax.set_ylabel('Count')
    ax.set_title(f'{metric_name} Distribution (N={len(values)})'); ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200); plt.close()

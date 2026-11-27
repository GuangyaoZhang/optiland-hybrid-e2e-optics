"""Publication-grade figure suite for End-to-End Hybrid Refractive-Diffractive Computational Imaging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from hybrid_e2e_optics.dataset import compute_psnr, compute_ssim
from hybrid_e2e_optics.trainer import RegimeResult

REGIME_COLORS = {
    "pure_refractive": "#d62728",
    "hybrid_optical_only": "#ff7f0e",
    "fixed_lens_neural": "#9467bd",
    "e2e_wiener": "#1f77b4",
    "e2e_hybrid_neural": "#2ca02c",
}

REGIME_LABELS = {
    "pure_refractive": "Pure Refractive (Raw)",
    "hybrid_optical_only": "Hybrid Optical-Only (Raw)",
    "fixed_lens_neural": "Fixed Hybrid + Neural",
    "e2e_wiener": "E2E Hybrid + Wiener",
    "e2e_hybrid_neural": "E2E Hybrid + Wiener-UNet",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10,
            "legend.fontsize": 8.4,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_hybrid_system_and_phase(
    res_refr: RegimeResult,
    res_opt_only: RegimeResult,
    res_e2e: RegimeResult,
    out_path: Path,
) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))

    # Panel 1: 2D optical layout of the thick glass + Diffractive Phase hybrid singlet
    ax0 = axes[0]
    cam = res_e2e.camera
    mid_d = cam.cfg.depths_m[len(cam.cfg.depths_m) // 2]
    cam.sync_optic(depth_m=mid_d)
    wl_colors = ["#d62728", "#2ca02c", "#1f77b4"]
    with torch.no_grad():
        for w_i, wl in enumerate(cam.cfg.wavelengths_um):
            cam.optic.surfaces.store_data = True
            cam.optic.trace(Hx=0.0, Hy=0.0, wavelength=wl, num_rays=5, distribution="line_y")
            zs = cam.optic.surfaces.z.detach().cpu().numpy()[1:]
            ys = cam.optic.surfaces.y.detach().cpu().numpy()[1:]
            for r_i in range(ys.shape[1]):
                ax0.plot(zs[:, r_i], ys[:, r_i], color=wl_colors[w_i], lw=0.95, alpha=0.75)

    p = cam.physical_params()
    r1 = float(1.0 / p["c1"].detach().item())
    r2 = float(1.0 / p["c2"].detach().item())
    t_glass = cam.cfg.init_thickness_mm
    bfd = float(p["bfd"].detach().item())
    r_semi = cam.cfg.epd_mm * 0.55
    y_pts = np.linspace(-r_semi, r_semi, 80)

    def sag(y_arr, R):
        c = 1.0 / R
        return (c * y_arr**2) / (1.0 + np.sqrt(np.maximum(1.0 - (c * y_arr) ** 2, 1e-6)))

    z_s1 = sag(y_pts, r1)
    z_s2 = t_glass + sag(y_pts, r2)
    ax0.fill(np.concatenate([z_s1, z_s2[::-1]]), np.concatenate([y_pts, y_pts[::-1]]), color="#a6cee3", alpha=0.45, label=f"{cam.cfg.material} Thick Lens")
    ax0.plot(z_s1, y_pts, color="#111111", lw=1.6)
    ax0.plot(z_s2, y_pts, color="#111111", lw=1.6)
    ax0.plot([t_glass + 0.05, t_glass + 0.05], [-r_semi, r_semi], color="#ff7f0e", lw=2.6, ls="--", label="Diffractive Phase Sheet")
    ax0.plot([t_glass + 0.05 + bfd, t_glass + 0.05 + bfd], [-r_semi * 0.85, r_semi * 0.85], color="#000000", lw=2.5, label="CMOS Sensor")
    efl_val = res_e2e.eval_metrics["optics_summary"]["efl_mm"]
    fno_val = efl_val / cam.cfg.epd_mm
    ax0.set_title(
        f"Hybrid Refractive–Diffractive Camera\n(EFL={efl_val:.1f} mm, F/{fno_val:.1f})",
        fontweight="bold",
    )
    ax0.set_xlabel("Axial z (mm)")
    ax0.set_ylabel("Height y (mm)")
    ax0.legend(loc="lower center", fontsize=7.8, framealpha=0.9)

    # Panel 2: Learned wrapped 2pi diffractive phase profile (E2E Hybrid + Neural)
    ax1 = axes[1]
    R = cam.cfg.norm_radius_mm
    lin = np.linspace(-R, R, 161)
    xx, yy = np.meshgrid(lin, lin, indexing="xy")
    mask = (xx**2 + yy**2) <= (cam.cfg.epd_mm * 0.5) ** 2
    with torch.no_grad():
        prof = cam.optic.surfaces[3].interaction_model.phase_profile
        phi = prof.get_phase(
            torch.tensor(xx, dtype=torch.float64), torch.tensor(yy, dtype=torch.float64)
        ).cpu().numpy()
    phi_wrapped = np.where(mask, np.mod(phi, 2.0 * np.pi), np.nan)
    im = ax1.imshow(phi_wrapped, origin="lower", extent=[-R, R, -R, R], cmap="twilight", vmin=0, vmax=2 * np.pi)
    ax1.set_title("Learned E2E Diffractive Phase\n(Wrapped mod 2π, Radial + Cubic EDoF)", fontweight="bold")
    ax1.set_xlabel("Pupil x (mm)")
    ax1.set_ylabel("Pupil y (mm)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Phase (rad)")

    # Panel 3: Longitudinal Chromatic Focal Shift & Depth RMS comparison
    ax2 = axes[2]
    depths = np.array(res_e2e.eval_metrics["depths_m"], dtype=np.float64)
    x_idx = np.arange(len(depths))
    for key, res in [
        ("pure_refractive", res_refr),
        ("hybrid_optical_only", res_opt_only),
        ("e2e_hybrid_neural", res_e2e),
    ]:
        rms_d = res.eval_metrics["per_depth_rgb_rms_um"]
        cfs = res.eval_metrics["chromatic_focal_shift_mm"]
        ax2.plot(
            x_idx,
            rms_d,
            "-o",
            lw=2.1,
            ms=6,
            color=REGIME_COLORS[key],
            label=f"{REGIME_LABELS[key]}\n(R–B Chrom. Shift = {cfs:.3f} mm)",
        )
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{d:g} m" for d in depths])
    ax2.set_title("Polychromatic Spot RMS vs. Depth\n& Chromatic Focal Shift", fontweight="bold")
    ax2.set_xlabel("Object Distance (m)")
    ax2.set_ylabel("Mean RGB Geometric RMS Spot (µm)")
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_depth_psf_and_mtf_grid(
    results: dict[str, RegimeResult],
    out_path: Path,
) -> None:
    _style()
    show_regimes = ["pure_refractive", "hybrid_optical_only", "e2e_hybrid_neural"]
    depths = results["e2e_hybrid_neural"].eval_metrics["depths_m"]
    n_d = len(depths)

    fig = plt.figure(figsize=(16.0, 8.2))
    gs_left = fig.add_gridspec(3, n_d, left=0.05, right=0.67, top=0.90, bottom=0.06, hspace=0.24, wspace=0.12)
    gs_right = fig.add_gridspec(1, 1, left=0.75, right=0.98, top=0.88, bottom=0.09)

    for row, rname in enumerate(show_regimes):
        psfs = results[rname].eval_psfs_np  # (D, 3, K, K)
        assert psfs is not None
        for col in range(n_d):
            ax = fig.add_subplot(gs_left[row, col])
            rgb = np.transpose(psfs[col], (1, 2, 0))
            # Gamma-stretched RGB visualization so chromatic fringes & cubic tails are clearly visible
            rgb_norm = rgb / max(float(np.max(rgb)), 1e-12)
            rgb_vis = np.power(np.clip(rgb_norm, 0.0, 1.0), 0.45)
            ax.imshow(rgb_vis, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"d = {depths[col]:g} m", fontweight="bold", fontsize=10)
            if col == 0:
                ax.set_ylabel(REGIME_LABELS[rname].replace(" (", "\n("), fontweight="bold", fontsize=8.8)

    # Right panel: Mid-frequency MTF vs. Depth with clean horizontal separation from PSF tiles
    ax_mtf = fig.add_subplot(gs_right[0, 0])
    x_idx = np.arange(n_d)
    for rname in ["pure_refractive", "hybrid_optical_only", "e2e_wiener", "e2e_hybrid_neural"]:
        m = results[rname].eval_metrics
        ax_mtf.plot(
            x_idx,
            m["mtf_midfreq_per_depth"],
            "-o",
            lw=2.2,
            ms=6.5,
            color=REGIME_COLORS[rname],
            label=f"{REGIME_LABELS[rname]}\n(CosSim={m['psf_depth_cosine_sim']:.3f})",
        )
    ax_mtf.set_xticks(x_idx)
    ax_mtf.set_xticklabels([f"{d:g}m" for d in depths])
    ax_mtf.set_xlabel("Object Distance")
    ax_mtf.set_ylabel("Mid-Frequency Optical MTF (Mean RGB)")
    diopter_span = (1.0 / depths[0]) - (1.0 / depths[-1])
    ax_mtf.set_title(f"Depth-Invariance & MTF Floor\nAcross {diopter_span:.1f}-Diopter Focus Range", fontweight="bold")
    ax_mtf.set_ylim(0.0, 1.0)
    ax_mtf.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "Polychromatic RGB Point Spread Functions (γ = 0.45) and Optical MTF Stability Across Object Depths",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_psnr_ssim_across_depths(
    results: dict[str, RegimeResult],
    out_path: Path,
) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    order = ["pure_refractive", "hybrid_optical_only", "fixed_lens_neural", "e2e_wiener", "e2e_hybrid_neural"]
    depths = results["e2e_hybrid_neural"].eval_metrics["depths_m"]
    x_idx = np.arange(len(depths))

    # Panel 1: PSNR across depths
    ax0 = axes[0]
    for r in order:
        m = results[r].eval_metrics
        ax0.plot(
            x_idx,
            m["per_depth_psnr_db"],
            "-o",
            lw=2.2,
            ms=6,
            color=REGIME_COLORS[r],
            label=f"{REGIME_LABELS[r]} ({m['mean_psnr_db']:.1f} dB)",
        )
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels([f"{d:g} m" for d in depths])
    ax0.set_xlabel("Object Distance (m)")
    ax0.set_ylabel("Held-Out PSNR (dB)")
    ax0.set_title("Reconstruction PSNR Across Depths", fontweight="bold")
    ax0.legend(loc="lower right", fontsize=7.7, framealpha=0.92)

    # Panel 2: SSIM across depths
    ax1 = axes[1]
    for r in order:
        m = results[r].eval_metrics
        ax1.plot(
            x_idx,
            m["per_depth_ssim"],
            "-s",
            lw=2.2,
            ms=5.8,
            color=REGIME_COLORS[r],
            label=f"{REGIME_LABELS[r]} ({m['mean_ssim']:.3f})",
        )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{d:g} m" for d in depths])
    ax1.set_xlabel("Object Distance (m)")
    ax1.set_ylabel("Held-Out SSIM")
    ax1.set_title("Reconstruction SSIM Across Depths", fontweight="bold")
    ax1.set_ylim(0.25, 1.02)
    ax1.legend(loc="lower right", fontsize=7.7, framealpha=0.92)

    # Panel 3: Summary bar chart (Mean PSNR vs Worst-Depth Min PSNR)
    ax2 = axes[2]
    bx = np.arange(len(order))
    w = 0.36
    means = [results[r].eval_metrics["mean_psnr_db"] for r in order]
    mins = [results[r].eval_metrics["min_psnr_db"] for r in order]
    ax2.bar(bx - w / 2, means, width=w, color="#1f77b4", alpha=0.9, label="Mean PSNR (5 Depths)")
    ax2.bar(bx + w / 2, mins, width=w, color="#2ca02c", alpha=0.9, label="Worst-Depth Min PSNR")
    for xi, vm, vn in zip(bx, means, mins, strict=True):
        ax2.text(xi - w / 2, vm + 0.35, f"{vm:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(xi + w / 2, vn + 0.35, f"{vn:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(["Pure\nRefr.", "Hybrid\nOpt.", "Fixed+\nNeural", "E2E\nWiener", "E2E\nNeural"], fontsize=8.4)
    ax2.set_ylabel("Held-Out PSNR (dB)")
    ax2.set_title("Mean vs. Worst-Depth EDoF Performance", fontweight="bold")
    ax2.set_ylim(0, max(means) * 1.24)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_visual_reconstructions(
    results: dict[str, RegimeResult],
    charts: dict[str, torch.Tensor],
    out_path: Path,
    seed: int = 2026,
) -> None:
    """Visual grid: 3 optical charts at Near (0.4m), Mid (1.1m), Far (10m) across 5 regimes."""
    _style()
    # Row 0: Siemens Star @ Near (0.40 m, idx 0)
    # Row 1: USAF-1951 Bars @ Mid (1.10 m, idx 2)
    # Row 2: Chromatic Scene @ Far (10.0 m, idx 4)
    depths = results["e2e_hybrid_neural"].eval_metrics["depths_m"]
    d_near, d_mid, d_far = depths[0], depths[len(depths) // 2], depths[-1]
    row_specs = [
        (f"Siemens Star\n(Near: {d_near:.2f} m)", charts["siemens_star"], 0),
        (f"USAF-1951 Bars\n(Mid: {d_mid:.2f} m)", charts["usaf_bars"], len(depths) // 2),
        (f"Chromatic Scene\n(Far: {d_far:.1f} m)", charts["chromatic_scene"], len(depths) - 1),
    ]
    cols = [
        ("Ground Truth", None),
        ("Pure Refractive", "pure_refractive"),
        ("Fixed + Neural", "fixed_lens_neural"),
        ("E2E Wiener", "e2e_wiener"),
        ("E2E Hybrid-Neural", "e2e_hybrid_neural"),
    ]

    fig, axes = plt.subplots(len(row_specs), len(cols), figsize=(15.5, 9.4))

    for r_i, (r_label, clean, d_idx) in enumerate(row_specs):
        for c_i, (c_title, r_key) in enumerate(cols):
            ax = axes[r_i, c_i]
            if r_key is None:
                img_np = np.transpose(clean[0].cpu().numpy(), (1, 2, 0))
                ax.imshow(np.clip(img_np, 0.0, 1.0))
                if r_i == 0:
                    ax.set_title(c_title, fontweight="bold", fontsize=10.2)
                ax.set_ylabel(r_label, fontweight="bold", fontsize=9.5)
            else:
                res = results[r_key]
                assert res.eval_psfs_np is not None
                with torch.no_grad():
                    psfs_t = torch.from_numpy(res.eval_psfs_np)
                    ref_psf = psfs_t.mean(dim=0)
                    gen = torch.Generator().manual_seed(seed + r_i * 13)
                    sensor = res.camera.render_sensor_image(clean, psfs_t[d_idx], add_noise=True, generator=gen)
                    recon = sensor if res.decoder is None else res.decoder(sensor, ref_psf)
                    psnr = float(compute_psnr(recon, clean).item())
                    ssim = float(compute_ssim(recon, clean).item())
                    img_np = np.transpose(recon[0].cpu().numpy(), (1, 2, 0))
                ax.imshow(np.clip(img_np, 0.0, 1.0))
                header = f"{c_title}\n" if r_i == 0 else ""
                ax.set_title(f"{header}PSNR {psnr:.1f} dB | SSIM {ssim:.3f}", fontsize=8.8, fontweight="bold" if r_i == 0 else "normal")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"Visual Comparison Across Near ({d_near:.2f} m), Mid ({d_mid:.2f} m), and Far ({d_far:.1f} m) Depths on Resolution & Chromatic Targets",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

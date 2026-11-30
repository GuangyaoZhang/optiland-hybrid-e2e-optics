"""One-command full E2E Hybrid Refractive-Diffractive Computational Imaging benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import torch
import yaml

from hybrid_e2e_optics.dataset import generate_resolution_targets, generate_scene_dataset
from hybrid_e2e_optics.optical_model import HybridCameraConfig
from hybrid_e2e_optics.plotting import (
    plot_depth_psf_and_mtf_grid,
    plot_hybrid_system_and_phase,
    plot_psnr_ssim_across_depths,
    plot_visual_reconstructions,
)
from hybrid_e2e_optics.trainer import RegimeResult, train_end_to_end, train_optical_only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 5-regime thick refractive-diffractive E2E EDoF benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration (default: configs/e2e_edof.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for JSON/CSV summaries and figures (default: results/).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip figure generation after saving JSON/CSV summaries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    cfg_path = args.config if args.config is not None else (root / "configs" / "e2e_edof.yaml")
    cfg_raw = yaml.safe_load(cfg_path.read_text())
    if args.seed is not None:
        cfg_raw["seed"] = int(args.seed)
    results_dir = args.output_dir if args.output_dir is not None else (root / "results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    opt_c = cfg_raw["optics"]
    sen_c = cfg_raw["sensor"]
    ds_c = cfg_raw["dataset"]
    tr_c = cfg_raw["training"]

    base_cfg = HybridCameraConfig(
        material=opt_c["material"],
        epd_mm=opt_c["epd_mm"],
        norm_radius_mm=opt_c["norm_radius_mm"],
        init_r1_mm=opt_c["init_r1_mm"],
        init_r2_mm=opt_c["init_r2_mm"],
        init_thickness_mm=opt_c["init_thickness_mm"],
        init_bfd_mm=opt_c["init_bfd_mm"],
        target_efl_mm=opt_c["target_efl_mm"],
        wavelengths_um=tuple(opt_c["wavelengths_um"]),
        depths_m=tuple(opt_c["depths_m"]),
        psf_size=sen_c["psf_size"],
        pixel_pitch_um=sen_c["pixel_pitch_um"],
        read_noise_std=sen_c["read_noise_std"],
        shot_noise_scale=sen_c["shot_noise_scale"],
    )

    print("[Dataset] Generating procedural high-frequency RGB train/val scenes & test charts...", flush=True)
    train_imgs = generate_scene_dataset(ds_c["n_train"], size=ds_c["image_size"], seed=cfg_raw["seed"])
    val_imgs = generate_scene_dataset(ds_c["n_val"], size=ds_c["image_size"], seed=cfg_raw["seed"] + 5000)
    charts = generate_resolution_targets(size=ds_c["image_size"])

    results: dict[str, RegimeResult] = {}

    # 1. Pure Refractive Optical-Only Baseline
    print(f"[1/5] Training pure_refractive (thick {opt_c['material']} singlet, no phase, raw readout)...", flush=True)
    results["pure_refractive"] = train_optical_only(
        "pure_refractive",
        base_cfg,
        val_imgs,
        steps=tr_c["optical_only_steps"],
        lr=tr_c["optical_lr"],
        num_rays_ring_train=opt_c["num_rays_ring_train"],
        num_rays_ring_eval=opt_c["num_rays_ring_eval"],
        seed=cfg_raw["seed"],
    )
    m1 = results["pure_refractive"].eval_metrics
    print(
        f"  -> {results['pure_refractive'].elapsed_sec:.1f}s | Mean PSNR={m1['mean_psnr_db']:.2f} dB | Min PSNR={m1['min_psnr_db']:.2f} dB | ChromShift={m1['chromatic_focal_shift_mm']:.3f} mm",
        flush=True,
    )

    # 2. Hybrid Optical-Only Baseline (achromatized thick lens + radial diffractive phase)
    print("[2/5] Training hybrid_optical_only (achromatized thick lens + radial phase, raw readout)...", flush=True)
    results["hybrid_optical_only"] = train_optical_only(
        "hybrid_optical_only",
        base_cfg,
        val_imgs,
        steps=tr_c["optical_only_steps"],
        lr=tr_c["optical_lr"],
        num_rays_ring_train=opt_c["num_rays_ring_train"],
        num_rays_ring_eval=opt_c["num_rays_ring_eval"],
        seed=cfg_raw["seed"],
    )
    m2 = results["hybrid_optical_only"].eval_metrics
    print(
        f"  -> {results['hybrid_optical_only'].elapsed_sec:.1f}s | Mean PSNR={m2['mean_psnr_db']:.2f} dB | Min PSNR={m2['min_psnr_db']:.2f} dB | ChromShift={m2['chromatic_focal_shift_mm']:.3f} mm",
        flush=True,
    )

    # Save achromatized optical checkpoint to initialize decoupled & E2E regimes fairly
    achrom_state = {
        k: v.detach().clone()
        for k, v in results["hybrid_optical_only"].camera.named_parameters()
    }

    # 3. Decoupled Fixed Hybrid Optics + Trained Wiener-UNet Neural Decoder
    print("[3/5] Training fixed_lens_neural (frozen achromatized hybrid lens + HybridWienerUNet)...", flush=True)
    results["fixed_lens_neural"] = train_end_to_end(
        "fixed_lens_neural",
        base_cfg,
        train_imgs,
        val_imgs,
        init_camera_state=achrom_state,
        steps=tr_c["e2e_steps"],
        optics_lr=0.0,
        decoder_lr=tr_c["decoder_lr"],
        batch_size=tr_c["batch_size"],
        num_rays_ring_train=opt_c["num_rays_ring_train"],
        num_rays_ring_eval=opt_c["num_rays_ring_eval"],
        init_cubic_alpha=0.0,
        seed=cfg_raw["seed"],
    )
    m3 = results["fixed_lens_neural"].eval_metrics
    print(
        f"  -> {results['fixed_lens_neural'].elapsed_sec:.1f}s | Mean PSNR={m3['mean_psnr_db']:.2f} dB | Min PSNR={m3['min_psnr_db']:.2f} dB | SSIM={m3['mean_ssim']:.4f}",
        flush=True,
    )

    # 4. Physics-Informed E2E: Joint Thick Lens + Radial/Cubic Phase + Differentiable Wiener
    print("[4/5] Training e2e_wiener (joint thick lens + hybrid phase + Differentiable Wiener)...", flush=True)
    results["e2e_wiener"] = train_end_to_end(
        "e2e_wiener",
        base_cfg,
        train_imgs,
        val_imgs,
        init_camera_state=achrom_state,
        steps=tr_c["e2e_steps"],
        optics_lr=tr_c["optics_lr"],
        decoder_lr=tr_c["decoder_lr"] * 3.0,
        batch_size=tr_c["batch_size"],
        num_rays_ring_train=opt_c["num_rays_ring_train"],
        num_rays_ring_eval=opt_c["num_rays_ring_eval"],
        init_cubic_alpha=tr_c["init_cubic_alpha"],
        seed=cfg_raw["seed"],
    )
    m4 = results["e2e_wiener"].eval_metrics
    print(
        f"  -> {results['e2e_wiener'].elapsed_sec:.1f}s | Mean PSNR={m4['mean_psnr_db']:.2f} dB | Min PSNR={m4['min_psnr_db']:.2f} dB | SSIM={m4['mean_ssim']:.4f} | CosSim={m4['psf_depth_cosine_sim']:.3f}",
        flush=True,
    )

    # 5. Full E2E Deep Optics: Joint Thick Lens + Radial/Cubic Phase + HybridWienerUNet
    print("[5/5] Training e2e_hybrid_neural (joint thick lens + hybrid phase + HybridWienerUNet)...", flush=True)
    results["e2e_hybrid_neural"] = train_end_to_end(
        "e2e_hybrid_neural",
        base_cfg,
        train_imgs,
        val_imgs,
        init_camera_state=achrom_state,
        steps=tr_c["e2e_steps"],
        optics_lr=tr_c["optics_lr"],
        decoder_lr=tr_c["decoder_lr"],
        batch_size=tr_c["batch_size"],
        num_rays_ring_train=opt_c["num_rays_ring_train"],
        num_rays_ring_eval=opt_c["num_rays_ring_eval"],
        init_cubic_alpha=tr_c["init_cubic_alpha"],
        seed=cfg_raw["seed"],
    )
    m5 = results["e2e_hybrid_neural"].eval_metrics
    print(
        f"  -> {results['e2e_hybrid_neural'].elapsed_sec:.1f}s | Mean PSNR={m5['mean_psnr_db']:.2f} dB | Min PSNR={m5['min_psnr_db']:.2f} dB | SSIM={m5['mean_ssim']:.4f} | CosSim={m5['psf_depth_cosine_sim']:.3f}",
        flush=True,
    )

    # Save structured JSON & per-depth CSV metrics
    summary = {
        "config": cfg_raw,
        "regimes": {
            rname: {
                "elapsed_sec": res.elapsed_sec,
                "metrics": res.eval_metrics,
            }
            for rname, res in results.items()
        },
    }
    (results_dir / "e2e_edof_summary.json").write_text(json.dumps(summary, indent=2))

    rows = []
    for rname, res in results.items():
        m = res.eval_metrics
        for d_idx, d_m in enumerate(m["depths_m"]):
            rows.append(
                {
                    "regime": rname,
                    "depth_m": d_m,
                    "psnr_db": m["per_depth_psnr_db"][d_idx],
                    "ssim": m["per_depth_ssim"][d_idx],
                    "raw_sensor_psnr_db": m["per_depth_raw_sensor_psnr_db"][d_idx],
                    "rgb_rms_um": m["per_depth_rgb_rms_um"][d_idx],
                    "mtf_midfreq": m["mtf_midfreq_per_depth"][d_idx],
                }
            )
    pd.DataFrame(rows).to_csv(results_dir / "per_depth_metrics.csv", index=False)

    # Generate all 4 publication-grade figures
    if not args.skip_plots:
        print("[Plots] Generating all 4 publication figures...", flush=True)
        plot_hybrid_system_and_phase(
            results["pure_refractive"],
            results["hybrid_optical_only"],
            results["e2e_hybrid_neural"],
            fig_dir / "fig1_hybrid_system_and_phase.png",
        )
        plot_depth_psf_and_mtf_grid(
            results,
            fig_dir / "fig2_depth_psf_and_mtf_grid.png",
        )
        plot_psnr_ssim_across_depths(
            results,
            fig_dir / "fig3_psnr_ssim_across_depths.png",
        )
        plot_visual_reconstructions(
            results,
            charts,
            fig_dir / "fig4_visual_reconstructions.png",
        )

    print(f"[Done] Hybrid E2E Optics benchmark completed in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()

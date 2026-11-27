"""Unified training and evaluation pipeline for all 5 hybrid refractive-diffractive imaging regimes."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from hybrid_e2e_optics.dataset import compute_psnr, compute_ssim
from hybrid_e2e_optics.decoders import DifferentiableWienerDecoder, HybridWienerUNet
from hybrid_e2e_optics.optical_model import HybridCameraConfig, HybridOptilandCamera

RegimeName = Literal[
    "pure_refractive",
    "hybrid_optical_only",
    "fixed_lens_neural",
    "e2e_wiener",
    "e2e_hybrid_neural",
]


@dataclass
class RegimeResult:
    regime: str
    camera: HybridOptilandCamera
    decoder: nn.Module | None
    history: list[dict[str, float]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    eval_psfs_np: np.ndarray | None = None  # (D, 3, K, K)
    eval_rms_um_np: np.ndarray | None = None  # (D, 3)


def _image_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    l1 = torch.mean(torch.abs(pred - target))
    ssim = compute_ssim(pred, target)
    return 0.7 * l1 + 0.3 * (1.0 - ssim)


def _psf_depth_invariance_metrics(psfs_np: np.ndarray) -> dict[str, float]:
    """Quantify depth invariance of RGB PSFs across D depths via mean pairwise cosine similarity & MTF floor."""
    # psfs_np: (D, 3, K, K)
    D, C, K, _ = psfs_np.shape
    sims = []
    for c in range(C):
        vecs = psfs_np[:, c].reshape(D, -1)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        u = vecs / norms
        for i in range(D):
            for j in range(i + 1, D):
                sims.append(float(np.dot(u[i], u[j])))

    # Compute radially averaged MTF at 0.25 Nyquist (~28 lp/mm) and minimum MTF across depths (null avoidance!)
    mtf_mid_per_depth = []
    for d in range(D):
        mtf_c = []
        for c in range(C):
            otf = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psfs_np[d, c]))))
            otf = otf / max(float(otf[K // 2, K // 2]), 1e-12)
            # Sample ring at radius ~ K // 6 (~0.33 Nyquist)
            yy, xx = np.mgrid[:K, :K] - K // 2
            rr = np.sqrt(xx**2 + yy**2)
            ring = (rr >= K / 8.0) & (rr <= K / 4.0)
            mtf_c.append(float(np.mean(otf[ring])))
        mtf_mid_per_depth.append(float(np.mean(mtf_c)))

    return {
        "psf_depth_cosine_sim": float(np.mean(sims)),
        "mtf_midfreq_mean": float(np.mean(mtf_mid_per_depth)),
        "mtf_midfreq_min_across_depths": float(np.min(mtf_mid_per_depth)),
        "mtf_midfreq_per_depth": mtf_mid_per_depth,
    }


def evaluate_regime(
    camera: HybridOptilandCamera,
    decoder: nn.Module | None,
    val_images: torch.Tensor,
    num_rays_ring_eval: int = 9,
    seed: int = 2026,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate trained camera + optional decoder across all depths on held-out RGB validation set."""
    camera.eval()
    if decoder is not None:
        decoder.eval()

    with torch.no_grad():
        psfs, rms_mm = camera.synthesize_psf_bank(num_rays_ring=num_rays_ring_eval)
        ref_psf = psfs.mean(dim=0)  # Depth-blind reference PSF (3, K, K)

        D = psfs.shape[0]
        per_depth_psnr = []
        per_depth_ssim = []
        per_depth_raw_psnr = []

        gen = torch.Generator().manual_seed(seed)
        for d_idx in range(D):
            sensor = camera.render_sensor_image(val_images, psfs[d_idx], add_noise=True, generator=gen)
            raw_psnr = float(compute_psnr(sensor, val_images).item())
            per_depth_raw_psnr.append(raw_psnr)

            if decoder is None:
                recon = sensor
            else:
                recon = decoder(sensor, ref_psf)

            per_depth_psnr.append(float(compute_psnr(recon, val_images).item()))
            per_depth_ssim.append(float(compute_ssim(recon, val_images).item()))

        psfs_np = psfs.detach().cpu().numpy()
        rms_um_np = rms_mm.detach().cpu().numpy() * 1000.0
        inv_metrics = _psf_depth_invariance_metrics(psfs_np)

        # Also measure longitudinal chromatic focal shift (R vs B best-focus z difference in mm)
        chromatic_shift_mm = compute_chromatic_focal_shift_mm(camera)

    metrics = {
        "depths_m": list(camera.cfg.depths_m),
        "per_depth_psnr_db": per_depth_psnr,
        "per_depth_ssim": per_depth_ssim,
        "per_depth_raw_sensor_psnr_db": per_depth_raw_psnr,
        "mean_psnr_db": float(np.mean(per_depth_psnr)),
        "min_psnr_db": float(np.min(per_depth_psnr)),
        "std_psnr_db": float(np.std(per_depth_psnr)),
        "mean_ssim": float(np.mean(per_depth_ssim)),
        "min_ssim": float(np.min(per_depth_ssim)),
        "mean_rgb_rms_um": float(np.mean(rms_um_np)),
        "per_depth_rgb_rms_um": np.mean(rms_um_np, axis=1).tolist(),
        "chromatic_focal_shift_mm": chromatic_shift_mm,
        "optics_summary": camera.export_state_dict_summary(),
        **inv_metrics,
    }
    return metrics, psfs_np, rms_um_np


def compute_chromatic_focal_shift_mm(camera: HybridOptilandCamera) -> float:
    """Measure best-focus axial focal shift between Red (640 nm) and Blue (460 nm) at infinity (10 m)."""
    with torch.no_grad():
        camera.sync_optic(depth_m=10.0)
        best_dz = []
        for wl in (camera.cfg.wavelengths_um[0], camera.cfg.wavelengths_um[-1]):
            rays = camera.optic.trace(Hx=0.0, Hy=0.0, wavelength=float(wl), num_rays=6, distribution="hexapolar")
            px = rays.L / rays.N
            py = rays.M / rays.N
            u = rays.x - rays.x.mean()
            v = rays.y - rays.y.mean()
            dp = px - px.mean()
            dq = py - py.mean()
            dz = -float(((u * dp + v * dq).sum() / ((dp * dp + dq * dq).sum() + 1e-12)).item())
            best_dz.append(dz)
        return float(abs(best_dz[0] - best_dz[1]))


def train_optical_only(
    regime: Literal["pure_refractive", "hybrid_optical_only"],
    base_cfg: HybridCameraConfig,
    val_images: torch.Tensor,
    steps: int = 90,
    lr: float = 0.015,
    num_rays_ring_train: int = 6,
    num_rays_ring_eval: int = 9,
    seed: int = 42,
) -> RegimeResult:
    """Pure optical optimization minimizing mid-depth polychromatic RMS spot radius."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)

    cfg = HybridCameraConfig(
        **{
            **base_cfg.__dict__,
            "use_phase": (regime == "hybrid_optical_only"),
            "use_cubic_edof": False,
            "init_cubic_alpha": 0.0,
        }
    )
    camera = HybridOptilandCamera(cfg)
    params = [p for p in camera.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    mid_depth = (cfg.depths_m[len(cfg.depths_m) // 2],)
    history = []

    for step in range(steps):
        opt.zero_grad()
        _, rms_mm = camera.synthesize_psf_bank(depths_m=mid_depth, num_rays_ring=num_rays_ring_train)
        spot_loss = rms_mm.mean()
        phys_pen = camera.physical_penalty()
        loss = spot_loss + 0.1 * phys_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        opt.step()
        sched.step()
        history.append(
            {
                "step": float(step),
                "loss": float(loss.detach().item()),
                "mid_rms_um": float(spot_loss.detach().item()) * 1000.0,
            }
        )

    metrics, psfs_np, rms_um_np = evaluate_regime(camera, None, val_images, num_rays_ring_eval)
    return RegimeResult(
        regime=regime,
        camera=camera,
        decoder=None,
        history=history,
        elapsed_sec=time.perf_counter() - t0,
        eval_metrics=metrics,
        eval_psfs_np=psfs_np,
        eval_rms_um_np=rms_um_np,
    )


def train_end_to_end(
    regime: Literal["fixed_lens_neural", "e2e_wiener", "e2e_hybrid_neural"],
    base_cfg: HybridCameraConfig,
    train_images: torch.Tensor,
    val_images: torch.Tensor,
    init_camera_state: dict[str, torch.Tensor] | None = None,
    steps: int = 140,
    optics_lr: float = 0.012,
    decoder_lr: float = 0.003,
    batch_size: int = 4,
    num_rays_ring_train: int = 6,
    num_rays_ring_eval: int = 9,
    init_cubic_alpha: float = 12.0,
    seed: int = 42,
) -> RegimeResult:
    """Train decoupled neural, E2E Wiener, or E2E Hybrid Wiener+ResUNet computational imaging pipeline."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    is_fixed_optics = regime == "fixed_lens_neural"
    cfg = HybridCameraConfig(
        **{
            **base_cfg.__dict__,
            "use_phase": True,
            "use_cubic_edof": (not is_fixed_optics),
            "init_cubic_alpha": 0.0 if is_fixed_optics else init_cubic_alpha,
        }
    )
    camera = HybridOptilandCamera(cfg)
    if init_camera_state is not None:
        with torch.no_grad():
            for name, param in camera.named_parameters():
                if name in init_camera_state:
                    if name == "u_cub" and not is_fixed_optics:
                        continue  # preserve cubic EDoF initialization
                    param.copy_(init_camera_state[name])

    if is_fixed_optics:
        for p in camera.parameters():
            p.requires_grad_(False)

    decoder: nn.Module
    if regime == "e2e_wiener":
        decoder = DifferentiableWienerDecoder(n_channels=3)
    else:
        decoder = HybridWienerUNet(base_ch=20)

    param_groups = [{"params": list(decoder.parameters()), "lr": decoder_lr}]
    opt_params = [p for p in camera.parameters() if p.requires_grad]
    if opt_params:
        param_groups.append({"params": opt_params, "lr": optics_lr})

    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(steps, 1), eta_min=min(decoder_lr, optics_lr) * 0.05
    )

    # Pre-synthesize PSF bank once when optics are frozen (huge speedup for fixed_lens_neural!)
    cached_psfs = None
    if is_fixed_optics:
        with torch.no_grad():
            cached_psfs, _ = camera.synthesize_psf_bank(num_rays_ring=num_rays_ring_train)

    n_train = train_images.shape[0]
    n_depths = len(cfg.depths_m)
    history = []

    for step in range(steps):
        optimizer.zero_grad()

        if is_fixed_optics:
            assert cached_psfs is not None
            psfs = cached_psfs
            phys_pen = torch.tensor(0.0, dtype=torch.float32)
        else:
            psfs, _ = camera.synthesize_psf_bank(num_rays_ring=num_rays_ring_train)
            phys_pen = camera.physical_penalty().to(dtype=torch.float32)

        ref_psf = psfs.mean(dim=0)  # Depth-blind reference PSF (3, K, K)

        # Sample random mini-batch of images & evaluate across all depths for unbiased EDoF gradient
        idx = torch.randint(0, n_train, (batch_size,), generator=gen)
        batch = train_images[idx]

        depth_losses = []
        psnr_total = 0.0
        for d_idx in range(n_depths):
            sensor = camera.render_sensor_image(batch, psfs[d_idx], add_noise=True, generator=gen)
            recon = decoder(sensor, ref_psf)
            d_loss = _image_loss(recon, batch)
            depth_losses.append(d_loss)
            with torch.no_grad():
                psnr_total += float(compute_psnr(recon, batch).item())

        depth_stack = torch.stack(depth_losses)
        mean_img_loss = 0.75 * depth_stack.mean() + 0.25 * depth_stack.max()
        total_loss = mean_img_loss + 0.05 * phys_pen
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=3.0)
        if opt_params:
            torch.nn.utils.clip_grad_norm_(opt_params, max_norm=1.5)
        optimizer.step()
        scheduler.step()

        history.append(
            {
                "step": float(step),
                "loss": float(total_loss.detach().item()),
                "img_loss": float(mean_img_loss.detach().item()),
                "train_psnr_db": psnr_total / n_depths,
            }
        )

    metrics, psfs_np, rms_um_np = evaluate_regime(camera, decoder, val_images, num_rays_ring_eval)
    return RegimeResult(
        regime=regime,
        camera=camera,
        decoder=decoder,
        history=history,
        elapsed_sec=time.perf_counter() - t0,
        eval_metrics=metrics,
        eval_psfs_np=psfs_np,
        eval_rms_um_np=rms_um_np,
    )

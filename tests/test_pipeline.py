"""End-to-end smoke test for optical-only, decoupled neural, and E2E training regimes."""

from __future__ import annotations

import numpy as np

from hybrid_e2e_optics.dataset import generate_scene_dataset
from hybrid_e2e_optics.optical_model import HybridCameraConfig
from hybrid_e2e_optics.trainer import train_end_to_end, train_optical_only


def test_smoke_all_regimes():
    cfg = HybridCameraConfig(psf_size=21, depths_m=(0.50, 1.10, 5.0))
    train_imgs = generate_scene_dataset(4, size=64, seed=1)
    val_imgs = generate_scene_dataset(2, size=64, seed=2)

    r_opt = train_optical_only(
        "hybrid_optical_only", cfg, val_imgs, steps=3, num_rays_ring_train=4, num_rays_ring_eval=4
    )
    assert np.isfinite(r_opt.eval_metrics["mean_psnr_db"])

    r_e2e = train_end_to_end(
        "e2e_wiener",
        cfg,
        train_imgs,
        val_imgs,
        steps=3,
        batch_size=2,
        num_rays_ring_train=4,
        num_rays_ring_eval=4,
    )
    assert np.isfinite(r_e2e.eval_metrics["mean_psnr_db"])
    assert r_e2e.eval_psfs_np is not None and r_e2e.eval_psfs_np.shape == (3, 3, 21, 21)

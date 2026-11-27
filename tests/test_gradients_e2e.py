"""End-to-end autograd vs central finite-difference gradient verification through Optiland + Wiener/CNN."""

from __future__ import annotations

import numpy as np
import torch

from hybrid_e2e_optics.dataset import make_siemens_star
from hybrid_e2e_optics.decoders import DifferentiableWienerDecoder, HybridWienerUNet
from hybrid_e2e_optics.optical_model import HybridCameraConfig, HybridOptilandCamera


def test_e2e_gradients_match_central_finite_differences():
    """Verify exact end-to-end gradient from Wiener image loss back to lens curvature and diffractive phase."""
    cfg = HybridCameraConfig(
        psf_size=21,
        depths_m=(0.50, 2.0),
        use_phase=True,
        use_cubic_edof=True,
        init_cubic_alpha=10.0,
    )
    cam = HybridOptilandCamera(cfg)
    wiener = DifferentiableWienerDecoder(n_channels=3)
    # Keep image strictly in interior (0.15..0.85) in float64 so clamp(0,1) does not add non-smooth boundary kinks
    img = (0.15 + 0.70 * torch.from_numpy(make_siemens_star(64)).to(dtype=torch.float64)).unsqueeze(0)

    def eval_loss() -> torch.Tensor:
        psfs, _ = cam.synthesize_psf_bank(num_rays_ring=4)
        ref_psf = psfs.mean(dim=0)
        sensor = cam.render_sensor_image(img, psfs[0], add_noise=False)
        recon = wiener(sensor, ref_psf)
        return torch.mean((recon - img) ** 2)

    loss = eval_loss()
    g_c1, g_bfd, g_rad, g_cub = torch.autograd.grad(
        loss, [cam.u_c1, cam.u_bfd, cam.u_rad, cam.u_cub]
    )
    for name, g in [("c1", g_c1), ("bfd", g_bfd), ("rad", g_rad), ("cub", g_cub)]:
        assert torch.isfinite(g).all(), f"Non-finite gradient on {name}: {g}"
        assert float(g.norm().item()) > 1e-8, f"Zero gradient on {name}"

    # Finite-difference checks on u_c1 (thick glass front curvature), u_rad[0] (diffractive power), and u_cub[0] (cubic EDoF)
    eps = 1e-5
    with torch.no_grad():
        orig = float(cam.u_c1.item())
        cam.u_c1.fill_(orig + eps)
        lp = float(eval_loss().item())
        cam.u_c1.fill_(orig - eps)
        lm = float(eval_loss().item())
        cam.u_c1.fill_(orig)
        fd_c1 = (lp - lm) / (2.0 * eps)
    assert np.isclose(float(g_c1.item()), fd_c1, rtol=1e-3, atol=1e-7), (
        f"u_c1 autograd={float(g_c1.item()):.6e}, fd={fd_c1:.6e}"
    )

    with torch.no_grad():
        orig_rad = float(cam.u_rad[0].item())
        cam.u_rad[0] = orig_rad + eps
        lp = float(eval_loss().item())
        cam.u_rad[0] = orig_rad - eps
        lm = float(eval_loss().item())
        cam.u_rad[0] = orig_rad
        fd_rad = (lp - lm) / (2.0 * eps)
    assert np.isclose(float(g_rad[0].item()), fd_rad, rtol=1e-3, atol=1e-7), (
        f"u_rad[0] autograd={float(g_rad[0].item()):.6e}, fd={fd_rad:.6e}"
    )

    with torch.no_grad():
        orig_cub = float(cam.u_cub[0].item())
        cam.u_cub[0] = orig_cub + eps
        lp = float(eval_loss().item())
        cam.u_cub[0] = orig_cub - eps
        lm = float(eval_loss().item())
        cam.u_cub[0] = orig_cub
        fd_cub = (lp - lm) / (2.0 * eps)
    assert np.isclose(float(g_cub[0].item()), fd_cub, rtol=1e-3, atol=1e-7), (
        f"u_cub[0] autograd={float(g_cub[0].item()):.6e}, fd={fd_cub:.6e}"
    )


def test_e2e_gradient_flow_through_hybrid_wiener_unet():
    """Confirm gradients propagate cleanly through full HybridWienerUNet into all optical parameters."""
    cfg = HybridCameraConfig(psf_size=21, depths_m=(0.50, 2.0), use_phase=True, use_cubic_edof=True, init_cubic_alpha=8.0)
    cam = HybridOptilandCamera(cfg)
    dec = HybridWienerUNet(base_ch=8)
    img = torch.from_numpy(make_siemens_star(64)).unsqueeze(0)

    psfs, _ = cam.synthesize_psf_bank(num_rays_ring=4)
    sensor = cam.render_sensor_image(img, psfs[0], add_noise=False)
    recon = dec(sensor, psfs.mean(dim=0))
    loss = torch.mean(torch.abs(recon - img))
    loss.backward()

    for name, p in cam.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

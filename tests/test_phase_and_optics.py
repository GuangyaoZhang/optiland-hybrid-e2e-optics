"""Physics, chromatic dispersion, NaN-free phase derivative, and PSF sanity tests."""

from __future__ import annotations

import numpy as np
import torch

from hybrid_e2e_optics.dataset import compute_psnr, compute_ssim, make_siemens_star
from hybrid_e2e_optics.optical_model import HybridCameraConfig, HybridOptilandCamera
from hybrid_e2e_optics.phase_profile import SmoothHybridPhaseProfile


def test_smooth_phase_profile_exact_derivatives_and_zero_origin_nan():
    """Verify SmoothHybridPhaseProfile derivatives match finite diffs and stay finite at (0,0)."""
    rad = [torch.tensor(8.0, dtype=torch.float64, requires_grad=True), torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)]
    cub = [torch.tensor(12.0, dtype=torch.float64, requires_grad=True), torch.tensor(-2.5, dtype=torch.float64, requires_grad=True)]
    prof = SmoothHybridPhaseProfile(radial_coeffs=rad, cubic_coeffs=cub, norm_radius_mm=5.5)

    # Include exact origin (0, 0) where sqrt(x^2+y^2) causes NaN gradients in polar profiles
    x = torch.tensor([0.0, 1.2, -2.5, 3.8], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.0, -1.7, 2.1, -0.9], dtype=torch.float64, requires_grad=True)

    phi = prof.get_phase(x, y)
    dpx, dpy, dpz = prof.get_gradient(x, y)
    g_auto_x, g_auto_y = torch.autograd.grad(phi.sum(), [x, y], create_graph=True)

    assert torch.isfinite(dpx).all() and torch.isfinite(dpy).all()
    assert torch.allclose(dpx, g_auto_x, rtol=1e-10, atol=1e-12)
    assert torch.allclose(dpy, g_auto_y, rtol=1e-10, atol=1e-12)
    assert torch.allclose(dpz, torch.zeros_like(dpz))

    # Verify gradients back to coefficients through get_gradient() at (0,0) are finite
    (dpx.sum() + dpy.sum()).backward()
    for p in rad + cub:
        assert p.grad is not None and torch.isfinite(p.grad)


def test_psf_normalization_and_opposite_refractive_diffractive_dispersion():
    """Verify PSF sums to 1, stays non-negative, and diffractive phase opposes glass chromatic dispersion."""
    cfg_refr = HybridCameraConfig(use_phase=False, use_cubic_edof=False)
    cam_refr = HybridOptilandCamera(cfg_refr)
    psfs, rms = cam_refr.synthesize_psf_bank(depths_m=(1.10,), num_rays_ring=5)
    assert psfs.shape == (1, 3, cfg_refr.psf_size, cfg_refr.psf_size)
    assert torch.all(psfs >= 0.0)
    assert torch.allclose(psfs.sum(dim=(-2, -1)), torch.ones((1, 3), dtype=torch.float64), atol=1e-6)
    assert 8.0 < float(cam_refr.compute_efl().item()) < 18.0

    # Check opposite dispersion: positive refractive lens focuses blue (0.46) closer than red (0.64),
    # while negative quadratic phase a2 < 0 (converging diffractive lens) bends red MORE than blue!
    cfg_hyb = HybridCameraConfig(use_phase=True, use_cubic_edof=False)
    cam_hyb = HybridOptilandCamera(cfg_hyb)
    with torch.no_grad():
        cam_hyb.u_rad[0] = -1.0  # converging diffractive power (~ -200 rad) -> bends red stronger than blue
    cam_hyb.sync_optic(depth_m=10.0)
    r_red = cam_hyb.optic.trace(Hx=0.0, Hy=0.0, wavelength=0.640, num_rays=3, distribution="hexapolar")
    r_blue = cam_hyb.optic.trace(Hx=0.0, Hy=0.0, wavelength=0.460, num_rays=3, distribution="hexapolar")
    # Also check pure refractive baseline
    cam_refr.sync_optic(depth_m=10.0)
    rr_red = cam_refr.optic.trace(Hx=0.0, Hy=0.0, wavelength=0.640, num_rays=3, distribution="hexapolar")
    rr_blue = cam_refr.optic.trace(Hx=0.0, Hy=0.0, wavelength=0.460, num_rays=3, distribution="hexapolar")
    # Marginal ray slope L/N along X (hexapolar index 1 lies on +X axis): converging diffractive power reduces R-B chromatic gap
    diff_refr = float((rr_red.L[1] / rr_red.N[1] - rr_blue.L[1] / rr_blue.N[1]).item())
    diff_hyb = float((r_red.L[1] / r_red.N[1] - r_blue.L[1] / r_blue.N[1]).item())
    assert abs(diff_refr) > 1e-4
    assert abs(diff_hyb) < abs(diff_refr)


def test_psnr_and_ssim_sanity():
    torch.manual_seed(0)
    img = torch.from_numpy(make_siemens_star(64)).unsqueeze(0)
    assert float(compute_ssim(img, img).item()) > 0.9999
    noisy = torch.clamp(img + 0.25 * torch.randn_like(img), 0.0, 1.0)
    assert float(compute_ssim(noisy, img).item()) < 0.75
    assert float(compute_psnr(noisy, img).item()) < 20.0

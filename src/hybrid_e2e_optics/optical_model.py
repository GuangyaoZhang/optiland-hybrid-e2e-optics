"""Differentiable Thick-Lens + Diffractive Phase Optiland Camera & Multi-Depth RGB PSF Synthesizer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import optiland.backend as be
from optiland import optic

from hybrid_e2e_optics.phase_profile import SmoothHybridPhaseProfile


@dataclass
class HybridCameraConfig:
    """Physical specification of the compact hybrid refractive-diffractive camera."""

    material: str = "N-F2"
    epd_mm: float = 4.0
    norm_radius_mm: float = 2.2
    init_r1_mm: float = 9.5
    init_r2_mm: float = -32.0
    init_thickness_mm: float = 2.4
    init_bfd_mm: float = 10.6
    target_efl_mm: float = 12.0
    wavelengths_um: tuple[float, ...] = (0.640, 0.550, 0.460)  # R, G, B
    depths_m: tuple[float, ...] = (0.35, 0.55, 0.90, 1.80, 10.0)
    psf_size: int = 33
    pixel_pitch_um: float = 4.0
    read_noise_std: float = 0.008
    shot_noise_scale: float = 0.006
    use_phase: bool = True
    use_cubic_edof: bool = True
    init_cubic_alpha: float = 0.0


class HybridOptilandCamera(nn.Module):
    """Differentiable PyTorch nn.Module wrapping a thick Optiland refractive-diffractive singlet.

    Trainable physical optical parameters:
      - Front & rear surface curvatures (c1, c2) of the thick N-BK7 glass element
      - Back focal distance (BFD) from diffractive sheet to CMOS sensor
      - 4 radial even-polynomial diffractive phase coefficients [a2, a4, a6, a8] (rad)
      - 2 Dowski-Cathey cubic/quintic wavefront-coding EDoF coefficients [alpha3, alpha5] (rad)
    """

    def __init__(self, cfg: HybridCameraConfig):
        super().__init__()
        self.cfg = cfg

        warnings.filterwarnings("ignore", message=".*paraxial.*")
        warnings.filterwarnings("ignore", message=".*Converting a tensor with requires_grad=True.*")

        be.set_backend("torch")
        be.set_precision("float64")
        be.grad_mode.enable()

        # Scaled dimensionless parameters matched to compact F/3 hybrid lens physics
        self.c_scale = 0.05  # 1/mm (r1~9.5mm -> c1~0.105 -> u_c1~2.1)
        self.bfd_scale = 5.0  # mm (bfd~10.6mm -> u_bfd~2.1)
        self.rad_scale = 200.0  # rad (achromatizing quadratic phase a2 ~ -220 rad -> u_rad~-1.1)
        self.cub_scale = 30.0  # rad (Dowski-Cathey cubic phase alpha3 ~ 24-45 rad -> u_cub~1.0)

        self.u_c1 = nn.Parameter(torch.tensor((1.0 / cfg.init_r1_mm) / self.c_scale, dtype=torch.float64))
        self.u_c2 = nn.Parameter(torch.tensor((1.0 / cfg.init_r2_mm) / self.c_scale, dtype=torch.float64))
        self.u_bfd = nn.Parameter(torch.tensor(cfg.init_bfd_mm / self.bfd_scale, dtype=torch.float64))

        self.u_rad = nn.Parameter(torch.zeros(4, dtype=torch.float64))
        init_cub = [cfg.init_cubic_alpha / self.cub_scale, 0.0] if (cfg.use_phase and cfg.use_cubic_edof) else [0.0, 0.0]
        self.u_cub = nn.Parameter(torch.tensor(init_cub, dtype=torch.float64))

        if not cfg.use_phase:
            self.u_rad.requires_grad_(False)
            self.u_cub.requires_grad_(False)
        elif not cfg.use_cubic_edof:
            self.u_cub.requires_grad_(False)

        # Build reusable Optiland Optic instance
        self.optic = self._build_optic()

        # Precompute sensor PSF pixel coordinates (mm)
        half_pix = (cfg.psf_size - 1) / 2.0
        coords_mm = (torch.arange(cfg.psf_size, dtype=torch.float64) - half_pix) * (
            cfg.pixel_pitch_um * 1e-3
        )
        yy, xx = torch.meshgrid(coords_mm, coords_mm, indexing="ij")
        self.register_buffer("psf_xx_mm", xx)
        self.register_buffer("psf_yy_mm", yy)

    def _build_optic(self):
        cfg = self.cfg
        lens = optic.Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=1100.0)
        lens.surfaces.add(
            index=1,
            radius=cfg.init_r1_mm,
            thickness=cfg.init_thickness_mm,
            material=cfg.material,
            is_stop=True,
        )
        lens.surfaces.add(index=2, radius=cfg.init_r2_mm, thickness=0.05)

        if cfg.use_phase:
            prof = SmoothHybridPhaseProfile(
                radial_coeffs=[torch.tensor(0.0, dtype=torch.float64) for _ in range(4)],
                cubic_coeffs=[torch.tensor(0.0, dtype=torch.float64) for _ in range(2)],
                norm_radius_mm=cfg.norm_radius_mm,
            )
            lens.surfaces.add(
                index=3,
                radius=be.inf,
                thickness=cfg.init_bfd_mm,
                interaction_type="phase",
                phase_profile=prof,
            )
            lens.surfaces.add(index=4, radius=be.inf)
        else:
            lens.surfaces.add(index=3, radius=be.inf, thickness=cfg.init_bfd_mm)
            lens.surfaces.add(index=4, radius=be.inf)

        lens.set_aperture("EPD", cfg.epd_mm)
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0)
        lens.fields.add(y=5.0)
        for wl in cfg.wavelengths_um:
            lens.wavelengths.add(value=wl, is_primary=(abs(wl - 0.550) < 0.02))
        return lens

    def physical_params(self) -> dict[str, torch.Tensor]:
        c1 = self.u_c1 * self.c_scale
        c2 = self.u_c2 * self.c_scale
        bfd = self.u_bfd * self.bfd_scale
        rad = self.u_rad * self.rad_scale if self.cfg.use_phase else torch.zeros(4, dtype=torch.float64)
        cub = (
            self.u_cub * self.cub_scale
            if (self.cfg.use_phase and self.cfg.use_cubic_edof)
            else torch.zeros(2, dtype=torch.float64)
        )
        return {"c1": c1, "c2": c2, "bfd": bfd, "rad": rad, "cub": cub}

    def sync_optic(self, depth_m: float) -> dict[str, torch.Tensor]:
        """Push current differentiable parameters + finite object distance into Optiland."""
        p = self.physical_params()
        zero = p["c1"].new_tensor(0.0)
        c1_s = torch.where(p["c1"] >= 0, p["c1"].new_tensor(1.0), p["c1"].new_tensor(-1.0)) * torch.clamp(
            torch.abs(p["c1"]), min=1e-5
        )
        c2_s = torch.where(p["c2"] >= 0, p["c2"].new_tensor(1.0), p["c2"].new_tensor(-1.0)) * torch.clamp(
            torch.abs(p["c2"]), min=1e-5
        )

        self.optic.surfaces[0].geometry.cs.z = p["c1"].new_tensor(-depth_m * 1000.0)
        self.optic.surfaces[1].geometry.radius = 1.0 / c1_s
        self.optic.surfaces[1].geometry.cs.z = zero
        self.optic.surfaces[2].geometry.radius = 1.0 / c2_s
        self.optic.surfaces[2].geometry.cs.z = p["c1"].new_tensor(self.cfg.init_thickness_mm)
        self.optic.surfaces[3].geometry.cs.z = p["c1"].new_tensor(self.cfg.init_thickness_mm + 0.05)
        self.optic.surfaces[4].geometry.cs.z = (
            p["c1"].new_tensor(self.cfg.init_thickness_mm + 0.05) + p["bfd"]
        )

        if self.cfg.use_phase:
            prof = self.optic.surfaces[3].interaction_model.phase_profile
            prof.radial_coeffs = [p["rad"][i] for i in range(4)]
            prof.cubic_coeffs = [p["cub"][0], p["cub"][1]]
        return p

    def compute_efl(self) -> torch.Tensor:
        """Compute exact paraxial effective focal length (mm), capturing both refractive and diffractive power."""
        self.sync_optic(depth_m=1000.0)
        wl_g = float(self.cfg.wavelengths_um[len(self.cfg.wavelengths_um) // 2])
        # Trace a single near-axis ray (Px=0.05 -> r_in = 0.025 * epd_mm) from infinity
        px = torch.tensor([0.05], dtype=torch.float64)
        py = torch.tensor([0.0], dtype=torch.float64)
        hx = torch.tensor([0.0], dtype=torch.float64)
        hy = torch.tensor([0.0], dtype=torch.float64)
        rays = self.optic.trace_generic(Hx=hx, Hy=hy, Px=px, Py=py, wavelength=wl_g)
        r_in = 0.05 * (self.cfg.epd_mm * 0.5)
        slope = -rays.L[0] / rays.N[0]
        return r_in / torch.clamp(slope, min=1e-4)

    def synthesize_psf_bank(
        self,
        depths_m: Sequence[float] | None = None,
        num_rays_ring: int = 6,
        hy: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trace real RGB rays across depths and synthesize differentiable normalized PSFs.

        Returns:
            psfs: Tensor of shape (D, C, H_psf, W_psf), normalized to sum to 1 per (depth, channel).
            rms_spots_mm: Tensor of shape (D, C) giving geometric RMS spot radius (mm) around
                polychromatic (shared RGB) centroid so lateral/axial color & defocus are exact.
        """
        depths = self.cfg.depths_m if depths_m is None else depths_m
        pitch_mm = self.cfg.pixel_pitch_um * 1e-3
        # Smooth KDE bandwidth combining pixel sampling width + diffraction Airy floor
        fno = self.cfg.target_efl_mm / self.cfg.epd_mm

        psf_by_depth = []
        rms_by_depth = []

        for d_m in depths:
            self.sync_optic(depth_m=float(d_m))
            rays_per_wl = []
            for wl in self.cfg.wavelengths_um:
                rays = self.optic.trace(
                    Hx=0.0,
                    Hy=float(hy),
                    wavelength=float(wl),
                    num_rays=num_rays_ring,
                    distribution="hexapolar",
                )
                valid = torch.isfinite(rays.x) & torch.isfinite(rays.y) & (rays.i > 0.0)
                rays_per_wl.append((wl, rays.x[valid], rays.y[valid]))

            # Reference centroid at green (middle) wavelength keeps chromatic lateral alignment physical
            cx = rays_per_wl[1][1].mean()
            cy = rays_per_wl[1][2].mean()

            ch_psfs = []
            ch_rms = []
            for wl, rx, ry in rays_per_wl:
                dx = rx - cx
                dy = ry - cy
                ch_rms.append(torch.sqrt((dx * dx + dy * dy).mean() + 1e-16))

                # Diffraction-aware Gaussian splatting kernel width (mm)
                sigma_diff_mm = 0.42 * (wl * 1e-3) * fno
                sigma_mm = math.sqrt(sigma_diff_mm**2 + (0.68 * pitch_mm) ** 2)
                inv_2sig2 = 0.5 / (sigma_mm**2)

                # Vectorized Gaussian splatting: (N_rays, H, W) -> sum over rays -> (H, W)
                diff_x = self.psf_xx_mm.unsqueeze(0) - dx.view(-1, 1, 1)
                diff_y = self.psf_yy_mm.unsqueeze(0) - dy.view(-1, 1, 1)
                weights = torch.exp(-(diff_x * diff_x + diff_y * diff_y) * inv_2sig2)
                psf = weights.sum(dim=0) + 1e-12
                psf = psf / psf.sum()
                ch_psfs.append(psf)

            psf_by_depth.append(torch.stack(ch_psfs, dim=0))  # (C, H, W)
            rms_by_depth.append(torch.stack(ch_rms, dim=0))  # (C,)

        return torch.stack(psf_by_depth, dim=0), torch.stack(rms_by_depth, dim=0)

    def render_sensor_image(
        self,
        clean_rgb: torch.Tensor,
        psf_rgb: torch.Tensor,
        add_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Convolve clean RGB image batch (B, 3, H, W) with depth-specific RGB PSF (3, K, K) + sensor noise."""
        # Match clean_rgb dtype (float32 during fast training, float64 for exact precision checks)
        img = clean_rgb
        k = psf_rgb.to(dtype=img.dtype, device=img.device)
        # Flip spatial kernel for true convolution (conv2d computes cross-correlation)
        k_flip = torch.flip(k, dims=(-2, -1)).unsqueeze(1)  # (3, 1, K, K)
        pad = k.shape[-1] // 2
        img_pad = F.pad(img, (pad, pad, pad, pad), mode="reflect")
        blurred = F.conv2d(img_pad, k_flip, groups=3)

        if add_noise:
            # Differentiable Poisson-Gaussian sensor noise via reparameterization
            std = torch.sqrt(
                torch.clamp(blurred, min=0.0) * (self.cfg.shot_noise_scale**2)
                + self.cfg.read_noise_std**2
            )
            eps = torch.randn(blurred.shape, dtype=blurred.dtype, device=blurred.device, generator=generator)
            blurred = blurred + std * eps
        return torch.clamp(blurred, 0.0, 1.0)

    def physical_penalty(self) -> torch.Tensor:
        """Keep focal length near target_efl_mm and prevent extreme curvatures or phase wrapping blowup."""
        p = self.physical_params()
        efl = self.compute_efl()
        efl_pen = 1.5 * ((efl - self.cfg.target_efl_mm) / self.cfg.target_efl_mm) ** 2
        curv_pen = 10.0 * (torch.relu(torch.abs(p["c1"]) - 0.22) ** 2 + torch.relu(torch.abs(p["c2"]) - 0.22) ** 2)
        bfd_pen = 5.0 * (torch.relu(5.0 - p["bfd"]) ** 2 + torch.relu(p["bfd"] - 22.0) ** 2)
        # Gentle phase amplitude bound for realistic diffractive fabrication
        phase_pen = 1e-6 * (torch.relu(torch.abs(p["rad"]) - 450.0).pow(2).sum() + torch.relu(torch.abs(p["cub"]) - 120.0).pow(2).sum())
        return efl_pen + curv_pen + bfd_pen + phase_pen

    def export_state_dict_summary(self) -> dict:
        p = self.physical_params()
        efl = float(self.compute_efl().detach().item())
        return {
            "r1_mm": float(1.0 / p["c1"].detach().item()),
            "r2_mm": float(1.0 / p["c2"].detach().item()),
            "thickness_mm": float(self.cfg.init_thickness_mm),
            "bfd_mm": float(p["bfd"].detach().item()),
            "efl_mm": efl,
            "radial_phase_rad": p["rad"].detach().cpu().numpy().tolist(),
            "cubic_phase_rad": p["cub"].detach().cpu().numpy().tolist(),
        }

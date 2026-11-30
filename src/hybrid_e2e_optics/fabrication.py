"""Diffractive Optical Element (DOE) micro-fabrication relief height and multi-level quantization analysis."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import optiland.backend as be

from hybrid_e2e_optics.phase_profile import SmoothHybridPhaseProfile


def wrapped_phase_to_relief_height_um(
    phase_rad: np.ndarray,
    design_wl_um: float = 0.550,
    n_substrate: float = 1.620,
) -> np.ndarray:
    """Convert continuous phase phi(x, y) [rad] to wrapped 2pi surface-relief height h(x, y) [um].

    For a thin transmission DOE etched into a dielectric substrate of refractive index n_substrate
    in air (n_0 = 1):
        h(x, y) = (lambda_0 / (2 * pi * (n_substrate - 1))) * (phi(x, y) mod 2*pi).
    """
    if n_substrate <= 1.0:
        raise ValueError(f"Substrate refractive index must exceed 1.0, got {n_substrate}")
    wrapped = np.mod(np.asarray(phase_rad, dtype=np.float64), 2.0 * np.pi)
    max_depth_um = design_wl_um / (n_substrate - 1.0)
    return (wrapped / (2.0 * np.pi)) * max_depth_um


def theoretical_multilevel_diffraction_efficiency(n_levels: int) -> float:
    """Exact scalar first-order diffraction efficiency of an M-level stair-stepped blazed DOE.

    Formula: eta_M = sinc(1 / M)^2 = (sin(pi / M) / (pi / M))^2 (Swanson 1989).
    """
    if n_levels < 2:
        raise ValueError(f"n_levels must be >= 2, got {n_levels}")
    x = math.pi / float(n_levels)
    return float((math.sin(x) / x) ** 2)


def quantize_doe_phase(
    phase_rad: np.ndarray,
    n_levels: int = 8,
    design_wl_um: float = 0.550,
    n_substrate: float = 1.620,
) -> dict[str, Any]:
    """Simulate M-level binary-mask lithography quantization of a continuous wrapped DOE phase."""
    if n_levels < 2:
        raise ValueError(f"n_levels must be >= 2, got {n_levels}")
    wrapped = np.mod(np.asarray(phase_rad, dtype=np.float64), 2.0 * np.pi)
    step_rad = (2.0 * np.pi) / float(n_levels)
    level_idx = np.floor(wrapped / step_rad).astype(np.int64)
    level_idx = np.clip(level_idx, 0, n_levels - 1)
    quantized_rad = (level_idx + 0.5) * step_rad

    # Wrapped phase difference in (-pi, pi]
    diff = np.angle(np.exp(1j * (quantized_rad - wrapped)))
    rms_err_rad = float(np.sqrt(np.mean(diff**2)))

    max_depth_um = design_wl_um / (n_substrate - 1.0)
    step_height_nm = (max_depth_um / float(n_levels)) * 1000.0
    relief_um = (quantized_rad / (2.0 * np.pi)) * max_depth_um

    return {
        "n_levels": int(n_levels),
        "quantized_phase_rad": quantized_rad,
        "relief_height_um": relief_um,
        "step_height_nm": float(step_height_nm),
        "rms_quantization_error_rad": rms_err_rad,
        "theoretical_first_order_efficiency": theoretical_multilevel_diffraction_efficiency(n_levels),
    }


def summarize_doe_manufacturability(
    profile: SmoothHybridPhaseProfile,
    aperture_radius_mm: float = 2.0,
    design_wl_um: float = 0.550,
    n_substrate: float = 1.620,
    grid_n: int = 121,
    quantization_levels: Sequence[int] = (4, 8, 16),
) -> dict[str, Any]:
    """Evaluate fabrication scorecard: max etch depth, minimum Fresnel zone width, and M-level table."""
    be.set_backend("torch")
    be.set_precision("float64")
    lin = np.linspace(-aperture_radius_mm, aperture_radius_mm, grid_n)
    xx, yy = np.meshgrid(lin, lin, indexing="xy")
    mask = (xx**2 + yy**2) <= (aperture_radius_mm**2)

    x_t = torch.tensor(xx[mask], dtype=torch.float64)
    y_t = torch.tensor(yy[mask], dtype=torch.float64)
    with torch.no_grad():
        phi = profile.get_phase(x_t, y_t).cpu().numpy()
        dpx, dpy, _ = profile.get_gradient(x_t, y_t)
        grad_mag_rad_mm = torch.sqrt(dpx**2 + dpy**2).cpu().numpy()

    max_grad_rad_mm = float(np.max(grad_mag_rad_mm))
    # Local 2pi Fresnel zone period Lambda = 2*pi / |grad(phi)| in mm -> um
    min_zone_width_um = float((2.0 * np.pi / max(max_grad_rad_mm, 1e-12)) * 1000.0)
    max_etch_depth_um = float(design_wl_um / (n_substrate - 1.0))

    level_table = []
    for m in quantization_levels:
        q = quantize_doe_phase(phi, n_levels=int(m), design_wl_um=design_wl_um, n_substrate=n_substrate)
        level_table.append(
            {
                "n_levels": int(m),
                "step_height_nm": q["step_height_nm"],
                "min_feature_size_um": min_zone_width_um / float(m),
                "rms_phase_error_rad": q["rms_quantization_error_rad"],
                "first_order_efficiency_pct": q["theoretical_first_order_efficiency"] * 100.0,
            }
        )

    return {
        "max_etch_depth_um": max_etch_depth_um,
        "phase_pv_rad": float(np.max(phi) - np.min(phi)),
        "total_2pi_zones": float((np.max(phi) - np.min(phi)) / (2.0 * np.pi)),
        "max_phase_gradient_rad_mm": max_grad_rad_mm,
        "min_fresnel_zone_width_um": min_zone_width_um,
        "multilevel_summary": level_table,
    }

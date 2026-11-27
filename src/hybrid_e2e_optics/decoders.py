"""Physics-informed Differentiable Wiener Decoder and Lightweight Residual U-Net."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _psf_to_otf(psf: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Convert centered spatial PSF (C, K, K) to 2D Optical Transfer Function (C, H, W//2+1)."""
    c, kh, kw = psf.shape
    pad_h = h - kh
    pad_w = w - kw
    # Place PSF centered at (0, 0) via circular shift for zero-phase OTF
    padded = F.pad(psf, (0, pad_w, 0, pad_h))
    shifted = torch.roll(padded, shifts=(-(kh // 2), -(kw // 2)), dims=(-2, -1))
    return torch.fft.rfft2(shifted)


class DifferentiableWienerDecoder(nn.Module):
    """Depth-blind frequency-domain Wiener deconvolution with learnable channel SNR prior.

    Applies a single depth-agnostic reference OTF (the depth-averaged PSF across the
    operating range), faithfully modeling EDoF cameras without a depth sensor:
        X_hat_c(f) = conj(H_c(f)) / (|H_c(f)|^2 + gamma_c(f)) * Y_c(f)
    where gamma_c(f) = exp(log_g0_c + exp(log_g1_c) * ||f||^2).
    """

    def __init__(self, n_channels: int = 3, init_log_gamma: float = -4.2):
        super().__init__()
        self.log_g0 = nn.Parameter(torch.full((n_channels, 1, 1), init_log_gamma, dtype=torch.float32))
        self.log_g1 = nn.Parameter(torch.full((n_channels, 1, 1), -1.0, dtype=torch.float32))

    def forward(self, sensor_rgb: torch.Tensor, ref_psf: torch.Tensor) -> torch.Tensor:
        """Deconvolve sensor batch (B, 3, H, W) using reference RGB PSF (3, K, K)."""
        b, c, h, w = sensor_rgb.shape
        k = ref_psf.shape[-1]
        pad = k // 2

        # Reflect padding suppresses circular-FFT boundary ringing
        y_pad = F.pad(sensor_rgb, (pad, pad, pad, pad), mode="reflect")
        hp, wp = y_pad.shape[-2], y_pad.shape[-1]

        otf = _psf_to_otf(ref_psf.to(dtype=sensor_rgb.dtype), hp, wp)  # (C, hp, wp//2+1)
        Y = torch.fft.rfft2(y_pad)  # (B, C, hp, wp//2+1)

        # Normalized squared spatial frequency grid in [0, 1]
        fy = torch.fft.fftfreq(hp, device=sensor_rgb.device, dtype=sensor_rgb.dtype)[:, None]
        fx = torch.fft.rfftfreq(wp, device=sensor_rgb.device, dtype=sensor_rgb.dtype)[None, :]
        f2 = 4.0 * (fx * fx + fy * fy)  # in [0, 2]

        log_g0 = self.log_g0.to(dtype=sensor_rgb.dtype, device=sensor_rgb.device)
        log_g1 = self.log_g1.to(dtype=sensor_rgb.dtype, device=sensor_rgb.device)
        gamma = torch.exp(log_g0) * (1.0 + torch.exp(log_g1) * f2.unsqueeze(0))
        denom = (otf.real * otf.real + otf.imag * otf.imag) + gamma + 1e-8
        W = torch.conj(otf) / denom
        x_pad = torch.fft.irfft2(Y * W.unsqueeze(0), s=(hp, wp))
        x_crop = x_pad[:, :, pad : pad + h, pad : pad + w]
        return torch.clamp(x_crop, 0.0, 1.0)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(4, out_ch), num_channels=out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(4, out_ch), num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactResUNet(nn.Module):
    """Lightweight 3-scale Residual U-Net (~95K params) for fast CPU/MPS neural image refinement."""

    def __init__(self, in_ch: int = 3, base_ch: int = 20):
        super().__init__()
        self.enc1 = _ConvBlock(in_ch, base_ch)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)
        self.enc2 = _ConvBlock(base_ch * 2, base_ch * 2)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1)
        self.bottleneck = _ConvBlock(base_ch * 4, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, in_ch, kernel_size=1)
        # Initialize residual head near zero so training begins cleanly at the Wiener estimate
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.gelu(self.down1(e1)))
        b = self.bottleneck(F.gelu(self.down2(e2)))
        u2 = self.up2(b)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return torch.clamp(x + self.head(d1), 0.0, 1.0)


class HybridWienerUNet(nn.Module):
    """Cascaded physics-informed Differentiable Wiener deconvolution + CompactResUNet refinement."""

    def __init__(self, base_ch: int = 20):
        super().__init__()
        self.wiener = DifferentiableWienerDecoder(n_channels=3)
        self.unet = CompactResUNet(in_ch=3, base_ch=base_ch)

    def forward(self, sensor_rgb: torch.Tensor, ref_psf: torch.Tensor) -> torch.Tensor:
        x_w = self.wiener(sensor_rgb, ref_psf)
        return self.unet(x_w)

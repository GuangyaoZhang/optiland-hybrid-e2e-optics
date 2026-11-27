"""Deterministic procedural high-frequency RGB scenes, optical resolution targets, and PSNR/SSIM metrics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def make_siemens_star(size: int = 128, spokes: int = 24) -> np.ndarray:
    """High-contrast chromatic Siemens star resolution target in [0, 1], shape (3, H, W)."""
    coords = np.linspace(-1.0, 1.0, size)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx)
    star = 0.5 + 0.5 * np.tanh(8.0 * np.cos(spokes * theta))
    # Mask inner core to avoid aliasing, add chromatic rings to expose axial/lateral color
    mask_ring = (rr > 0.08) & (rr < 0.90)
    img = np.full((3, size, size), 0.12, dtype=np.float32)
    base = np.where(mask_ring, star, 0.15)
    # Chromatic modulation across quadrants so RGB focus mismatch is immediately visible
    img[0] = np.clip(base * np.where(xx >= 0, 0.95, 0.78) + 0.04, 0.0, 1.0)
    img[1] = np.clip(base * 0.92 + 0.04, 0.0, 1.0)
    img[2] = np.clip(base * np.where(yy >= 0, 0.95, 0.72) + 0.04, 0.0, 1.0)
    # Crisp outer reference border
    border = (rr >= 0.90) & (rr <= 0.94)
    img[:, border] = 0.95
    return img


def make_usaf_bars(size: int = 128) -> np.ndarray:
    """Multi-frequency horizontal/vertical bar resolution target with RGB patches, shape (3, H, W)."""
    img = np.full((3, size, size), 0.10, dtype=np.float32)

    def draw_bars(y0: int, x0: int, period: int, n_bars: int, length: int, horiz: bool, color: tuple[float, float, float]):
        bar_w = max(1, period // 2)
        for k in range(n_bars):
            for c_i in range(3):
                if horiz:
                    ys = y0 + k * period
                    img[c_i, ys : min(ys + bar_w, size), x0 : min(x0 + length, size)] = color[c_i]
                else:
                    xs = x0 + k * period
                    img[c_i, y0 : min(y0 + length, size), xs : min(xs + bar_w, size)] = color[c_i]

    # Decreasing bar periods (coarse -> fine) in white, red, green, blue
    specs = [
        (10, 10, 10, 3, 30, False, (0.95, 0.95, 0.95)),
        (10, 50, 10, 3, 30, True, (0.95, 0.95, 0.95)),
        (12, 92, 6, 4, 24, False, (0.95, 0.30, 0.25)),
        (52, 12, 6, 4, 26, True, (0.25, 0.95, 0.35)),
        (52, 52, 4, 5, 24, False, (0.95, 0.95, 0.95)),
        (52, 86, 4, 5, 24, True, (0.25, 0.55, 0.98)),
        (92, 14, 3, 6, 22, False, (0.95, 0.90, 0.25)),
        (92, 50, 3, 6, 22, True, (0.95, 0.95, 0.95)),
        (92, 88, 2, 8, 22, False, (0.90, 0.35, 0.95)),
    ]
    for s in specs:
        draw_bars(*s)
    return img


def make_chromatic_scene(size: int = 128, seed: int = 0) -> np.ndarray:
    """Rich multi-scale synthetic RGB scene combining natural-like gradients, sharp edges, textures, and color blocks."""
    rng = np.random.default_rng(seed)
    coords = np.linspace(-1.0, 1.0, size)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    # Smooth illumination background
    img = np.zeros((3, size, size), dtype=np.float32)
    for c in range(3):
        a = rng.uniform(-0.18, 0.18)
        b = rng.uniform(-0.18, 0.18)
        base = rng.uniform(0.15, 0.35)
        img[c] = np.clip(base + a * xx + b * yy, 0.05, 0.65)

    # Multi-scale Gabor / sinusoidal texture patches
    for _ in range(5):
        cx, cy = rng.uniform(-0.75, 0.75, size=2)
        rad = rng.uniform(0.16, 0.38)
        freq = rng.uniform(6.0, 22.0)
        ang = rng.uniform(0.0, np.pi)
        col = rng.uniform(0.25, 0.98, size=3)
        u = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad**2
        pat = 0.5 + 0.5 * np.tanh(4.0 * np.cos(freq * u))
        for c in range(3):
            img[c] = np.where(mask, col[c] * pat + 0.08 * (1.0 - pat), img[c])

    # Crisp rectangles / rotated bars / concentric rings (high-frequency step edges!)
    for _ in range(6):
        x0 = int(rng.integers(4, size - 24))
        y0 = int(rng.integers(4, size - 24))
        w = int(rng.integers(8, 28))
        h = int(rng.integers(8, 28))
        col = rng.uniform(0.15, 0.98, size=3)
        for c in range(3):
            img[c, y0 : min(y0 + h, size), x0 : min(x0 + w, size)] = col[c]
        # High-contrast inner stripe
        if w > 10 and h > 10:
            stripe_col = 1.0 - col
            for c in range(3):
                img[c, y0 + 3 : y0 + 6, x0 + 2 : min(x0 + w - 2, size)] = stripe_col[c]

    # Fine bright lines / crosshair features
    for _ in range(4):
        pos = int(rng.integers(8, size - 8))
        col = rng.uniform(0.6, 1.0, size=3)
        thick = int(rng.integers(1, 3))
        if rng.random() < 0.5:
            for c in range(3):
                img[c, pos : pos + thick, 10 : size - 10] = col[c]
        else:
            for c in range(3):
                img[c, 10 : size - 10, pos : pos + thick] = col[c]

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def generate_scene_dataset(n_images: int, size: int = 128, seed: int = 42) -> torch.Tensor:
    """Return tensor of shape (N, 3, size, size) in float32 [0, 1]."""
    imgs = [make_chromatic_scene(size=size, seed=seed + i * 17) for i in range(n_images)]
    return torch.from_numpy(np.stack(imgs, axis=0))


def generate_resolution_targets(size: int = 128) -> dict[str, torch.Tensor]:
    """Return standard optical test charts, each shape (1, 3, size, size)."""
    return {
        "siemens_star": torch.from_numpy(make_siemens_star(size=size)).unsqueeze(0),
        "usaf_bars": torch.from_numpy(make_usaf_bars(size=size)).unsqueeze(0),
        "chromatic_scene": torch.from_numpy(make_chromatic_scene(size=size, seed=999)).unsqueeze(0),
    }


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """Mean PSNR (dB) over batch."""
    mse = torch.mean((pred - target) ** 2, dim=(-3, -2, -1))
    psnr = 10.0 * torch.log10((max_val**2) / torch.clamp(mse, min=1e-10))
    return psnr.mean()


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device=None, dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g1d = g1d / g1d.sum()
    g2d = g1d[:, None] * g1d[None, :]
    return g2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Differentiable Structural Similarity Index (SSIM) over RGB batch (B, 3, H, W)."""
    c = pred.shape[1]
    win = _gaussian_window(window_size, 1.5, c, device=pred.device, dtype=pred.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(pred, win, padding=pad, groups=c)
    mu2 = F.conv2d(target, win, padding=pad, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, win, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, win, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, win, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    return ssim_map.mean()

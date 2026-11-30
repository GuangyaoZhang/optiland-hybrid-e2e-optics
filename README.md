# optiland-hybrid-e2e-optics

**End-to-End Co-Design of Thick Refractive–Diffractive Hybrid Optics and Differentiable Deconvolution / Neural Reconstruction in Optiland**

[![CI](https://github.com/GuangyaoZhang/optiland-hybrid-e2e-optics/actions/workflows/ci.yml/badge.svg)](https://github.com/GuangyaoZhang/optiland-hybrid-e2e-optics/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Optiland](https://img.shields.io/badge/Optiland-Differentiable%20Ray%20Tracing-0b7285.svg)](https://github.com/HarrisonOptical/optiland)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Research Motivation

Conventional end-to-end (E2E) deep optics benchmarks typically collapse imaging optics into a **thin-lens paraxial Fourier phase mask**, ignoring real finite-thickness glass refraction, curved surface Snell refraction, material dispersion curves, and chief-ray/marginal-ray propagation geometry. Conversely, classical lens design optimizes geometric spot size alone—ignoring the downstream image reconstruction pipeline and suffering from severe optical transfer function (OTF) nulls under defocus.

**`optiland-hybrid-e2e-optics`** bridges these two worlds by coupling **exact finite-thickness refractive ray tracing** and **generalized Snell diffractive phase surfaces** in [Optiland](https://github.com/HarrisonOptical/optiland) directly into PyTorch differentiable imaging decoders. We conduct a controlled five-regime ablation study on a compact **F/3.0, 12 mm EFL N-F2 thick-lens + diffractive phase camera** spanning a continuous **2.8-diopter Extended Depth of Field (EDoF)** range ($0.35\text{ m} \to 10.0\text{ m}$) across RGB wavelengths ($640, 550, 460\text{ nm}$):

1. **NaN-Free Smooth Cartesian Diffractive Phase Surface (`SmoothHybridPhaseProfile`)**: Replaces the $r = \sqrt{x^2 + y^2}$ origin gradient singularity ($\partial r / \partial x \big|_{(0,0)} = 0/0$) present in polar phase profiles with a smooth Cartesian polynomial combining even radial achromatizing terms and Dowski–Cathey cubic/quintic wavefront-coding terms.
2. **Exact End-to-End Differentiability**: Gradients flow cleanly from pixel-level image reconstruction loss through **Reflect-Padded Conv2D + Poisson–Gaussian Sensor Noise + Differentiable Frequency-Domain Wiener / ResUNet Decoding** all the way back to **thick glass curvatures ($c_1, c_2$), back focal distance (BFD), and diffractive phase coefficients**, verified to `< 0.1%` relative error against central finite differences (`tests/test_gradients_e2e.py`).
3. **Physics vs. Neural Capacity Insight**: Jointly optimizing the hybrid optics with a **6-parameter physics-informed Differentiable Wiener decoder** outperforms a **95K-parameter deep Residual U-Net trained on a fixed achromatized hybrid lens** by **`+2.28 dB`** in worst-depth PSNR (`19.07 dB` vs. `16.79 dB`) and eliminates defocus phase reversals on Siemens star targets. Combining E2E hybrid optics with the cascaded **Wiener–ResUNet** raises mean PSNR to **`23.28 dB`** (`+5.84 dB` over pure refractive, `+2.85 dB` over decoupled neural) and worst-depth PSNR to **`21.54 dB`** (`+4.75 dB` over decoupled neural).

---

## Mathematical Formulation

### 1. Thick Refractive–Diffractive Optical Forward Model

A ray entering the compact F/3.0 N-F2 flint-glass lens (`EPD = 4.0 mm`, glass thickness $t = 2.4\text{ mm}$) undergoes exact 3D Snell refraction at both spherical glass interfaces $(c_1, c_2)$ followed by generalized Snell diffraction at the rear phase surface $\phi_{\theta}(x, y)$:

$$\mathbf{k}_{\text{out},\parallel}(\lambda) = \mathbf{k}_{\text{in},\parallel}(\lambda) + \nabla_{\perp}\phi_{\theta}(x, y)$$

where the smooth, origin-differentiable hybrid phase profile is parameterized as:

$$\phi_{\theta}(x, y) = \sum_{k=1}^{4} a_{2k} \left(\frac{x^2 + y^2}{R^2}\right)^{k} + \alpha_3 \left[\left(\frac{x}{R}\right)^3 + \left(\frac{y}{R}\right)^3\right] + \alpha_5 \left[\left(\frac{x}{R}\right)^5 + \left(\frac{y}{R}\right)^5\right]$$

Because the phase gradient $\nabla_\perp \phi_{\theta}$ is independent of $\lambda$ while the ray wavevector scales as $k_0 = 2\pi/\lambda$, the diffractive deflection angle scales linearly with $\lambda$ (effective Abbe number $V_{\text{diff}} \approx -3.45$), naturally opposing the positive dispersion of N-F2 flint glass ($V_d = 36.4$) to collapse longitudinal chromatic focal shift by **97.4%** ($0.385\text{ mm} \to 0.010\text{ mm}$).

### 2. Differentiable Polychromatic PSF Synthesis & Sensor Formation

At each object distance $d \in \{0.35, 0.55, 0.90, 1.80, 10.0\}\text{ m}$ and channel $\lambda_c \in \{640, 550, 460\}\text{ nm}$, hexapolar ray intersections $(x_i, y_i)$ on the sensor plane (referenced to the shared green centroid $(\bar{x}_G, \bar{y}_G)$ to preserve exact chromatic lateral/axial alignment) are splatted onto the $33 \times 33$ sensor grid ($\Delta p = 4.0\ \mu\text{m}$) with a diffraction-aware Gaussian kernel $\sigma_c = \sqrt{(0.42\,\lambda_c F/\#)^2 + (0.68\,\Delta p)^2}$:

$$h_{d,c}(u, v) = \frac{\sum_{i=1}^{N_r} \exp\!\left(-\frac{(u - \Delta x_i)^2 + (v - \Delta y_i)^2}{2\sigma_c^2}\right)}{\sum_{u',v'} \sum_{i=1}^{N_r} \exp\!\left(-\frac{(u' - \Delta x_i)^2 + (v' - \Delta y_i)^2}{2\sigma_c^2}\right)}$$

Sensor measurements incorporate reparameterized Poisson–Gaussian shot and read noise:

$$y_{d,c} = \operatorname{clip}\!\left(x_c * h_{d,c} + \sqrt{\max(x_c * h_{d,c}, 0)\,\sigma_{\text{shot}}^2 + \sigma_{\text{read}}^2}\;\varepsilon,\; 0,\; 1\right), \quad \varepsilon \sim \mathcal{N}(0, I)$$

### 3. Depth-Blind Physics-Informed Reconstruction & End-to-End Objective

To reflect real EDoF cameras without a depth sensor, reconstruction operates with a **single depth-averaged reference OTF** $\bar{H}_c(\mathbf{f}) = \mathcal{F}\!\left[\frac{1}{D}\sum_{d=1}^{D} h_{d,c}\right]$:

$$\hat{X}_c^{\text{Wiener}}(\mathbf{f}) = \frac{\bar{H}_c^*(\mathbf{f})}{|\bar{H}_c(\mathbf{f})|^2 + \gamma_c(\mathbf{f})}\, Y_c(\mathbf{f}), \qquad \gamma_c(\mathbf{f}) = e^{g_{0,c}}\!\left(1 + e^{g_{1,c}} \|\mathbf{f}\|^2\right)$$

optionally followed by a lightweight 3-scale residual U-Net $\mathcal{R}_{\psi}(\hat{x}^{\text{Wiener}})$ (~95K parameters). Optical parameters $\theta = (c_1, c_2, \text{BFD}, \mathbf{a}, \boldsymbol{\alpha})$ and decoder weights $\psi$ are jointly optimized end-to-end under a worst-depth-aware composite loss:

$$\min_{\theta,\,\psi}\; 0.75 \cdot \frac{1}{D}\sum_{d=1}^{D} \mathcal{L}_{\text{img}}(\hat{x}_d, x) + 0.25 \cdot \max_{d \in \{1..D\}} \mathcal{L}_{\text{img}}(\hat{x}_d, x) + \lambda_{\text{phys}}\,\mathcal{P}_{\text{EFL}}(\theta)$$

where $\mathcal{L}_{\text{img}} = 0.7\,\|\hat{x} - x\|_1 + 0.3\,(1 - \operatorname{SSIM}(\hat{x}, x))$.

---

## Experimental Results

All metrics below are from a single reproducible run (`configs/e2e_edof.yaml`, seed `42`, evaluated on 12 held-out procedural high-frequency RGB scenes across 5 depths with 271 rays/channel/depth; raw data in [`results/e2e_edof_summary.json`](results/e2e_edof_summary.json) and [`results/per_depth_metrics.csv`](results/per_depth_metrics.csv)).

### Summary Comparison Across All 5 Imaging Regimes

| Regime | Trainable Optics | Decoder (Params) | Mean PSNR (dB) ↑ | Worst-Depth Min PSNR (dB) ↑ | Mean SSIM ↑ | Min SSIM ↑ | R–B Chrom. Shift (mm) | PSF Depth CosSim ↑ | Min Mid-Freq MTF ↑ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Pure Refractive (Raw)** | $c_1, c_2, \text{BFD}$ | None (0) | 17.44 | 15.92 | 0.607 | 0.531 | 0.385 | 0.493 | 0.055 |
| **2. Hybrid Optical-Only (Raw)** | $+ a_{2..8}$ | None (0) | 18.99 | 15.78 | 0.652 | 0.483 | **0.010** (-97.4%) | 0.499 | 0.017 |
| **3. Fixed Hybrid + Neural** | Frozen #2 | Wiener + ResUNet (~95K) | 20.43 | 16.79 | 0.732 | 0.570 | 0.010 | 0.499 | 0.017 |
| **4. E2E Hybrid + Wiener** | $+ a_{2..8}, \alpha_{3,5}$ | Diff. Wiener (**6**) | 20.39 | 19.07 | 0.733 | 0.650 | 0.283 | 0.787 | 0.068 |
| **5. E2E Hybrid + Wiener-UNet** | $+ a_{2..8}, \alpha_{3,5}$ | Wiener + ResUNet (~95K) | **23.28** | **21.54** | **0.855** | **0.806** | 0.407 | **0.788** | **0.074** |

### Per-Depth Held-Out PSNR (dB) Across the 2.8-Diopter Range

| Regime | Near (`0.35 m`) | Near-Mid (`0.55 m`) | Nominal (`0.90 m`) | Far-Mid (`1.80 m`) | Far (`10.0 m`) | Std Across Depths ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Refractive (Raw) | 15.92 | 17.18 | 17.80 | 18.25 | 18.07 | 0.85 |
| Hybrid Optical-Only (Raw) | 15.78 | 17.97 | 23.31 | 20.01 | 17.87 | 2.54 |
| Fixed Hybrid + Neural | 16.79 | 18.79 | **24.93** | **23.22** | 18.43 | 3.10 |
| E2E Hybrid + Wiener (6 params) | 19.25 | 21.93 | 21.41 | 20.29 | 19.07 | **1.14** |
| **E2E Hybrid + Wiener-UNet** | **23.24** | **24.96** | 24.29 | 22.34 | **21.54** | 1.25 |

### Key Scientific Takeaways

- **Diffractive Achromatization Cuts Longitudinal Color by 97.4%**: Adding a radial diffractive phase sheet (`a_2 = -270.6 rad`) to the single N-F2 flint glass element collapses the Red–Blue axial focal shift from `0.385 mm` to `0.010 mm` and slashes mid-depth polychromatic RMS spot radius from `20.1 µm` to `2.85 µm` (`+5.51 dB` at nominal focus `0.90 m`).
- **Why Decoupled Neural Post-Processing Fails Out of Focus**: Although `Fixed Hybrid + Neural` boosts nominal focus to `24.93 dB`, classical optical defocus creates deep MTF zeros (`min MTF = 0.017` at `0.35 m`, visible phase reversals on the Siemens star). No purely post-hoc neural network can recover lost frequency information, stalling worst-depth PSNR at `16.79 dB`.
- **Optical Wavefront Coding Beats Raw Neural Capacity**: Jointly optimizing the hybrid lens + cubic/radial phase with **only 6 learnable Wiener filter parameters** (`e2e_wiener`) boosts PSF depth cosine similarity from `0.499` to `0.787`, quadruples the minimum MTF floor (`0.017 -> 0.068`), and surpasses the 95K-parameter fixed-lens U-Net by **`+2.28 dB`** in worst-depth PSNR (`19.07` vs. `16.79 dB`).
- **Full End-to-End Co-Design Wins Decisively**: `e2e_hybrid_neural` achieves **`23.28 dB` mean PSNR / `21.54 dB` min PSNR / `0.855` mean SSIM**—a **`+4.75 dB`** improvement in worst-depth performance and **`+2.85 dB`** in mean PSNR over the identical neural architecture paired with fixed achromatized optics.

---

## Visual Results

### 1. Hybrid Refractive–Diffractive Camera Layout, Learned Phase Profile & Geometric Spot Trade-Off
![Hybrid Camera System and Learned Diffractive Phase](results/figures/fig1_hybrid_system_and_phase.png)

### 2. Polychromatic RGB PSFs & Mid-Frequency MTF Floor Across 2.8 Diopters
![Depth-Dependent RGB PSFs and MTF Stability](results/figures/fig2_depth_psf_and_mtf_grid.png)

### 3. Held-Out PSNR and SSIM Across Depths (All 5 Regimes)
![PSNR and SSIM Across Depths](results/figures/fig3_psnr_ssim_across_depths.png)

### 4. Visual Reconstruction Quality on Siemens Star, USAF-1951 & Chromatic Targets
![Visual Reconstructions Across Near, Mid, and Far Depths](results/figures/fig4_visual_reconstructions.png)

---

## Repository Structure

```text
optiland-hybrid-e2e-optics/
├── configs/
│   └── e2e_edof.yaml                     # Full camera, sensor, dataset & training configuration
├── experiments/
│   └── run_e2e_study.py                  # One-command reproducible 5-regime benchmark + plotting
├── results/
│   ├── e2e_edof_summary.json             # Complete quantitative metrics & learned optical prescriptions
│   ├── per_depth_metrics.csv             # Per-depth PSNR, SSIM, RGB RMS spot & MTF table
│   └── figures/                          # Publication-grade 220-DPI PNG figures
├── src/hybrid_e2e_optics/
│   ├── phase_profile.py                  # NaN-free SmoothHybridPhaseProfile(BasePhaseProfile)
│   ├── optical_model.py                  # Differentiable Optiland thick-lens + diffractive camera
│   ├── decoders.py                       # DifferentiableWienerDecoder & HybridWienerUNet
│   ├── dataset.py                        # Procedural high-frequency RGB scenes & optical charts
│   ├── trainer.py                        # Unified training/evaluation loop for all 5 regimes
│   └── plotting.py                       # Automated figure generation suite
├── tests/
│   ├── test_phase_and_optics.py          # Origin NaN-freeness, opposite dispersion & PSF physics
│   ├── test_gradients_e2e.py             # Exact autograd vs central finite differences through E2E chain
│   └── test_pipeline.py                  # Fast smoke test covering all 5 regimes
├── pyproject.toml
└── LICENSE
```

---

## Quickstart & Reproduction

```bash
# 1. Clone repository
git clone https://github.com/GuangyaoZhang/optiland-hybrid-e2e-optics.git
cd optiland-hybrid-e2e-optics

# 2. Install into an existing Python 3.12+ environment with PyTorch & Optiland
pip install -e . --no-deps

# 3. Verify physics, NaN-free phase derivatives & end-to-end autograd vs finite differences
pytest -v

# 4. Reproduce the full 5-regime experiment, JSON/CSV metrics, and all 4 figures (~10 min on CPU)
PYTHONPATH=src python3 experiments/run_e2e_study.py
```

---

## Verification Suite

`pytest -v` validates:
- **Zero-Origin Differentiability**: Analytical gradient of `SmoothHybridPhaseProfile` matches PyTorch `autograd` at `(0, 0)` and arbitrary coordinates to `rtol=1e-10` with zero `NaN`s.
- **Physical Dispersion & PSF Conservation**: Positive-power diffractive quadratic phase opposes N-F2 glass dispersion; synthesized RGB PSFs are strictly non-negative and sum to `1.0` within `1e-6`.
- **End-to-End Central Finite-Difference Gradient Check**: Backpropagated gradients from pixel MSE loss through `DifferentiableWienerDecoder` -> `Conv2D` -> Gaussian PSF splatting -> Optiland thick-lens ray trace match central finite differences (`eps=1e-5`, float64) within `rtol=1e-3` for front glass curvature `u_c1`, diffractive radial power `u_rad[0]`, and cubic EDoF wavefront coding `u_cub[0]`.
- **Full Pipeline Smoke Test**: Runs all 5 imaging regimes end-to-end cleanly.

---

## Citation

If you find this benchmark or `SmoothHybridPhaseProfile` useful in your research, please cite:

```bibtex
@software{zhang2026optiland_hybrid_e2e,
  author       = {Zhang, Guangyao},
  title        = {optiland-hybrid-e2e-optics: End-to-End Co-Design of Thick Refractive-Diffractive Hybrid Optics and Neural Deconvolution in Optiland},
  year         = {2026},
  url          = {https://github.com/GuangyaoZhang/optiland-hybrid-e2e-optics},
  note         = {Built on open-source Optiland and PyTorch}
}
```

## License

Released under the [MIT License](LICENSE).

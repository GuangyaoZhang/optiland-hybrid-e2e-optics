# Changelog

All notable changes to `optiland-hybrid-e2e-optics` will be documented in this file.

## [0.2.0] - 2026-11-30

### Added
- `hybrid_e2e_optics.fabrication`: DOE surface-relief depth conversion (`wrapped_phase_to_relief_height_um`), multi-level photolithography quantization (`quantize_doe_phase`), Swanson scalar first-order diffraction efficiency (`theoretical_multilevel_diffraction_efficiency`), and full manufacturability scorecard (`summarize_doe_manufacturability`).
- `experiments/run_e2e_study.py`: CLI flags (`--config`, `--output-dir`, `--seed`, `--skip-plots`) for custom reproducible runs.
- `tests/test_fabrication.py`: Verification tests for multi-level DOE efficiency, quantization error monotonicity, and zone-width manufacturability bounds.
- `.github/workflows/ci.yml`: Automated GitHub Actions CI running all 9 unit tests on Python 3.12.

## [0.1.0] - 2026-11-28

### Added
- Initial release with NaN-free `SmoothHybridPhaseProfile`, compact F/3.0 N-F2 thick-lens Optiland camera, differentiable frequency-domain Wiener & Residual U-Net decoders, exact E2E central finite-difference gradient verification, and 5-regime 2.8-diopter EDoF ablation study.

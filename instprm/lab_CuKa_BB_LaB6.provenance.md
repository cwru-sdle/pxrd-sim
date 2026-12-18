# Provenance for `lab_CuKa_BB_LaB6.instprm`

This GSAS-II instrument parameter file defines the canonical laboratory Bragg-Brentano Cu Kα diffractometer model used across the XRDSim Materials Project corpus (`specs/mp_B_base.yaml`).

## Calibration Reference

- **Standard**: NIST SRM 660 LaB₆ line-position and line-shape standard, fitted via Rietveld refinement in GSAS-II.
- **Geometry & Goniometer**: Bragg-Brentano parafocusing powder diffractometer (`Type: PXC`, CW X-ray powder histogram), with goniometer radius `337.0 mm` (matching the calibration dataset's `xrayutilities` instrument model; set in `specs/mp_B_base.yaml` alongside `air_path_mm: 337.0`).
- **Calibrated 2θ range**: 18°–148° 2θ (corpus simulations scan 18°–120° 2θ inside this range).

## Parameter Table

| Parameter | Value | Units | Meaning & Provenance |
|---|---|---|---|
| `Type` | `PXC` | — | GSAS-II continuous-wavelength (CW) X-ray powder histogram type. |
| `Lam1` | `1.540593` | Å | Cu Kα₁ characteristic emission wavelength (GSAS-II standard Cu Kα₁). |
| `Lam2` | `1.544414` | Å | Cu Kα₂ characteristic emission wavelength (GSAS-II standard Cu Kα₂). |
| `I(L2)/I(L1)` | `0.4869` | dimensionless | Kα₂/Kα₁ integrated intensity ratio from the LaB₆ calibration fit. |
| `Zero` | `0.0` | deg 2θ | Instrumental 2θ zero-point offset; set to `0.0` for the canonical aligned instrument. |
| `Polariz.` | `0.5` | fraction | Unpolarized primary/diffracted beam polarization fraction (`P = 0.5`, no monochromator polarization bias). |
| `Azimuth` | `0.0` | deg | Detector azimuthal angle (`0.0°` for standard 1D Bragg-Brentano strip/point scan). |
| `U` | `3.6007` | centideg² | Caglioti Gaussian variance $U \tan^2\theta$ coefficient from the LaB₆ Rietveld fit. |
| `V` | `-5.7863` | centideg² | Caglioti Gaussian variance $V \tan\theta$ coefficient from the LaB₆ Rietveld fit. |
| `W` | `5.2763` | centideg² | Caglioti Gaussian variance constant $W$ term from the LaB₆ Rietveld fit. |
| `X` | `2.8179` | centideg | Thompson-Cox-Hastings Lorentzian FWHM $X / \cos\theta$ coefficient from the LaB₆ Rietveld fit. |
| `Y` | `0.3878` | centideg | Thompson-Cox-Hastings Lorentzian FWHM $Y \tan\theta$ coefficient from the LaB₆ Rietveld fit. |
| `Z` | `0.0` | centideg | Constant Lorentzian FWHM offset $Z$ (fixed to `0.0` in the calibration fit). |
| `SH/L` | `0.01571` | dimensionless | Finger-Cox-Jephcoat axial-divergence asymmetry parameter $(S + H)/L$, calibrated as `0.0157(8)` from the LaB₆ Rietveld fit. |
| `Bank` | `1.0` | — | GSAS-II histogram bank identifier (`1`). |

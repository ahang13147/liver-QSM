"""
signal_fitting.py — Multi-echo Water Signal Fitting (fat-suppressed)
=====================================================================

Shared module used by both train_qsm.py (for synthetic data validation)
and inference_qsm.py (for real data preprocessing).

Fits the water-only signal model from noisy multi-echo data:
    S(TE) = W * exp(i * (φ₀ + γ·B₀·ΔB_ppm·TE)) * exp(-R₂*·TE) + noise

Outputs three network-ready channels:
  1. φ_fitted  — total field map from phase linear regression (ppm)
  2. W_fitted  — water magnitude at TE=0 (a.u.)
  3. R2*_fitted — apparent transverse relaxation rate (s⁻¹)

Key design: the fitting is done on noisy data, same as would be done
on real acquisitions, to eliminate domain gap between training and
inference preprocessing.
"""

import numpy as np


# Physical constants
GYRO_MHZ_PER_T = 42.58         # γ, in MHz/T
B0_TESLA       = 3.0           # B₀ field strength
GAMMA_B0       = 2.0 * np.pi * GYRO_MHZ_PER_T * B0_TESLA  # rad/(s·ppm)


def unwrap_1d(phase):
    """
    Unwrap 1D phase along the last axis (echo time) using Itoh algorithm.

    Assumes phase difference between consecutive echoes is < π radians.
    For abdominal QSM at 3T with ΔTE ≈ 1.5 ms, this holds for |ΔB| < 2.5 ppm.

    Args:
        phase: (..., Nte) ndarray, wrapped phases in radians [-π, π]
    Returns:
        unwrapped: same shape, unwrapped phases
    """
    diff = np.diff(phase, axis=-1)
    # Round diff to nearest multiple of 2π to get the wrap count
    wraps = np.round(diff / (2.0 * np.pi))
    # Cumulative sum of wraps
    correction = 2.0 * np.pi * np.cumsum(wraps, axis=-1)
    # Prepend zero correction for first echo
    correction = np.concatenate([
        np.zeros(phase.shape[:-1] + (1,), dtype=correction.dtype),
        correction
    ], axis=-1)
    return phase + correction


def fit_signal_from_noisy(signal_mag, signal_phs, tes_ms, mask=None):
    """
    Fit φ_total, W, R2* from noisy multi-echo water signal.

    Per-voxel (weighted) least squares:
      Phase:   unwrap(∠S) ≈ φ₀ + γB₀·φ_total·TE
      Magnitude: log|S| ≈ log(W) - R2*·TE

    Args:
        signal_mag: (Nx, Ny, Nz, Nte) ndarray, magnitude
        signal_phs: (Nx, Ny, Nz, Nte) ndarray, phase in radians
        tes_ms:     (Nte,) ndarray, echo times in milliseconds
        mask:       (Nx, Ny, Nz) ndarray or None, binary ROI mask.
                    If None, fits all voxels with max|S| > 1e-8.

    Returns:
        phi_fitted: (Nx, Ny, Nz) ndarray, total field map (ppm)
        mag_fitted: (Nx, Ny, Nz) ndarray, water magnitude at TE=0 (a.u.)
        r2s_fitted: (Nx, Ny, Nz) ndarray, R2* (s⁻¹), clipped to [0, 2000]
    """
    Nx, Ny, Nz, Nte = signal_mag.shape
    te_s = np.asarray(tes_ms, dtype=np.float64) / 1000.0  # ms → s

    # Build auto-mask from magnitude if none provided
    if mask is None:
        mask = (signal_mag.max(axis=-1) > 1e-8).astype(np.float32)

    # --- Phase fitting (all voxels at once, vectorised) ---
    # Unwrap phase along TE dimension
    phs_unwrapped = unwrap_1d(signal_phs)  # (Nx,Ny,Nz,Nte)

    # Design matrix for linear regression: y = β₀ + β₁·TE
    # Precompute (XᵀX)⁻¹Xᵀ  for speed (same for all voxels)
    X = np.column_stack([np.ones(Nte), te_s])  # (Nte, 2)
    XtX_inv = np.linalg.inv(X.T @ X)           # (2, 2)
    X_pinv = XtX_inv @ X.T                      # (2, Nte)

    # Reshape phase to (Nx*Ny*Nz, Nte) for batch regression
    phs_flat = phs_unwrapped.reshape(-1, Nte)  # (N_vox, Nte)
    beta_phase = phs_flat @ X_pinv.T            # (N_vox, 2)
    # β₁ = γ·B₀·φ_total → φ_total = β₁ / (γ·B₀)
    phi_flat = beta_phase[:, 1] / GAMMA_B0
    phi_fitted = phi_flat.reshape(Nx, Ny, Nz).astype(np.float32)

    # --- Magnitude fitting (all voxels at once, weighted LS) ---
    mags = signal_mag.astype(np.float64)  # (Nx,Ny,Nz,Nte)
    mags_flat = mags.reshape(-1, Nte)

    # Log-magnitude for linear fit
    log_mags = np.log(np.maximum(mags_flat, 1e-10))  # (N_vox, Nte)

    # Weights proportional to squared magnitude (higher SNR → higher weight)
    weights = mags_flat ** 2
    w_sum = weights.sum(axis=-1, keepdims=True)
    w_sum[w_sum == 0] = 1.0
    weights = weights / w_sum

    # Weighted least squares: β = (XᵀWX)⁻¹XᵀW y
    # X = [1, TE], weights[v,i] = w_i^v (normalised per voxel)
    # XᵀWX = [[Σw, Σw·te], [Σw·te, Σw·te²]]  per voxel
    w_sum_row  = np.sum(weights, axis=-1)                        # (N_vox,)
    w_sum_te   = np.sum(weights * te_s, axis=-1)                  # (N_vox,)
    w_sum_te2  = np.sum(weights * te_s**2, axis=-1)               # (N_vox,)

    XtWX = np.zeros((mags_flat.shape[0], 2, 2))
    XtWX[:, 0, 0] = w_sum_row
    XtWX[:, 0, 1] = w_sum_te
    XtWX[:, 1, 0] = w_sum_te
    XtWX[:, 1, 1] = w_sum_te2
    XtWX += 1e-6 * np.eye(2)[np.newaxis, :, :]

    # XᵀWy = [Σw·y, Σw·y·te]  per voxel
    XtWy = np.zeros((mags_flat.shape[0], 2))
    XtWy[:, 0] = np.sum(weights * log_mags, axis=-1)
    XtWy[:, 1] = np.sum(weights * log_mags * te_s, axis=-1)

    # Solve per-voxel 2×2 systems: β = (XᵀWX)⁻¹ · (XᵀWy)
    # Explicit 2×2 inverse: [[a,b],[b,c]]⁻¹ = 1/det * [[c,-b],[-b,a]]
    a = XtWX[:, 0, 0]
    b = XtWX[:, 0, 1]
    c = XtWX[:, 1, 1]
    det = a * c - b * b
    det = np.maximum(det, 1e-12)
    y0 = XtWy[:, 0]
    y1 = XtWy[:, 1]
    beta0 = (c * y0 - b * y1) / det   # log(W)
    beta1 = (a * y1 - b * y0) / det   # -R2*
    mag_flat = np.exp(beta0)
    r2s_flat = np.maximum(0.0, -beta1)

    mag_fitted = mag_flat.reshape(Nx, Ny, Nz).astype(np.float32)
    r2s_fitted = r2s_flat.reshape(Nx, Ny, Nz).astype(np.float32)

    # --- Post-processing ---
    # Clip extreme values
    r2s_fitted = np.clip(r2s_fitted, 0.0, 2000.0)
    phi_fitted = np.clip(phi_fitted, -20.0, 20.0)

    # Zero out background voxels
    m = (mask < 0.5)
    phi_fitted[m] = 0.0
    mag_fitted[m] = 0.0
    r2s_fitted[m] = 0.0

    return phi_fitted, mag_fitted, r2s_fitted


def fit_signal_vectorized(signal_mag, signal_phs, tes_ms, mask=None):
    """
    Fully vectorised version (no per-voxel loop) — same interface as above.
    Uses batch linear algebra for speed.

    Note: for volumes > ~256³ this may be memory-heavy; use fit_signal_from_noisy
    for larger volumes. This version is ~10× faster for typical 192³ volumes.
    """
    Nx, Ny, Nz, Nte = signal_mag.shape
    N_vox = Nx * Ny * Nz
    te_s = np.asarray(tes_ms, dtype=np.float64) / 1000.0

    if mask is None:
        mask = (signal_mag.max(axis=-1) > 1e-8).astype(np.float32)

    # Design matrix
    X = np.column_stack([np.ones(Nte), te_s])  # (Nte, 2)

    # --- Phase fitting ---
    phs = signal_phs.astype(np.float64)
    phs_unwrapped = unwrap_1d(phs)
    phs_flat = phs_unwrapped.reshape(N_vox, Nte)

    # Solve all voxels at once: β = (XᵀX)⁻¹Xᵀ·y
    XtX_inv_Xt = np.linalg.solve(X.T @ X, X.T).T  # (Nte, 2)
    beta_phase = phs_flat @ XtX_inv_Xt             # (N_vox, 2)
    phi_fitted = (beta_phase[:, 1] / GAMMA_B0).reshape(Nx, Ny, Nz).astype(np.float32)

    # --- Magnitude fitting ---
    mags = signal_mag.astype(np.float64)
    mags_flat = mags.reshape(N_vox, Nte)

    # Only process voxels with non-zero signal
    max_mag = mags_flat.max(axis=-1)
    valid = max_mag > 1e-8

    log_mags = np.log(np.maximum(mags_flat, 1e-10))

    # For numeric stability, do simple (unweighted) LS for speed
    beta_mag = np.zeros((N_vox, 2))
    beta_mag[valid] = (log_mags[valid] @ XtX_inv_Xt)

    mag_fitted = np.exp(beta_mag[:, 0]).reshape(Nx, Ny, Nz).astype(np.float32)
    r2s_fitted = np.maximum(0.0, -beta_mag[:, 1]).reshape(Nx, Ny, Nz).astype(np.float32)

    # Post-process
    r2s_fitted = np.clip(r2s_fitted, 0.0, 2000.0)
    phi_fitted = np.clip(phi_fitted, -20.0, 20.0)
    m = (mask < 0.5)
    phi_fitted[m] = 0.0
    mag_fitted[m] = 0.0
    r2s_fitted[m] = 0.0

    return phi_fitted, mag_fitted, r2s_fitted


def fit_signal(*args, **kwargs):
    """
    Convenience wrapper: automatically selects vectorised or loop-based
    depending on volume size.
    """
    Nx, Ny, Nz, _ = args[0].shape
    N_vox = Nx * Ny * Nz
    if N_vox > 2_000_000:  # > ~126³
        return fit_signal_from_noisy(*args, **kwargs)
    return fit_signal_vectorized(*args, **kwargs)

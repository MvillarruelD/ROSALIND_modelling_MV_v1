"""
Curve fitting models for IVT experiments.

Supports Hill equation variants for induction and repression curves,
plus utilities for model selection and goodness-of-fit evaluation.
"""

import numpy as np
from scipy.optimize import curve_fit
import warnings


# ── Hill equation models ─────────────────────────────────────────────────

def hill_induction(x, ymin, ymax, ec50, n):
    """4-parameter Hill equation for induction (signal increases with x).

    y = ymin + (ymax - ymin) × x^n / (ec50^n + x^n)
    """
    x = np.asarray(x, dtype=float)
    return ymin + (ymax - ymin) * x**n / (ec50**n + x**n)


def hill_repression(x, ymax, ymin, ic50, n):
    """4-parameter Hill equation for repression (signal decreases with x).

    y = ymin + (ymax - ymin) × ic50^n / (ic50^n + x^n)
    """
    x = np.asarray(x, dtype=float)
    return ymin + (ymax - ymin) * ic50**n / (ic50**n + x**n)


# ── Fitting functions ────────────────────────────────────────────────────

def fit_curve(x, y, model: str = "hill_induction",
              r2_threshold: float = 0.95) -> dict:
    """Fit a dose-response curve to the data.

    Parameters
    ----------
    x : array-like
        Independent variable (concentrations). Zeros are excluded from fit.
    y : array-like
        Dependent variable (signal/fluorescence).
    model : str
        One of: "hill_induction", "hill_repression", "none"
    r2_threshold : float
        Minimum R² to consider the fit acceptable.

    Returns
    -------
    dict with keys:
        model : str — model name
        params : dict — {ymin, ymax, ec50/ic50, n} or None
        r2 : float — R-squared value
        fit_ok : bool — whether fit meets threshold
        x_fit : array — smooth x values for plotting
        y_fit : array — predicted y values for plotting
        popt : array — raw scipy parameters
        pcov : array — covariance matrix
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if model == "none" or len(x) < 4:
        return _no_fit(x, y, model)

    # Exclude zeros from fitting (keep for plotting)
    mask = x > 0
    x_pos = x[mask]
    y_pos = y[mask]

    if len(x_pos) < 3:
        return _no_fit(x, y, model)

    try:
        if model == "hill_induction":
            result = _fit_hill_induction(x_pos, y_pos, x, y)
        elif model == "hill_repression":
            result = _fit_hill_repression(x_pos, y_pos, x, y)
        else:
            return _no_fit(x, y, model)
    except Exception as e:
        warnings.warn(f"Fit failed: {e}")
        return _no_fit(x, y, model)

    result["fit_ok"] = result["r2"] >= r2_threshold
    return result


def _fit_hill_induction(x_pos, y_pos, x_all, y_all) -> dict:
    """Fit 4-parameter Hill induction model."""
    ymin_est = np.min(y_pos)
    ymax_est = np.max(y_pos)
    ec50_est = np.median(x_pos)

    p0 = [ymin_est, ymax_est, ec50_est, 1.5]
    bounds = (
        [0, 0, 1e-12, 0.1],
        [ymax_est * 2, ymax_est * 5, np.max(x_pos) * 10, 20]
    )

    popt, pcov = curve_fit(hill_induction, x_pos, y_pos, p0=p0,
                           bounds=bounds, maxfev=10000)

    # R²
    y_pred = hill_induction(x_pos, *popt)
    ss_res = np.sum((y_pos - y_pred) ** 2)
    ss_tot = np.sum((y_pos - np.mean(y_pos)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Smooth fit curve for plotting
    x_fit = np.logspace(np.log10(max(x_pos.min(), 1e-6)),
                        np.log10(x_pos.max()), 200)
    y_fit = hill_induction(x_fit, *popt)

    return {
        "model": "hill_induction",
        "params": {
            "ymin": popt[0], "ymax": popt[1],
            "ec50": popt[2], "n": popt[3],
        },
        "r2": round(r2, 4),
        "x_fit": x_fit,
        "y_fit": y_fit,
        "popt": popt,
        "pcov": pcov,
    }


def _fit_hill_repression(x_pos, y_pos, x_all, y_all) -> dict:
    """Fit 4-parameter Hill repression model."""
    ymax_est = np.max(y_pos)
    ymin_est = np.min(y_pos)
    ic50_est = np.median(x_pos)

    p0 = [ymax_est, ymin_est, ic50_est, 1.5]
    bounds = (
        [0, 0, 1e-12, 0.1],
        [ymax_est * 5, ymax_est * 2, np.max(x_pos) * 10, 20]
    )

    popt, pcov = curve_fit(hill_repression, x_pos, y_pos, p0=p0,
                           bounds=bounds, maxfev=10000)

    y_pred = hill_repression(x_pos, *popt)
    ss_res = np.sum((y_pos - y_pred) ** 2)
    ss_tot = np.sum((y_pos - np.mean(y_pos)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    x_fit = np.logspace(np.log10(max(x_pos.min(), 1e-6)),
                        np.log10(x_pos.max()), 200)
    y_fit = hill_repression(x_fit, *popt)

    return {
        "model": "hill_repression",
        "params": {
            "ymax": popt[0], "ymin": popt[1],
            "ic50": popt[2], "n": popt[3],
        },
        "r2": round(r2, 4),
        "x_fit": x_fit,
        "y_fit": y_fit,
        "popt": popt,
        "pcov": pcov,
    }


def _no_fit(x, y, model) -> dict:
    """Return empty fit result."""
    return {
        "model": model,
        "params": None,
        "r2": 0.0,
        "fit_ok": False,
        "x_fit": np.array([]),
        "y_fit": np.array([]),
        "popt": None,
        "pcov": None,
        "dropped_points": [],
    }


def fit_curve_with_dropout(x, y, model: str = "hill_induction",
                           r2_threshold: float = 0.95,
                           max_drop: int = 3,
                           min_points: int = 5) -> dict:
    """Fit a dose-response curve; if R² is below threshold, iteratively
    drop the worst-fitting data point and refit.

    Strategy:
    1. Try the standard fit with all points.
    2. If R² < threshold, compute per-point residuals and drop the point
       with the largest absolute residual.
    3. Refit with the reduced set. Repeat up to max_drop times.
    4. Accept the best fit that passes threshold, or the best R² overall.

    Parameters
    ----------
    x, y : array-like
        Concentrations and signal values (including zeros).
    model : str
        "hill_induction" or "hill_repression"
    r2_threshold : float
        Minimum R² to accept as a good fit.
    max_drop : int
        Maximum number of points to drop (default 3).
    min_points : int
        Minimum non-zero points to keep (default 5).

    Returns
    -------
    dict — same as fit_curve(), plus:
        dropped_points : list of (x, y) tuples that were dropped
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if model == "none" or len(x) < 4:
        return _no_fit(x, y, model)

    # First try standard fit
    result = fit_curve(x, y, model=model, r2_threshold=r2_threshold)
    result["dropped_points"] = []

    if result["fit_ok"]:
        return result

    # Iterative dropout
    mask = x > 0
    x_pos = x[mask].copy()
    y_pos = y[mask].copy()
    # Keep zero points unchanged
    x_zero = x[~mask]
    y_zero = y[~mask]

    dropped = []
    best_result = result
    best_r2 = result["r2"]

    for _ in range(max_drop):
        if len(x_pos) <= min_points:
            break

        # Get current fit to compute residuals
        # Use the model function with current best params
        if best_result["popt"] is not None:
            popt = best_result["popt"]
            model_fn = hill_induction if model == "hill_induction" else hill_repression
            y_pred = model_fn(x_pos, *popt)
            residuals = np.abs(y_pos - y_pred)
        else:
            # No valid fit yet — use deviation from monotonic trend
            if model == "hill_repression":
                # For repression, signal should decrease; find non-monotonic points
                sort_idx = np.argsort(x_pos)
                y_sorted = y_pos[sort_idx]
                # Compute local deviation from running minimum envelope
                running_max = np.maximum.accumulate(y_sorted[::-1])[::-1]
                residuals_sorted = np.abs(y_sorted - running_max)
                residuals = np.zeros_like(y_pos)
                residuals[sort_idx] = residuals_sorted
            else:
                sort_idx = np.argsort(x_pos)
                y_sorted = y_pos[sort_idx]
                running_max = np.maximum.accumulate(y_sorted)
                residuals_sorted = np.abs(y_sorted - running_max)
                residuals = np.zeros_like(y_pos)
                residuals[sort_idx] = residuals_sorted

        worst_idx = np.argmax(residuals)
        dropped.append((float(x_pos[worst_idx]), float(y_pos[worst_idx])))
        x_pos = np.delete(x_pos, worst_idx)
        y_pos = np.delete(y_pos, worst_idx)

        # Reconstruct full arrays with zero points
        x_try = np.concatenate([x_zero, x_pos])
        y_try = np.concatenate([y_zero, y_pos])

        trial = fit_curve(x_try, y_try, model=model, r2_threshold=r2_threshold)
        trial["dropped_points"] = list(dropped)

        if trial["r2"] > best_r2:
            best_result = trial
            best_r2 = trial["r2"]

        if trial["fit_ok"]:
            return trial

    # Return best we found even if below threshold
    return best_result


# ── Dynamic range and fold change ────────────────────────────────────────

def dynamic_range(y_values: np.ndarray) -> float:
    """Compute dynamic range (max / min) of signal values."""
    y = np.asarray(y_values, dtype=float)
    y = y[y > 0]
    if len(y) < 2:
        return 0.0
    return round(np.max(y) / np.min(y), 2)


def fold_change(baseline: float, induced: float) -> float:
    """Compute fold change relative to baseline."""
    if baseline <= 0:
        return float("inf") if induced > 0 else 0.0
    return round(induced / baseline, 2)

"""
Parameter fitting module for ROSALIND ODE models.

This module provides robust two-phase (global + local) parameter fitting for
dose-response and kinetic data using mechanistic hybrid models. It combines
scipy.optimize.differential_evolution for global search with L-BFGS-B for
local refinement.

Features
--------
- Two-phase optimization: global search → local refinement
- Log-parameterization for parameters spanning orders of magnitude
- Automatic confidence interval computation from Hessian
- Flexible parameter selection (custom or auto-detected defaults)
- Built-in bounds for biologically realistic ranges
- Graceful handling of failed simulations during optimization

Usage
-----
    from rosalind_ode import get_system_params
    from rosalind_ode.fitting import fit_dose_response, fit_kinetics

    params = get_system_params("TetR_tetracycline")

    # Fit dose-response data (repressor TF titration)
    x_data = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0])  # µM
    y_data = np.array([5000, 4500, 3000, 1500, 500])   # fluorescence (a.u.)

    result = fit_dose_response(
        x_data, y_data, params,
        titrant="tf",
        endpoint_min=60.0,
    )
    print(f"R² = {result.r_squared:.4f}")
    print(f"Fitted scale_factor = {result.fitted_params['scale_factor']:.2e}")

References
----------
[1] Virtanen et al. (2020) SciPy 1.0: fundamental algorithms for scientific
    computing in Python. Nat Methods 17, 261–272.
[2] Storn & Price (1997) Differential Evolution – A Simple and Efficient
    Heuristic for Global Optimization over Continuous Spaces.
    J Global Optim 11, 341–359.
[3] Nocedal & Wright (2006) Numerical Optimization. 2nd ed., Springer.
"""

import numpy as np
from scipy.optimize import differential_evolution, minimize, approx_fprime
from scipy.stats import t as t_dist
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Callable, Any
import logging

from .parameters import ParameterSet
from .model import ROSALINDModel

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class FitResult:
    """Container for fitting results and statistics.

    Attributes
    ----------
    fitted_params : dict
        Dictionary of fitted parameter names and values.
    r_squared : float
        R² goodness-of-fit statistic (between 0 and 1).
    adjusted_r_squared : float
        Adjusted R² (accounts for number of parameters).
    residuals : np.ndarray
        Residuals: y_data - y_fit (at original data points).
    residual_std_error : float
        Standard deviation of residuals.
    x_fit : np.ndarray
        Smooth x-axis for fitted curve (for plotting).
    y_fit : np.ndarray
        Fitted y-values at x_fit (for plotting).
    confidence_intervals : dict
        95% confidence intervals: param_name → (lower, upper) tuple.
    param_covariance : np.ndarray
        Covariance matrix of fitted parameters (at optimum).
    fitted_parameter_set : ParameterSet
        Updated ParameterSet with fitted values.
    nfev : int
        Number of function evaluations used.
    success : bool
        Whether optimization converged.
    message : str
        Optimizer status message.
    """
    fitted_params: Dict[str, float]
    r_squared: float
    adjusted_r_squared: float
    residuals: np.ndarray
    residual_std_error: float
    x_fit: np.ndarray
    y_fit: np.ndarray
    confidence_intervals: Dict[str, Tuple[float, float]]
    param_covariance: np.ndarray
    fitted_parameter_set: ParameterSet
    nfev: int
    success: bool
    message: str

    @property
    def adj_r_squared(self) -> float:
        return self.adjusted_r_squared

    @property
    def n_data(self) -> int:
        return len(self.residuals)

    @property
    def n_params(self) -> int:
        return len(self.fitted_params)


# ═══════════════════════════════════════════════════════════════════════
# PARAMETER BOUNDS AND AUTO-DETECTION
# ═══════════════════════════════════════════════════════════════════════

# Default bounds for common fitting parameters (all in base units, MOLAR, s⁻¹)
_DEFAULT_BOUNDS = {
    "K_D_apo": (1e-15, 1e-2),          # Dissociation constants: pM to 10 mM
    "K_D_holo": (1e-15, 1e-2),
    "K_D_L": (1e-15, 1e-2),
    "K_D_RNAP": (1e-15, 1e-2),
    "K_dimer": (1e-15, 1e-2),
    "k_tx": (1e-4, 1.0),               # Kinetic rates: 0.1 mHz to 1 Hz
    "k_rna_deg": (1e-6, 1e-2),
    "k_rnap_inact": (1e-6, 1e-2),
    "k_fold": (1e-4, 1.0),
    "k_bleach": (1e-6, 1e-2),
    "scale_factor": (0.01, 1e8),       # Scale from model (M) to experimental units
}


def auto_detect_fit_params(
    titrant: str,
    tf_type: Optional[str] = None,
) -> Tuple[List[str], Dict[str, Tuple[float, float]]]:
    """Auto-detect reasonable fittable parameters based on titrant type.

    For dose-response experiments, some parameters are more identifiable
    than others depending on what species is being titrated.

    Parameters
    ----------
    titrant : str
        "ligand", "tf", "dna", "rnap", or "ntp"
    tf_type : str, optional
        "repressor" or "activator". Used to refine parameter selection.

    Returns
    -------
    param_names : list of str
        Recommended fittable parameter names.
    bounds : dict
        Recommended bounds for each parameter.
    """
    param_names = []
    bounds = {}

    if titrant == "ligand":
        # Ligand titration → K_D_L and K_D_holo are identifiable
        param_names = ["K_D_L", "K_D_holo", "k_tx", "scale_factor"]
        for p in param_names:
            bounds[p] = _DEFAULT_BOUNDS[p]

    elif titrant == "tf":
        # TF titration → K_D_apo and K_D_holo are identifiable
        param_names = ["K_D_apo", "k_tx", "scale_factor"]
        for p in param_names:
            bounds[p] = _DEFAULT_BOUNDS[p]

    elif titrant == "dna":
        # DNA titration → K_D_apo and K_D_holo are identifiable
        param_names = ["K_D_apo", "k_tx", "scale_factor"]
        for p in param_names:
            bounds[p] = _DEFAULT_BOUNDS[p]

    elif titrant == "rnap":
        # RNAP titration → k_tx and K_D_RNAP are identifiable
        param_names = ["k_tx", "K_D_RNAP", "scale_factor"]
        for p in param_names:
            bounds[p] = _DEFAULT_BOUNDS[p]

    else:
        raise ValueError(
            f"Unknown titrant: {titrant}. Choose: ligand, tf, dna, rnap, ntp"
        )

    return param_names, bounds


# ═══════════════════════════════════════════════════════════════════════
# OBJECTIVE FUNCTIONS (internal)
# ═══════════════════════════════════════════════════════════════════════

def _objective_dose_response(
    log_params: np.ndarray,
    param_names: List[str],
    x_data_um: np.ndarray,
    y_data: np.ndarray,
    base_params: ParameterSet,
    titrant: str,
    endpoint_min: float,
    dna_t: float,
    tf_t: float,
    l_t: float,
    rnap_t: float,
    ntp_t: float,
    dfhbi_t: float,
) -> float:
    """Objective function for dose-response fitting (sum of squared residuals).

    Parameters
    ----------
    log_params : array
        Log10-transformed parameter values (for numerical stability).
    param_names : list
        Names of parameters being fitted.
    x_data_um : array
        Titrant concentrations in µM.
    y_data : array
        Experimental fluorescence values (same units).
    base_params : ParameterSet
        Base parameter set (unfitted values).
    titrant : str
        "ligand", "tf", "dna", etc.
    endpoint_min : float
        Time in minutes to evaluate fluorescence.
    dna_t, tf_t, l_t, rnap_t, ntp_t, dfhbi_t : float
        Fixed concentrations for simulation (all in M).
        l_t is the fixed ligand concentration when titrant != "ligand".

    Returns
    -------
    sse : float
        Sum of squared residuals (or penalty for failed simulations).
    """
    # Convert from log space to linear space
    params_linear = 10.0 ** log_params

    # Update parameters
    working_params = base_params.copy()
    for pname, pval in zip(param_names, params_linear):
        setattr(working_params, pname, pval)

    # Convert x_data from µM to M
    x_data_m = x_data_um * 1e-6

    # Set up model
    model = ROSALINDModel(working_params)

    # Run dose-response simulation
    try:
        dr_result = model.dose_response(
            titrant=titrant,
            concentrations=x_data_m,
            endpoint_min=endpoint_min,
            DNA_T=dna_t,
            TF_T=tf_t,
            L_T=l_t,
            RNAP_T=rnap_t,
            NTP_T=ntp_t,
            DFHBI_T=dfhbi_t,
        )

        # Extract modeled fluorescence and apply scale factor
        y_model = dr_result["Fluor_endpoint_uM"]
        scale_factor = working_params.scale_factor

        # If scale_factor is being fitted, extract it; else use from params
        if "scale_factor" in param_names:
            scale_idx = param_names.index("scale_factor")
            scale_factor = params_linear[scale_idx]

        y_fit = scale_factor * y_model

        # Compute SSE
        residuals = y_data - y_fit
        sse = np.sum(residuals ** 2)

        return sse

    except Exception as e:
        # Simulation failed (bad parameter combination)
        logger.debug(f"Simulation failed during fitting: {e}")
        return 1e12  # Large penalty


def _objective_kinetics(
    log_params: np.ndarray,
    param_names: List[str],
    time_min: np.ndarray,
    fluor_data: np.ndarray,
    base_params: ParameterSet,
    concentrations: Dict[str, float],
) -> float:
    """Objective function for kinetic trace fitting.

    Parameters
    ----------
    log_params : array
        Log10-transformed parameter values.
    param_names : list
        Names of parameters being fitted.
    time_min : array
        Time in minutes.
    fluor_data : array
        Fluorescence at each timepoint.
    base_params : ParameterSet
        Base parameter set.
    concentrations : dict
        Fixed concentrations: {"DNA_T", "TF_T", "L_T", "RNAP_T", "NTP_T", "DFHBI_T"}

    Returns
    -------
    sse : float
        Sum of squared residuals.
    """
    # Convert from log space
    params_linear = 10.0 ** log_params

    # Update parameters
    working_params = base_params.copy()
    for pname, pval in zip(param_names, params_linear):
        setattr(working_params, pname, pval)

    # Set up model
    model = ROSALINDModel(working_params)

    # Run kinetic simulation
    try:
        time_s = time_min * 60.0
        result = model.simulate(
            DNA_T=concentrations.get("DNA_T"),
            TF_T=concentrations.get("TF_T"),
            L_T=concentrations.get("L_T", 0.0),
            RNAP_T=concentrations.get("RNAP_T"),
            NTP_T=concentrations.get("NTP_T"),
            DFHBI_T=concentrations.get("DFHBI_T"),
            t_end_min=time_min[-1],
            n_points=len(time_min),
        )

        # Extract modeled fluorescence
        y_model = result["Fluor_uM"]
        scale_factor = working_params.scale_factor

        if "scale_factor" in param_names:
            scale_idx = param_names.index("scale_factor")
            scale_factor = params_linear[scale_idx]

        y_fit = scale_factor * y_model

        # Compute SSE
        residuals = fluor_data - y_fit
        sse = np.sum(residuals ** 2)

        return sse

    except Exception as e:
        logger.debug(f"Kinetics simulation failed: {e}")
        return 1e12


# ═══════════════════════════════════════════════════════════════════════
# PUBLIC FITTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def fit_dose_response(
    x_data_um: np.ndarray,
    y_data: np.ndarray,
    params: ParameterSet,
    titrant: str,
    endpoint_min: float = 60.0,
    param_names: Optional[List[str]] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fixed_concentrations: Optional[Dict[str, float]] = None,
    maxiter_global: int = 1000,
    maxiter_local: int = 500,
    atol_global: float = 1e-8,
    seed: int = 42,
    verbose: bool = False,
) -> FitResult:
    """Fit endpoint fluorescence vs titrant concentration.

    Two-phase optimization:
      1. Global search (differential_evolution) to find promising region
      2. Local refinement (L-BFGS-B) from global optimum

    Parameters
    ----------
    x_data_um : array
        Titrant concentrations in µM.
    y_data : array
        Experimental fluorescence (a.u. or µM).
    params : ParameterSet
        Base parameter set (values not fitted remain fixed).
    titrant : str
        What is being titrated: "ligand", "tf", "dna", "rnap", or "ntp".
    endpoint_min : float
        Time in minutes at which to evaluate fluorescence (default: 60).
    param_names : list of str, optional
        Parameter names to fit. If None, auto-detects based on titrant.
    bounds : dict, optional
        Bounds for each parameter: {name: (lower, upper)}.
        If None, uses sensible defaults.
    fixed_concentrations : dict, optional
        Fixed DNA_T, TF_T, L_T, RNAP_T, NTP_T, DFHBI_T. If not provided,
        uses defaults from params.
    maxiter_global : int
        Max iterations for global search (default: 1000).
    maxiter_local : int
        Max iterations for local refinement (default: 500).
    atol_global : float
        Absolute tolerance for global search (default: 1e-8).
    seed : int
        RNG seed for reproducibility (default: 42).
    verbose : bool
        Enable logging (default: False).

    Returns
    -------
    FitResult
        Comprehensive fitting results: fitted parameters, R², CI, etc.

    Notes
    -----
    - Input x_data is in µM; internally converted to M.
    - scale_factor (if fitted) maps model Fluor [M] → experimental units.
    - Confidence intervals are computed from Hessian at the optimum
      using the t-distribution (95% CI).
    """
    if verbose:
        logger.setLevel(logging.DEBUG)

    # ── Step 1: Prepare parameters ──
    if param_names is None:
        param_names, bounds = auto_detect_fit_params(titrant)
    elif bounds is None:
        bounds = {
            pname: _DEFAULT_BOUNDS.get(pname, (1e-10, 1e5))
            for pname in param_names
        }

    # ── Step 2: Prepare concentrations ──
    if fixed_concentrations is None:
        fixed_conc = {
            "DNA_T": params.DNA_T_default,
            "TF_T": params.TF_T_default,
            "L_T": 0.0,
            "RNAP_T": params.RNAP_T_default,
            "NTP_T": params.NTP_T_default,
            "DFHBI_T": params.DFHBI_T_default,
        }
    else:
        fixed_conc = dict(fixed_concentrations)
        # Ensure L_T key always present (default 0 — no ligand)
        fixed_conc.setdefault("L_T", 0.0)

    # ── Step 3: Get initial guess in log space ──
    log_p0 = np.array([np.log10(getattr(params, pn)) for pn in param_names])
    log_bounds = np.array([
        (np.log10(bounds[pn][0]), np.log10(bounds[pn][1]))
        for pn in param_names
    ])

    # ── Step 4: Global optimization (differential_evolution) ──
    logger.info(f"Starting global optimization (DE)...")
    result_global = differential_evolution(
        func=_objective_dose_response,
        bounds=log_bounds,
        args=(
            param_names, x_data_um, y_data, params, titrant, endpoint_min,
            fixed_conc["DNA_T"], fixed_conc["TF_T"], fixed_conc["L_T"],
            fixed_conc["RNAP_T"], fixed_conc["NTP_T"], fixed_conc["DFHBI_T"],
        ),
        seed=seed,
        maxiter=maxiter_global,
        tol=atol_global,
        atol=0,
        workers=1,
    )

    log_p_global = result_global.x
    sse_global = result_global.fun

    logger.info(f"Global opt converged: SSE = {sse_global:.6e}")

    # ── Step 5: Local optimization (L-BFGS-B) ──
    logger.info(f"Starting local optimization (L-BFGS-B)...")
    result_local = minimize(
        fun=_objective_dose_response,
        x0=log_p_global,
        args=(
            param_names, x_data_um, y_data, params, titrant, endpoint_min,
            fixed_conc["DNA_T"], fixed_conc["TF_T"], fixed_conc["L_T"],
            fixed_conc["RNAP_T"], fixed_conc["NTP_T"], fixed_conc["DFHBI_T"],
        ),
        method="L-BFGS-B",
        bounds=log_bounds,
        options={"maxiter": maxiter_local, "ftol": 1e-12},
    )

    log_p_best = result_local.x
    sse_best = result_local.fun

    logger.info(f"Local opt converged: SSE = {sse_best:.6e}")

    # ── Step 6: Extract fitted parameters ──
    p_best = 10.0 ** log_p_best
    fitted_params = dict(zip(param_names, p_best))

    # ── Step 7: Compute fitted model at original x_data ──
    working_params = params.copy()
    for pn, pv in fitted_params.items():
        setattr(working_params, pn, pv)

    model = ROSALINDModel(working_params)
    x_data_m = x_data_um * 1e-6
    dr_result = model.dose_response(
        titrant=titrant,
        concentrations=x_data_m,
        endpoint_min=endpoint_min,
        DNA_T=fixed_conc["DNA_T"],
        TF_T=fixed_conc["TF_T"],
        L_T=fixed_conc["L_T"],
        RNAP_T=fixed_conc["RNAP_T"],
        NTP_T=fixed_conc["NTP_T"],
        DFHBI_T=fixed_conc["DFHBI_T"],
    )

    y_model = dr_result["Fluor_endpoint_uM"]
    scale_factor = fitted_params.get("scale_factor", working_params.scale_factor)
    y_fit_data = scale_factor * y_model
    residuals = y_data - y_fit_data

    # ── Step 8: Compute goodness-of-fit statistics ──
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    n_obs = len(y_data)
    n_params = len(param_names)
    dof = n_obs - n_params
    if dof > 0:
        adjusted_r2 = 1.0 - (1 - r_squared) * (n_obs - 1) / dof
        residual_std_error = np.sqrt(ss_res / dof)
    else:
        adjusted_r2 = r_squared
        residual_std_error = np.sqrt(ss_res / max(1, dof))

    # ── Step 9: Compute confidence intervals from Hessian ──
    ci_dict = compute_confidence_intervals(
        log_params=log_p_best,
        objective_func=_objective_dose_response,
        param_names=param_names,
        func_args=(
            param_names, x_data_um, y_data, params, titrant, endpoint_min,
            fixed_conc["DNA_T"], fixed_conc["TF_T"], fixed_conc["L_T"],
            fixed_conc["RNAP_T"], fixed_conc["NTP_T"], fixed_conc["DFHBI_T"],
        ),
        n_obs=n_obs,
        n_params=n_params,
    )

    # ── Step 10: Create smooth fitted curve for plotting ──
    x_nonzero = x_data_um[x_data_um > 0]
    if len(x_nonzero) > 0:
        x_fit = np.logspace(
            np.log10(x_nonzero.min()), np.log10(x_data_um.max()), 200
        )
    else:
        x_fit = np.linspace(x_data_um.min(), x_data_um.max(), 200)
    x_fit_m = x_fit * 1e-6
    dr_fit = model.dose_response(
        titrant=titrant,
        concentrations=x_fit_m,
        endpoint_min=endpoint_min,
        DNA_T=fixed_conc["DNA_T"],
        TF_T=fixed_conc["TF_T"],
        L_T=fixed_conc["L_T"],
        RNAP_T=fixed_conc["RNAP_T"],
        NTP_T=fixed_conc["NTP_T"],
        DFHBI_T=fixed_conc["DFHBI_T"],
    )
    y_fit = scale_factor * dr_fit["Fluor_endpoint_uM"]

    # ── Step 11: Compute covariance from Hessian ──
    eps = 1e-5
    hess_approx = np.zeros((n_params, n_params))
    f0 = sse_best

    for i in range(n_params):
        log_p_plus = log_p_best.copy()
        log_p_plus[i] += eps
        f_plus = _objective_dose_response(
            log_p_plus,
            param_names, x_data_um, y_data, params, titrant, endpoint_min,
            fixed_conc["DNA_T"], fixed_conc["TF_T"], fixed_conc["L_T"],
            fixed_conc["RNAP_T"], fixed_conc["NTP_T"], fixed_conc["DFHBI_T"],
        )

        for j in range(n_params):
            log_p_plus_plus = log_p_best.copy()
            log_p_plus_plus[i] += eps
            log_p_plus_plus[j] += eps
            f_plus_plus = _objective_dose_response(
                log_p_plus_plus,
                param_names, x_data_um, y_data, params, titrant, endpoint_min,
                fixed_conc["DNA_T"], fixed_conc["TF_T"], fixed_conc["L_T"],
                fixed_conc["RNAP_T"], fixed_conc["NTP_T"], fixed_conc["DFHBI_T"],
            )

            hess_approx[i, j] = (f_plus_plus - f_plus - f_plus + f0) / (eps ** 2)

    # Try to invert Hessian for covariance
    try:
        cov_approx = np.linalg.inv(hess_approx)
    except np.linalg.LinAlgError:
        cov_approx = np.eye(n_params) * np.inf
        logger.warning("Hessian not invertible; covariance set to large values.")

    return FitResult(
        fitted_params=fitted_params,
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r2,
        residuals=residuals,
        residual_std_error=residual_std_error,
        x_fit=x_fit,
        y_fit=y_fit,
        confidence_intervals=ci_dict,
        param_covariance=cov_approx,
        fitted_parameter_set=working_params,
        nfev=result_local.nfev,
        success=result_local.success,
        message=result_local.message,
    )


def fit_kinetics(
    time_min: np.ndarray,
    fluor_data: np.ndarray,
    params: ParameterSet,
    concentrations: Dict[str, float],
    param_names: Optional[List[str]] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    maxiter_global: int = 1000,
    maxiter_local: int = 500,
    atol_global: float = 1e-8,
    seed: int = 42,
    verbose: bool = False,
) -> FitResult:
    """Fit a full kinetic fluorescence trace.

    Parameters
    ----------
    time_min : array
        Time in minutes (1D array).
    fluor_data : array
        Fluorescence at each timepoint (a.u. or µM).
    params : ParameterSet
        Base parameter set.
    concentrations : dict
        Fixed concentrations: DNA_T, TF_T, L_T, RNAP_T, NTP_T, DFHBI_T (all in M).
    param_names : list of str, optional
        Parameters to fit. Default: ["k_tx", "k_fold", "k_rnap_inact", "scale_factor"]
    bounds : dict, optional
        Parameter bounds.
    maxiter_global : int
        Max iterations for global search (default: 1000).
    maxiter_local : int
        Max iterations for local refinement (default: 500).
    atol_global : float
        Absolute tolerance for global search (default: 1e-8).
    seed : int
        RNG seed (default: 42).
    verbose : bool
        Enable logging (default: False).

    Returns
    -------
    FitResult
        Fitted parameters, R², confidence intervals, etc.

    Notes
    -----
    - Input fluorescence should be in consistent units (a.u. or µM).
    - scale_factor maps model Fluor (M) to experimental units.
    """
    if verbose:
        logger.setLevel(logging.DEBUG)

    # ── Step 1: Prepare parameters ──
    if param_names is None:
        param_names = ["k_tx", "k_fold", "k_rnap_inact", "scale_factor"]

    if bounds is None:
        bounds = {
            pn: _DEFAULT_BOUNDS.get(pn, (1e-10, 1e5))
            for pn in param_names
        }

    # ── Step 2: Get initial guess in log space ──
    log_p0 = np.array([np.log10(getattr(params, pn)) for pn in param_names])
    log_bounds = np.array([
        (np.log10(bounds[pn][0]), np.log10(bounds[pn][1]))
        for pn in param_names
    ])

    # ── Step 3: Global optimization ──
    logger.info(f"Starting global optimization for kinetic fit...")
    result_global = differential_evolution(
        func=_objective_kinetics,
        bounds=log_bounds,
        args=(param_names, time_min, fluor_data, params, concentrations),
        seed=seed,
        maxiter=maxiter_global,
        tol=atol_global,
        atol=0,
        workers=1,
    )

    log_p_global = result_global.x
    sse_global = result_global.fun

    logger.info(f"Global opt converged: SSE = {sse_global:.6e}")

    # ── Step 4: Local optimization ──
    logger.info(f"Starting local optimization...")
    result_local = minimize(
        fun=_objective_kinetics,
        x0=log_p_global,
        args=(param_names, time_min, fluor_data, params, concentrations),
        method="L-BFGS-B",
        bounds=log_bounds,
        options={"maxiter": maxiter_local, "ftol": 1e-12},
    )

    log_p_best = result_local.x
    sse_best = result_local.fun

    logger.info(f"Local opt converged: SSE = {sse_best:.6e}")

    # ── Step 5: Extract fitted parameters ──
    p_best = 10.0 ** log_p_best
    fitted_params = dict(zip(param_names, p_best))

    # ── Step 6: Compute fitted model at original timepoints ──
    working_params = params.copy()
    for pn, pv in fitted_params.items():
        setattr(working_params, pn, pv)

    model = ROSALINDModel(working_params)
    result = model.simulate(
        DNA_T=concentrations.get("DNA_T"),
        TF_T=concentrations.get("TF_T"),
        L_T=concentrations.get("L_T", 0.0),
        RNAP_T=concentrations.get("RNAP_T"),
        NTP_T=concentrations.get("NTP_T"),
        DFHBI_T=concentrations.get("DFHBI_T"),
        t_end_min=time_min[-1],
        n_points=len(time_min),
    )

    y_model = result["Fluor_uM"]
    scale_factor = fitted_params.get("scale_factor", working_params.scale_factor)
    y_fit_data = scale_factor * y_model
    residuals = fluor_data - y_fit_data

    # ── Step 7: Compute goodness-of-fit ──
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((fluor_data - np.mean(fluor_data)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    n_obs = len(fluor_data)
    n_params = len(param_names)
    dof = n_obs - n_params
    if dof > 0:
        adjusted_r2 = 1.0 - (1 - r_squared) * (n_obs - 1) / dof
        residual_std_error = np.sqrt(ss_res / dof)
    else:
        adjusted_r2 = r_squared
        residual_std_error = np.sqrt(ss_res / max(1, dof))

    # ── Step 8: Compute confidence intervals ──
    ci_dict = compute_confidence_intervals(
        log_params=log_p_best,
        objective_func=_objective_kinetics,
        param_names=param_names,
        func_args=(param_names, time_min, fluor_data, params, concentrations),
        n_obs=n_obs,
        n_params=n_params,
    )

    # ── Step 9: Create smooth fitted curve ──
    time_fit = np.linspace(time_min.min(), time_min.max(), 300)
    result_fit = model.simulate(
        DNA_T=concentrations.get("DNA_T"),
        TF_T=concentrations.get("TF_T"),
        L_T=concentrations.get("L_T", 0.0),
        RNAP_T=concentrations.get("RNAP_T"),
        NTP_T=concentrations.get("NTP_T"),
        DFHBI_T=concentrations.get("DFHBI_T"),
        t_end_min=time_fit[-1],
        n_points=len(time_fit),
    )
    y_fit = scale_factor * result_fit["Fluor_uM"]

    # ── Step 10: Compute covariance from Hessian ──
    eps = 1e-5
    hess_approx = np.zeros((n_params, n_params))
    f0 = sse_best

    for i in range(n_params):
        log_p_plus = log_p_best.copy()
        log_p_plus[i] += eps
        f_plus = _objective_kinetics(
            log_p_plus, param_names, time_min, fluor_data, params, concentrations
        )

        for j in range(n_params):
            log_p_plus_plus = log_p_best.copy()
            log_p_plus_plus[i] += eps
            log_p_plus_plus[j] += eps
            f_plus_plus = _objective_kinetics(
                log_p_plus_plus,
                param_names, time_min, fluor_data, params, concentrations
            )

            hess_approx[i, j] = (f_plus_plus - f_plus - f_plus + f0) / (eps ** 2)

    try:
        cov_approx = np.linalg.inv(hess_approx)
    except np.linalg.LinAlgError:
        cov_approx = np.eye(n_params) * np.inf
        logger.warning("Hessian not invertible; covariance set to large values.")

    return FitResult(
        fitted_params=fitted_params,
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r2,
        residuals=residuals,
        residual_std_error=residual_std_error,
        x_fit=time_fit,
        y_fit=y_fit,
        confidence_intervals=ci_dict,
        param_covariance=cov_approx,
        fitted_parameter_set=working_params,
        nfev=result_local.nfev,
        success=result_local.success,
        message=result_local.message,
    )


# ═══════════════════════════════════════════════════════════════════════
# CONFIDENCE INTERVAL COMPUTATION
# ═══════════════════════════════════════════════════════════════════════

def compute_confidence_intervals(
    log_params: np.ndarray,
    objective_func: Callable,
    param_names: List[str],
    func_args: Tuple,
    n_obs: int,
    n_params: int,
    confidence_level: float = 0.95,
    eps: float = 1e-5,
) -> Dict[str, Tuple[float, float]]:
    """Compute approximate 95% confidence intervals from numerical Hessian.

    Uses the inverse Hessian at the optimum to estimate parameter uncertainties,
    then applies the t-distribution with appropriate degrees of freedom.

    Parameters
    ----------
    log_params : array
        Fitted parameters in log10 space.
    objective_func : callable
        Objective function (residual sum of squares).
    param_names : list of str
        Parameter names.
    func_args : tuple
        Arguments to pass to objective_func (after log_params).
    n_obs : int
        Number of observations.
    n_params : int
        Number of fitted parameters.
    confidence_level : float
        Confidence level (default: 0.95 for 95% CI).
    eps : float
        Finite-difference step (default: 1e-5).

    Returns
    -------
    ci_dict : dict
        {param_name: (lower_bound, upper_bound)} for each parameter.
    """
    dof = n_obs - n_params

    # Compute Hessian using finite differences
    hess = np.zeros((n_params, n_params))
    f0 = objective_func(log_params, *func_args)

    for i in range(n_params):
        log_p_plus = log_params.copy()
        log_p_plus[i] += eps
        f_plus = objective_func(log_p_plus, *func_args)

        for j in range(n_params):
            log_p_plus_plus = log_params.copy()
            log_p_plus_plus[i] += eps
            log_p_plus_plus[j] += eps
            f_plus_plus = objective_func(log_p_plus_plus, *func_args)

            hess[i, j] = (f_plus_plus - f_plus - f_plus + f0) / (eps ** 2)

    # Attempt to invert Hessian for covariance
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        # If inversion fails, return wide intervals
        ci_dict = {}
        for pname in param_names:
            ci_dict[pname] = (1e-15, 1e10)
        return ci_dict

    # Extract standard errors (in log space)
    se_log = np.sqrt(np.diag(cov))

    # t-critical value for two-tailed test
    t_crit = t_dist.ppf((1 + confidence_level) / 2, dof)

    # Compute CIs in log space, then convert back to linear space
    params_linear = 10.0 ** log_params

    ci_dict = {}
    for i, pname in enumerate(param_names):
        log_lower = log_params[i] - t_crit * se_log[i]
        log_upper = log_params[i] + t_crit * se_log[i]
        ci_dict[pname] = (10.0 ** log_lower, 10.0 ** log_upper)

    return ci_dict

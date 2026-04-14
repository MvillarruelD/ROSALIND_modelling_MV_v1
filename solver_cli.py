#!/usr/bin/env python3
"""
ROSALIND ODE — fast local solver
=================================
Fits mechanistic ODE parameters to dose-response or kinetic CSV data.
Runs the same two-phase (differential_evolution → L-BFGS-B) optimisation as
the Streamlit Solver tab, but with full multiprocessing (workers=-1) and no
browser overhead — typically 4–8× faster on a multi-core machine.

Usage
-----
  # Dose-response fit (ligand titration, 60 min endpoint):
  python solver_cli.py dose_response.csv \
      --kind dose-response --titrant ligand \
      --system TetR_tetracycline \
      --endpoint 60 --dna 25 --rnap 5 --ntp 2.85 --dfhbi 200 --tf 250 \
      --params K_D_L K_D_holo k_tx scale_factor \
      --out results/

  # Kinetic trace fit:
  python solver_cli.py kinetic.csv \
      --kind kinetic \
      --system TetR_tetracycline \
      --dna 25 --rnap 5 --ntp 2.85 --dfhbi 200 --tf 250 \
      --params k_tx k_fold k_rnap_inact scale_factor \
      --out results/

  # Quick demo with synthetic data (no CSV needed):
  python solver_cli.py --demo --kind dose-response --system TetR_tetracycline

Column conventions
------------------
  Dose-response CSV : concentration_uM, fluorescence  [, std, group]
  Kinetic CSV       : time_min, fluorescence
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.optimize import differential_evolution, minimize

# ── project imports ─────────────────────────────────────────────────────────
_here = Path(__file__).parent
sys.path.insert(0, str(_here.parent))

from rosalind_ode.parameters import get_system_params, list_systems
from rosalind_ode.model import ROSALINDModel
from rosalind_ode.fitting import (
    fit_dose_response as _fit_dr,
    fit_kinetics as _fit_kin,
    auto_detect_fit_params,
    _DEFAULT_BOUNDS,
)


# ═══════════════════════════════════════════════════════════════════════════
# FAST FITTING WRAPPERS — unlock workers=-1
# ═══════════════════════════════════════════════════════════════════════════

def _run_de(objective, log_bounds, args, maxiter, seed, workers):
    """Run differential_evolution with configurable workers."""
    result = differential_evolution(
        func=objective,
        bounds=log_bounds,
        args=args,
        seed=seed,
        maxiter=maxiter,
        tol=1e-8,
        atol=0,
        workers=workers,        # ← key difference vs Streamlit (workers=1)
        popsize=12,             # slightly smaller population → faster per iteration
        mutation=(0.5, 1.5),
        recombination=0.7,
        polish=False,
    )
    return result


def fit_dose_response_fast(
    x_data_um, y_data, params, titrant, endpoint_min,
    param_names=None, bounds=None, fixed_concentrations=None,
    maxiter_global=500, maxiter_local=500,
    workers=-1, seed=42, verbose=True,
):
    """
    Drop-in for rosalind_ode.fitting.fit_dose_response, but:
      - workers=-1  → uses all CPU cores in the global search
      - popsize=12  → slightly smaller than default 15 for speed
      - progress printed to stdout
    """
    from rosalind_ode.fitting import (
        _objective_dose_response,
        compute_confidence_intervals,
        FitResult,
    )

    if param_names is None:
        param_names, bounds = auto_detect_fit_params(titrant)
    elif bounds is None:
        bounds = {p: _DEFAULT_BOUNDS.get(p, (1e-12, 1e3)) for p in param_names}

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
        fixed_conc.setdefault("L_T", 0.0)

    log_bounds = np.array([
        (np.log10(bounds[p][0]), np.log10(bounds[p][1]))
        for p in param_names
    ])
    obj_args = (
        param_names, x_data_um, y_data, params, titrant, endpoint_min,
        fixed_conc["DNA_T"], fixed_conc["TF_T"], fixed_conc["L_T"],
        fixed_conc["RNAP_T"], fixed_conc["NTP_T"], fixed_conc["DFHBI_T"],
    )

    if verbose:
        print(f"  [1/2] Global search (DE, {maxiter_global} iter, "
              f"workers={workers}) …")
    t0 = time.perf_counter()
    res_global = _run_de(_objective_dose_response, log_bounds, obj_args,
                         maxiter_global, seed, workers)
    if verbose:
        print(f"        SSE={res_global.fun:.4e}  nfev={res_global.nfev}  "
              f"({time.perf_counter()-t0:.1f}s)")

    if verbose:
        print(f"  [2/2] Local refinement (L-BFGS-B, {maxiter_local} iter) …")
    t1 = time.perf_counter()
    res_local = minimize(
        fun=_objective_dose_response,
        x0=res_global.x,
        args=obj_args,
        method="L-BFGS-B",
        bounds=log_bounds,
        options={"maxiter": maxiter_local, "ftol": 1e-14, "gtol": 1e-10},
    )
    if verbose:
        print(f"        SSE={res_local.fun:.4e}  nfev={res_local.nfev}  "
              f"({time.perf_counter()-t1:.1f}s)")

    # Reconstruct FitResult manually (same logic as fitting.py)
    p_best = 10.0 ** res_local.x
    fitted_params_dict = dict(zip(param_names, p_best))
    working = params.copy()
    for k, v in fitted_params_dict.items():
        setattr(working, k, v)

    model = ROSALINDModel(working)
    x_m = x_data_um * 1e-6
    dr = model.dose_response(
        titrant=titrant, concentrations=x_m, endpoint_min=endpoint_min,
        DNA_T=fixed_conc["DNA_T"], TF_T=fixed_conc["TF_T"], L_T=fixed_conc["L_T"],
        RNAP_T=fixed_conc["RNAP_T"], NTP_T=fixed_conc["NTP_T"],
        DFHBI_T=fixed_conc["DFHBI_T"],
    )
    sf = fitted_params_dict.get("scale_factor", working.scale_factor)
    y_model_data = sf * dr["Fluor_endpoint_uM"]
    residuals = y_data - y_model_data

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_data - np.mean(y_data))**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    n, k = len(y_data), len(param_names)
    adj_r2 = 1.0 - (1 - r2) * (n - 1) / max(n - k, 1)
    rse = np.sqrt(ss_res / max(n - k, 1))

    # Smooth curve for plotting
    x_pos = x_data_um[x_data_um > 0]
    if len(x_pos):
        x_fit = np.logspace(np.log10(x_pos.min()), np.log10(x_data_um.max()), 300)
    else:
        x_fit = np.linspace(x_data_um.min(), x_data_um.max(), 300)
    dr_fit = model.dose_response(
        titrant=titrant, concentrations=x_fit*1e-6, endpoint_min=endpoint_min,
        DNA_T=fixed_conc["DNA_T"], TF_T=fixed_conc["TF_T"], L_T=fixed_conc["L_T"],
        RNAP_T=fixed_conc["RNAP_T"], NTP_T=fixed_conc["NTP_T"],
        DFHBI_T=fixed_conc["DFHBI_T"],
    )
    y_fit = sf * dr_fit["Fluor_endpoint_uM"]

    ci = compute_confidence_intervals(
        log_params=res_local.x,
        objective_func=_objective_dose_response,
        param_names=param_names,
        func_args=obj_args,
        n_obs=n, n_params=k,
    )

    return FitResult(
        fitted_params=fitted_params_dict,
        r_squared=r2,
        adjusted_r_squared=adj_r2,
        residuals=residuals,
        residual_std_error=rse,
        x_fit=x_fit,
        y_fit=y_fit,
        confidence_intervals=ci,
        param_covariance=np.eye(k),  # placeholder; full cov costly
        fitted_parameter_set=working,
        nfev=res_local.nfev + res_global.nfev,
        success=res_local.success,
        message=res_local.message,
    )


def fit_kinetics_fast(
    time_min, fluor_data, params, concentrations,
    param_names=None, bounds=None,
    maxiter_global=500, maxiter_local=500,
    workers=-1, seed=42, verbose=True,
):
    """
    Drop-in for rosalind_ode.fitting.fit_kinetics, but with workers=-1.
    """
    from rosalind_ode.fitting import (
        _objective_kinetics,
        compute_confidence_intervals,
        FitResult,
    )

    if param_names is None:
        param_names = ["k_tx", "k_fold", "k_rnap_inact", "scale_factor"]
    if bounds is None:
        bounds = {p: _DEFAULT_BOUNDS.get(p, (1e-10, 1e3)) for p in param_names}

    log_bounds = np.array([
        (np.log10(bounds[p][0]), np.log10(bounds[p][1]))
        for p in param_names
    ])
    obj_args = (param_names, time_min, fluor_data, params, concentrations)

    if verbose:
        print(f"  [1/2] Global search (DE, {maxiter_global} iter, "
              f"workers={workers}) …")
    t0 = time.perf_counter()
    res_global = _run_de(_objective_kinetics, log_bounds, obj_args,
                         maxiter_global, seed, workers)
    if verbose:
        print(f"        SSE={res_global.fun:.4e}  nfev={res_global.nfev}  "
              f"({time.perf_counter()-t0:.1f}s)")

    if verbose:
        print(f"  [2/2] Local refinement (L-BFGS-B, {maxiter_local} iter) …")
    t1 = time.perf_counter()
    res_local = minimize(
        fun=_objective_kinetics,
        x0=res_global.x,
        args=obj_args,
        method="L-BFGS-B",
        bounds=log_bounds,
        options={"maxiter": maxiter_local, "ftol": 1e-14, "gtol": 1e-10},
    )
    if verbose:
        print(f"        SSE={res_local.fun:.4e}  nfev={res_local.nfev}  "
              f"({time.perf_counter()-t1:.1f}s)")

    p_best = 10.0 ** res_local.x
    fitted_params_dict = dict(zip(param_names, p_best))
    working = params.copy()
    for k, v in fitted_params_dict.items():
        setattr(working, k, v)

    model = ROSALINDModel(working)
    sim = model.simulate(
        DNA_T=concentrations.get("DNA_T"), TF_T=concentrations.get("TF_T"),
        L_T=concentrations.get("L_T", 0.0), RNAP_T=concentrations.get("RNAP_T"),
        NTP_T=concentrations.get("NTP_T"), DFHBI_T=concentrations.get("DFHBI_T"),
        t_end_min=time_min[-1], n_points=len(time_min),
    )
    sf = fitted_params_dict.get("scale_factor", working.scale_factor)
    y_model_data = sf * sim["Fluor_uM"]
    residuals = fluor_data - y_model_data

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((fluor_data - np.mean(fluor_data))**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    n_obs, n_p = len(fluor_data), len(param_names)
    adj_r2 = 1.0 - (1 - r2) * (n_obs - 1) / max(n_obs - n_p, 1)
    rse = np.sqrt(ss_res / max(n_obs - n_p, 1))

    t_fit = np.linspace(time_min[0], time_min[-1], 300)
    sim_fit = model.simulate(
        DNA_T=concentrations.get("DNA_T"), TF_T=concentrations.get("TF_T"),
        L_T=concentrations.get("L_T", 0.0), RNAP_T=concentrations.get("RNAP_T"),
        NTP_T=concentrations.get("NTP_T"), DFHBI_T=concentrations.get("DFHBI_T"),
        t_end_min=t_fit[-1], n_points=300,
    )
    y_fit = sf * sim_fit["Fluor_uM"]

    ci = compute_confidence_intervals(
        log_params=res_local.x,
        objective_func=_objective_kinetics,
        param_names=param_names,
        func_args=obj_args,
        n_obs=n_obs, n_params=n_p,
    )

    return FitResult(
        fitted_params=fitted_params_dict,
        r_squared=r2,
        adjusted_r_squared=adj_r2,
        residuals=residuals,
        residual_std_error=rse,
        x_fit=t_fit,
        y_fit=y_fit,
        confidence_intervals=ci,
        param_covariance=np.eye(n_p),
        fitted_parameter_set=working,
        nfev=res_local.nfev + res_global.nfev,
        success=res_local.success,
        message=res_local.message,
    )


# ═══════════════════════════════════════════════════════════════════════════
# SYNTHETIC DEMO DATA
# ═══════════════════════════════════════════════════════════════════════════

def make_demo_dr(params, titrant, endpoint_min, fixed_conc):
    model = ROSALINDModel(params)
    x = np.logspace(-3, 2, 14)   # µM
    dr = model.dose_response(
        titrant=titrant, concentrations=x*1e-6, endpoint_min=endpoint_min,
        DNA_T=fixed_conc["DNA_T"], TF_T=fixed_conc["TF_T"], L_T=fixed_conc["L_T"],
        RNAP_T=fixed_conc["RNAP_T"], NTP_T=fixed_conc["NTP_T"],
        DFHBI_T=fixed_conc["DFHBI_T"],
    )
    rng = np.random.default_rng(0)
    y = dr["Fluor_endpoint_uM"]
    noise = rng.normal(0, 0.03 * np.max(y) + 1e-6, y.shape)
    return x, y + noise


def make_demo_kin(params, fixed_conc):
    model = ROSALINDModel(params)
    sim = model.simulate(
        DNA_T=fixed_conc["DNA_T"], TF_T=fixed_conc["TF_T"], L_T=fixed_conc["L_T"],
        RNAP_T=fixed_conc["RNAP_T"], NTP_T=fixed_conc["NTP_T"],
        DFHBI_T=fixed_conc["DFHBI_T"],
        t_end_min=120.0, n_points=25,
    )
    rng = np.random.default_rng(0)
    y = sim["Fluor_uM"]
    noise = rng.normal(0, 0.03 * np.max(y) + 1e-6, y.shape)
    return sim["time_min"], y + noise


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

def _plot_result(result, x_data, y_data, kind, x_label, title, out_path):
    fig, (ax_fit, ax_res) = plt.subplots(
        2, 1, figsize=(8, 7),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=False,
    )

    # ── fit panel ──
    ax_fit.scatter(x_data, y_data, color="#1a3a5c", s=55, zorder=5,
                   label="Data", edgecolors="white", linewidths=0.5)
    ax_fit.plot(result.x_fit, result.y_fit, color="#E15759", lw=2.5,
                label=f"Model fit  R²={result.r_squared:.4f}")
    ax_fit.set_ylabel("Fluorescence", fontsize=12)
    ax_fit.legend(fontsize=10)
    ax_fit.set_title(title, fontsize=13, fontweight="bold")
    ax_fit.grid(True, alpha=0.3)
    if kind == "dose-response":
        ax_fit.set_xscale("log")

    # ── residual panel ──
    ax_res.axhline(0, color="#888", lw=1.2, ls="--")
    ax_res.scatter(x_data, result.residuals, color="#59A14F", s=45,
                   edgecolors="white", linewidths=0.5)
    ax_res.set_xlabel(x_label, fontsize=12)
    ax_res.set_ylabel("y − ŷ", fontsize=11)
    ax_res.grid(True, alpha=0.3)
    if kind == "dose-response":
        ax_res.set_xscale("log")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"  Figure saved: {out_path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _print_results(result, param_names):
    print("\n" + "═" * 60)
    print(f"  R²         = {result.r_squared:.6f}")
    print(f"  Adj. R²    = {result.adjusted_r_squared:.6f}")
    print(f"  Resid. σ   = {result.residual_std_error:.4e}")
    print(f"  nfev       = {result.nfev}")
    print(f"  Converged  = {result.success}")
    print(f"  Message    = {result.message}")
    print("─" * 60)
    print(f"  {'Parameter':<18} {'Fitted':>14}  {'95% CI lower':>14}  {'95% CI upper':>14}")
    print("─" * 60)
    for p in param_names:
        v = result.fitted_params[p]
        ci = result.confidence_intervals.get(p, (float("nan"), float("nan")))
        ci_lo = f"{ci[0]:.3e}" if np.isfinite(ci[0]) else "    —"
        ci_hi = f"{ci[1]:.3e}" if np.isfinite(ci[1]) else "    —"
        print(f"  {p:<18} {v:>14.4e}  {ci_lo:>14}  {ci_hi:>14}")
    print("═" * 60)


def _save_json(result, param_names, out_path):
    data = {
        "r_squared": round(result.r_squared, 6),
        "adjusted_r_squared": round(result.adjusted_r_squared, 6),
        "residual_std_error": result.residual_std_error,
        "nfev": result.nfev,
        "converged": result.success,
        "parameters": {},
    }
    for p in param_names:
        ci = result.confidence_intervals.get(p, (None, None))
        data["parameters"][p] = {
            "value": result.fitted_params[p],
            "ci_95_lower": ci[0] if np.isfinite(ci[0]) else None,
            "ci_95_upper": ci[1] if np.isfinite(ci[1]) else None,
        }
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  JSON saved:  {out_path}")


def _save_fit_csv(result, out_path):
    df = pd.DataFrame({"x": result.x_fit, "y_fit": result.y_fit})
    df.to_csv(out_path, index=False)
    print(f"  CSV saved:   {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def build_parser():
    p = argparse.ArgumentParser(
        description="ROSALIND ODE — fast local parameter solver",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("csv", nargs="?", help="Input CSV file")
    p.add_argument("--demo", action="store_true",
                   help="Use synthetic demo data (ignores csv argument)")

    # Data type
    p.add_argument("--kind", choices=["dose-response", "kinetic"],
                   default="dose-response",
                   help="Type of data to fit")
    p.add_argument("--titrant", choices=["ligand", "tf", "dna", "rnap"],
                   default="ligand",
                   help="What is titrated on the x-axis (dose-response only)")

    # System
    p.add_argument("--system", default="TetR_tetracycline",
                   choices=list_systems(),
                   help="Base TF–ligand parameter set")

    # Fixed concentrations (all converted to M internally)
    p.add_argument("--dna",   type=float, default=25.0,  metavar="nM",
                   help="DNA template concentration (nM)")
    p.add_argument("--rnap",  type=float, default=5.0,   metavar="µM",
                   help="T7 RNAP concentration (µM)")
    p.add_argument("--ntp",   type=float, default=2.85,  metavar="mM",
                   help="NTP per base (mM); total NTP = 4 × value")
    p.add_argument("--dfhbi", type=float, default=200.0, metavar="µM",
                   help="DFHBI-1T concentration (µM)")
    p.add_argument("--tf",    type=float, default=None,  metavar="nM",
                   help="Fixed TF concentration (nM); uses system default if omitted")
    p.add_argument("--ligand",type=float, default=0.0,   metavar="µM",
                   help="Fixed ligand concentration (µM); used when titrant≠ligand")
    p.add_argument("--endpoint", type=float, default=60.0, metavar="min",
                   help="Endpoint time (min) — dose-response only")

    # Parameters to fit
    p.add_argument("--params", nargs="+", default=None,
                   metavar="PARAM",
                   help="Parameter names to float (auto-detected if omitted). "
                        "Options: " + " ".join(_DEFAULT_BOUNDS.keys()))

    # Optimiser settings
    p.add_argument("--global-iter", type=int, default=500, metavar="N",
                   help="Differential evolution max iterations")
    p.add_argument("--local-iter",  type=int, default=500, metavar="N",
                   help="L-BFGS-B max iterations")
    p.add_argument("--workers", type=int, default=-1,
                   help="CPU cores for DE (-1 = all available)")
    p.add_argument("--seed", type=int, default=42)

    # Output
    p.add_argument("--out", default=".", metavar="DIR",
                   help="Output directory for PNG, JSON, and CSV")
    p.add_argument("--prefix", default="fit",
                   help="Filename prefix for outputs")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip figure generation")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    # ── Load parameters ──────────────────────────────────────────────────
    params = get_system_params(args.system)

    tf_fix = (args.tf * 1e-9) if args.tf is not None else params.TF_T_default
    fixed_conc = {
        "DNA_T":   args.dna   * 1e-9,
        "TF_T":    tf_fix,
        "L_T":     args.ligand * 1e-6,
        "RNAP_T":  args.rnap  * 1e-6,
        "NTP_T":   args.ntp   * 4e-3,     # 4 NTPs × mM → M total
        "DFHBI_T": args.dfhbi * 1e-6,
    }

    # ── Load data ─────────────────────────────────────────────────────────
    print(f"\nROSALIND ODE Solver  ·  system={args.system}  ·  kind={args.kind}")
    print("─" * 60)

    if args.demo:
        print("  Using synthetic demo data (3% Gaussian noise).")
        if args.kind == "dose-response":
            x_data, y_data = make_demo_dr(params, args.titrant,
                                          args.endpoint, fixed_conc)
            print(f"  {len(x_data)} points, titrant={args.titrant}, "
                  f"endpoint={args.endpoint} min")
        else:
            x_data, y_data = make_demo_kin(params, fixed_conc)
            print(f"  {len(x_data)} points over {x_data[-1]:.0f} min")
    else:
        if args.csv is None:
            parser.error("Provide a CSV file or use --demo")
        df = pd.read_csv(args.csv)
        print(f"  Loaded {args.csv}  ({len(df)} rows, columns: {list(df.columns)})")

        def _find_col(keywords):
            for c in df.columns:
                if any(k in c.lower() for k in keywords):
                    return c
            return None

        if args.kind == "dose-response":
            xc = _find_col(["conc"])
            yc = _find_col(["fluor", "signal", "mean"])
            if xc is None or yc is None:
                parser.error(f"Need columns matching 'conc' and 'fluor/signal' "
                             f"in {args.csv}. Found: {list(df.columns)}")
            sub = df[[xc, yc]].dropna().astype(float)
            x_data = sub[xc].to_numpy()
            y_data = sub[yc].to_numpy()
            print(f"  x='{xc}' ({x_data.min():.3g}–{x_data.max():.3g} µM), "
                  f"y='{yc}'")
        else:
            xc = _find_col(["time"])
            yc = _find_col(["fluor", "signal", "mean"])
            if xc is None or yc is None:
                parser.error(f"Need columns matching 'time' and 'fluor/signal' "
                             f"in {args.csv}. Found: {list(df.columns)}")
            sub = df[[xc, yc]].dropna().astype(float)
            x_data = sub[xc].to_numpy()
            y_data = sub[yc].to_numpy()
            print(f"  t='{xc}' ({x_data[0]:.1f}–{x_data[-1]:.1f} min), "
                  f"y='{yc}'")

    # ── Determine parameters to fit ────────────────────────────────────────
    if args.params is None:
        if args.kind == "dose-response":
            param_names, bounds = auto_detect_fit_params(args.titrant)
        else:
            param_names = ["k_tx", "k_fold", "k_rnap_inact", "scale_factor"]
            bounds = {p: _DEFAULT_BOUNDS[p] for p in param_names}
        print(f"  Auto-detected params: {param_names}")
    else:
        param_names = args.params
        bounds = {p: _DEFAULT_BOUNDS.get(p, (1e-12, 1e3)) for p in param_names}
        print(f"  User-specified params: {param_names}")

    # ── Run fit ────────────────────────────────────────────────────────────
    print(f"\nOptimising …  (global={args.global_iter} iter, "
          f"local={args.local_iter} iter, workers={args.workers})")
    t_total = time.perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if args.kind == "dose-response":
            result = fit_dose_response_fast(
                x_data_um=x_data, y_data=y_data,
                params=params, titrant=args.titrant,
                endpoint_min=args.endpoint,
                param_names=param_names, bounds=bounds,
                fixed_concentrations=fixed_conc,
                maxiter_global=args.global_iter,
                maxiter_local=args.local_iter,
                workers=args.workers, seed=args.seed,
            )
        else:
            result = fit_kinetics_fast(
                time_min=x_data, fluor_data=y_data,
                params=params,
                concentrations=fixed_conc,
                param_names=param_names, bounds=bounds,
                maxiter_global=args.global_iter,
                maxiter_local=args.local_iter,
                workers=args.workers, seed=args.seed,
            )

    elapsed = time.perf_counter() - t_total
    print(f"\nTotal wall time: {elapsed:.1f} s")

    # ── Print results ──────────────────────────────────────────────────────
    _print_results(result, param_names)

    # ── Save outputs ───────────────────────────────────────────────────────
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pfx = f"{args.prefix}_{args.system}_{args.kind.replace('-','_')}"
    _save_json(result, param_names, out_dir / f"{pfx}.json")
    _save_fit_csv(result, out_dir / f"{pfx}_curve.csv")

    if not args.no_plot:
        x_lbl = ("Titrant (µM)" if args.kind == "dose-response" else "Time (min)")
        title = (f"{args.system.replace('_',' / ')}  ·  "
                 f"{'Dose–response' if args.kind=='dose-response' else 'Kinetic trace'}  ·  "
                 f"R²={result.r_squared:.4f}")
        _plot_result(result, x_data, y_data,
                     args.kind, x_lbl, title,
                     out_dir / f"{pfx}.png")


if __name__ == "__main__":
    # Multiprocessing safety on macOS / Windows (spawn start method)
    import multiprocessing
    multiprocessing.freeze_support()
    main()

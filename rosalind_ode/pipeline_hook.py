"""
Pipeline hook — integrates rosalind_ode with ivt_pipeline_v2.

Provides a thin wrapper that reads YAML configs and endpoint CSVs from the
existing pipeline, runs ODE-based fitting as an alternative to Hill fitting,
and outputs results in the same format.

Usage in YAML config
--------------------
Add to the analysis section:

    analysis:
      curve_model: ode_hybrid       # ← triggers this module
      ode_system: "SqrR_sulfide"    # which parameter set to start from
      ode_fit_params:               # optional: which params to fit
        - K_D_apo
        - k_tx
        - scale_factor
      ode_endpoint_hours: [1]       # endpoint for fitting

Usage from Python
-----------------
    from rosalind_ode.pipeline_hook import fit_from_pipeline

    results = fit_from_pipeline(
        config=config,          # from ivt_pipeline_v2 schema.build_config()
        endpoints_csv="output/endpoints.csv",
    )
"""

import os
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .parameters import ParameterSet, get_system_params, list_systems
from .model import ROSALINDModel
from .fitting import fit_dose_response, FitResult

logger = logging.getLogger(__name__)


def fit_from_pipeline(
    config: dict,
    endpoints_csv: str = None,
    endpoints_df: pd.DataFrame = None,
    output_dir: str = None,
) -> Dict[str, "FitResult"]:
    """Run ODE fitting on data from ivt_pipeline_v2.

    Parameters
    ----------
    config : dict
        Validated config from schema.build_config().
        Must contain 'curve_model': 'ode_hybrid' or 'ode_repression', etc.
        Optional keys:
          - 'ode_system' : str, system name for initial parameters
          - 'ode_fit_params' : list of parameter names to fit
          - 'ode_endpoint_hours' : list of hours for endpoint fitting
    endpoints_csv : str, optional
        Path to endpoints.csv from the pipeline.
    endpoints_df : DataFrame, optional
        Pre-loaded endpoints DataFrame.
    output_dir : str, optional
        Directory to save fit results. Defaults to config['output_dir'].

    Returns
    -------
    dict : {group_label: FitResult}
    """
    # Load endpoints
    if endpoints_df is None and endpoints_csv is not None:
        endpoints_df = pd.read_csv(endpoints_csv)
    if endpoints_df is None:
        raise ValueError("Provide endpoints_csv or endpoints_df")

    # Get configuration
    ode_system = config.get("ode_system", _guess_system(config))
    fit_param_names = config.get("ode_fit_params", None)
    endpoint_hours = config.get("ode_endpoint_hours",
                                config.get("endpoint_hours", [1]))

    # Determine titrant from pipeline config
    titrant = _determine_titrant(config)

    # Get initial parameters
    try:
        params = get_system_params(ode_system)
    except ValueError:
        logger.warning(f"System '{ode_system}' not found, using defaults")
        params = ParameterSet(name=ode_system)

    # Override defaults with experimental concentrations from config
    params = _apply_experimental_conditions(params, config)

    # Get grouped variants and condition details
    grouped = config.get("grouped_variants", {})
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    titration_name = config.get("titration_name")
    group_keys = list(grouped.keys())

    # Build group → (conc, condition_name) mapping
    group_conds = {}
    for i, cond in enumerate(conditions):
        detail = details[i] if i < len(details) else {}
        conc = detail.get(titration_name, 0)
        group_parts = [str(detail.get(gk, "")) for gk in group_keys]
        group_label = "_".join(group_parts) if group_parts else "all"
        group_conds.setdefault(group_label, []).append((conc, cond))

    # Fit each group at each endpoint
    all_fits = {}
    for hour in endpoint_hours:
        hour_data = endpoints_df[endpoints_df["hour"] == hour]
        if hour_data.empty:
            continue

        for group_label, cond_list in group_conds.items():
            x_vals = []
            y_vals = []
            for conc, cond_name in sorted(cond_list):
                row = hour_data[hour_data["condition"] == cond_name]
                if not row.empty:
                    x_vals.append(float(conc))
                    y_vals.append(float(row.iloc[0]["mean"]))

            if len(x_vals) < 3:
                logger.warning(
                    f"Skipping {group_label} h{hour}: only {len(x_vals)} points"
                )
                continue

            x_arr = np.array(x_vals)
            y_arr = np.array(y_vals)

            logger.info(
                f"  ODE fitting {group_label} h{hour}: "
                f"{len(x_arr)} points, titrant={titrant}"
            )

            try:
                fit = fit_dose_response(
                    x_data_uM=x_arr,
                    y_data=y_arr,
                    params=params.copy(),
                    titrant=titrant,
                    endpoint_min=hour * 60.0,
                    fit_param_names=fit_param_names,
                )
                fit_key = f"{group_label}_h{hour}"
                all_fits[fit_key] = fit

                logger.info(
                    f"    R² = {fit.r_squared:.4f}, "
                    f"params = {fit.fitted_params}"
                )
            except Exception as e:
                logger.error(f"    Fit failed for {group_label} h{hour}: {e}")

    # Save results
    if output_dir is None:
        output_dir = config.get("output_dir", ".")
    os.makedirs(output_dir, exist_ok=True)

    _save_ode_fit_results(all_fits, output_dir)

    return all_fits


def _determine_titrant(config: dict) -> str:
    """Determine titrant type from pipeline config."""
    titrated = config.get("titrated_block")
    if titrated is None:
        return "ligand"

    name = titrated["name"].lower()
    if name in ("transcription_factor", "tf", "repressor"):
        return "tf"
    elif name in ("inducer", "ligand", "metal"):
        return "ligand"
    elif name in ("dna", "template"):
        return "dna"
    elif name in ("polymerase", "rnap"):
        return "rnap"
    return "ligand"


def _guess_system(config: dict) -> str:
    """Try to guess the system name from experiment notes."""
    notes = config.get("experiment_notes", "").lower()
    blocks = config.get("blocks", [])

    # Check TF names in blocks
    for block in blocks:
        for reagent in block.get("reagents", []):
            rname = reagent.get("name", "").lower()
            if "tetr" in rname:
                return "TetR_tetracycline"
            elif "smtb" in rname:
                return "SmtB_zinc"
            elif "arsr" in rname:
                return "ArsR_arsenite"
            elif "sqrr" in rname:
                return "SqrR_sulfide"
            elif "cadc" in rname:
                return "CadC_lead"

    # Check notes
    if "tetr" in notes or "tetracycline" in notes:
        return "TetR_tetracycline"
    elif "smtb" in notes or "zinc" in notes:
        return "SmtB_zinc"
    elif "arsr" in notes or "arseni" in notes:
        return "ArsR_arsenite"
    elif "sqrr" in notes or "sulfide" in notes:
        return "SqrR_sulfide"
    elif "cadc" in notes or "lead" in notes:
        return "CadC_lead"

    return "ArsR_arsenite"  # fallback


def _apply_experimental_conditions(
    params: ParameterSet, config: dict
) -> ParameterSet:
    """Override default concentrations with values from experiment config."""
    # Extract DNA concentration from grouped/constant blocks
    for block in config.get("blocks", []):
        if block["name"] == "dna":
            templates = block.get("templates", [])
            if templates:
                target_nM = templates[0].get("target_nM", 25)
                params.DNA_T_default = target_nM * 1e-9

        elif block["name"] == "polymerase":
            reagents = block.get("reagents", [])
            if reagents:
                aim_uM = reagents[0].get("aim_uM", 5)
                params.RNAP_T_default = aim_uM * 1e-6

    # NTP from master mix components
    for block in config.get("blocks", []):
        if block["name"] == "master_mix":
            for comp in block.get("components", []):
                if "rntp" in comp.get("name", "").lower():
                    aim = comp.get("aim", 2.5)  # mM per NTP
                    params.NTP_T_default = aim * 4 * 1e-3  # 4 NTPs
                elif "dfhbi" in comp.get("name", "").lower():
                    aim = comp.get("aim", 0.020)  # mM
                    params.DFHBI_T_default = aim * 1e-3

    return params


def _save_ode_fit_results(fits: Dict[str, "FitResult"], output_dir: str):
    """Save ODE fit parameters to CSV."""
    rows = []
    for key, fit in fits.items():
        row = {
            "fit_key": key,
            "model": "ode_hybrid",
            "r2": fit.r_squared,
            "adj_r2": fit.adj_r_squared,
            "n_data": fit.n_data,
            "n_params": fit.n_params,
        }
        for pname, pval in fit.fitted_params.items():
            row[f"fit_{pname}"] = pval
            if fit.confidence_intervals and pname in fit.confidence_intervals:
                ci = fit.confidence_intervals[pname]
                row[f"ci_lo_{pname}"] = ci[0]
                row[f"ci_hi_{pname}"] = ci[1]
        rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        path = os.path.join(output_dir, "ode_fit_parameters.csv")
        df.to_csv(path, index=False)
        logger.info(f"  Saved ODE fit parameters: {path}")


# ── Convenience: check if config requests ODE fitting ──────────────

def is_ode_model(config: dict) -> bool:
    """Check if the config requests ODE-based fitting."""
    model = config.get("curve_model", "")
    return model.startswith("ode_")

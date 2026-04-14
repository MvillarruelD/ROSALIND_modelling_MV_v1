"""
Data analysis module for IVT experiments.

Handles smoothing, outlier detection, endpoint extraction, and orchestration
of the full analysis pipeline from kinetic CSVs to fitted results.
"""

import os
import glob
import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import openpyxl
from scipy.signal import savgol_filter
from scipy.stats import t as t_dist

from . import utils
from .parser import load_kinetic_csv
from .fitting import fit_curve, fit_curve_with_dropout, dynamic_range, fold_change

logger = logging.getLogger(__name__)


# ── Smoothing ────────────────────────────────────────────────────────────

def smooth_dataframe(df: pd.DataFrame, window: int = 11,
                     poly: int = 3) -> pd.DataFrame:
    """Apply Savitzky-Golay smoothing to all well columns.

    Preserves 'time_min' column unchanged.
    """
    out = df.copy()
    well_cols = [c for c in df.columns if c != "time_min"]
    for col in well_cols:
        vals = df[col].values
        valid = ~np.isnan(vals)
        if valid.sum() > window:
            smoothed = vals.copy()
            smoothed[valid] = savgol_filter(vals[valid], window, poly)
            out[col] = smoothed
    return out


# ── Outlier detection ────────────────────────────────────────────────────

def _grubbs_test(values: np.ndarray, alpha: float = 0.05) -> list:
    """Grubbs test for outliers. Returns indices of outliers."""
    if len(values) < 3:
        return []
    outliers = []
    working = values.copy()
    indices = list(range(len(values)))

    while len(working) >= 3:
        n = len(working)
        mean = np.mean(working)
        std = np.std(working, ddof=1)
        if std == 0:
            break

        diffs = np.abs(working - mean)
        max_idx = np.argmax(diffs)
        G = diffs[max_idx] / std

        # Critical value
        t_crit = t_dist.ppf(1 - alpha / (2 * n), n - 2)
        G_crit = ((n - 1) / np.sqrt(n)) * np.sqrt(t_crit**2 / (n - 2 + t_crit**2))

        if G > G_crit:
            outliers.append(indices[max_idx])
            working = np.delete(working, max_idx)
            indices.pop(max_idx)
        else:
            break

    return outliers


def _iqr_test(values: np.ndarray, factor: float = 1.5) -> list:
    """IQR-based outlier detection. Returns indices of outliers."""
    if len(values) < 4:
        return []
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return [i for i, v in enumerate(values) if v < lower or v > upper]


def identify_failed_wells(df: pd.DataFrame, assignment: dict,
                          endpoint_time_min: float,
                          pct_of_max: float = 10.0,
                          outlier_method: str = "grubbs",
                          alpha: float = 0.05) -> list:
    """Identify dead technical replicates within each condition.

    Logic — for each condition (= biological replicate group):
      1. Compute the endpoint value at the target time for each well.
      2. Find the maximum among the technical replicates.
      3. Flag any tech rep whose endpoint falls below ``pct_of_max`` %
         of that *within-condition* max.  This catches dead/failed wells
         without touching biologically low conditions (e.g. repressed
         wells in a repression curve).

    This is intentionally **not** a global threshold — it compares
    siblings only.  A fully repressed condition where all three reps
    read ~5 a.u. will keep all three wells because each rep is near the
    condition-level max.

    Parameters
    ----------
    df : DataFrame
        Kinetic data (time_min + well columns).
    assignment : dict
        {well: condition_name}
    endpoint_time_min : float
        Time in minutes at which to evaluate.
    pct_of_max : float
        A tech rep below this % of the per-condition max is flagged
        (default 10 %).
    outlier_method / alpha : unused, kept for API compat.

    Returns
    -------
    list of well names flagged as failed.
    """
    times = df["time_min"].values
    time_idx = np.argmin(np.abs(times - endpoint_time_min))

    # Endpoint value per well
    endpoint_vals = {}
    for well in df.columns:
        if well == "time_min" or well not in assignment:
            continue
        val = df[well].iloc[time_idx]
        if not np.isnan(val):
            endpoint_vals[well] = val

    if not endpoint_vals:
        return []

    # Group wells by condition
    cond_wells = {}
    for well, cond in assignment.items():
        if well in endpoint_vals:
            cond_wells.setdefault(cond, []).append(well)

    failed = []
    for cond, wells in cond_wells.items():
        if len(wells) < 2:
            continue
        vals = {w: endpoint_vals[w] for w in wells}
        cond_max = max(vals.values())
        if cond_max <= 0:
            continue  # all zeros — nothing to compare
        threshold = cond_max * pct_of_max / 100.0
        for w, v in vals.items():
            if v < threshold:
                failed.append(w)

    return list(set(failed))


# ── Endpoint extraction ──────────────────────────────────────────────────

def extract_endpoints(df: pd.DataFrame, assignment: dict,
                      endpoint_hours: list,
                      failed_wells: list = None) -> pd.DataFrame:
    """Extract endpoint values (mean ± std) per condition at specified hours.

    Parameters
    ----------
    df : DataFrame with time_min and well columns
    assignment : {well: condition_name}
    endpoint_hours : list of hours to extract
    failed_wells : wells to exclude

    Returns
    -------
    DataFrame with columns: condition, hour, mean, std, n, wells
    """
    if failed_wells is None:
        failed_wells = []

    times = df["time_min"].values
    rows = []

    for hour in endpoint_hours:
        target_min = hour * 60
        time_idx = np.argmin(np.abs(times - target_min))

        # Group wells by condition
        cond_vals = {}
        cond_wells_map = {}
        for well, cond in assignment.items():
            if well in failed_wells:
                continue
            if well not in df.columns:
                continue
            val = df[well].iloc[time_idx]
            if np.isnan(val):
                continue
            cond_vals.setdefault(cond, []).append(val)
            cond_wells_map.setdefault(cond, []).append(well)

        for cond in sorted(cond_vals.keys()):
            vals = np.array(cond_vals[cond])
            rows.append({
                "condition": cond,
                "hour": hour,
                "mean": round(np.mean(vals), 4),
                "std": round(np.std(vals, ddof=1) if len(vals) > 1 else 0, 4),
                "n": len(vals),
                "wells": ", ".join(cond_wells_map[cond]),
            })

    return pd.DataFrame(rows)


# ── Full analysis pipeline ───────────────────────────────────────────────

def run_analysis(config: dict, kinetic_csvs: list = None,
                 assignment: dict = None,
                 platemap_path: str = None) -> dict:
    """Run the full analysis pipeline on kinetic data.

    Parameters
    ----------
    config : dict
        Validated config from schema.build_config().
    kinetic_csvs : list of str, optional
        Paths to kinetic CSV files. Auto-discovers if None.
    assignment : dict, optional
        Well → condition mapping. Reads from platemap if None.
    platemap_path : str, optional
        Path to platemap .xlsx (used if assignment is None).

    Returns
    -------
    dict with:
        endpoints : DataFrame
        fits : dict {group: fit_result}
        failed_wells : list
        kinetic_data : dict {channel: DataFrame}
    """
    output_dir = config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # Load assignment from platemap if not provided
    if assignment is None and platemap_path:
        assignment = _load_assignment_from_platemap(platemap_path)

    if assignment is None:
        raise ValueError("No well assignment provided. Run planner first or provide platemap.")

    # Find kinetic CSVs
    if kinetic_csvs is None:
        kinetic_csvs = sorted(glob.glob(os.path.join(output_dir, "*_kinetic.csv")))

    if not kinetic_csvs:
        logger.warning("No kinetic CSV files found.")
        return {"endpoints": pd.DataFrame(), "fits": {}, "failed_wells": [],
                "kinetic_data": {}}

    # Process each channel
    kinetic_data = {}
    all_endpoints = []
    all_failed = []
    all_fits = {}

    for csv_path in kinetic_csvs:
        channel = os.path.basename(csv_path).replace("_kinetic.csv", "")
        logger.info(f"  Processing channel: {channel}")

        df = load_kinetic_csv(csv_path)

        # Smooth
        df_smooth = smooth_dataframe(
            df, window=config["smooth_window"], poly=config["smooth_poly"]
        )
        kinetic_data[channel] = df_smooth

        # Flag dead tech reps: per-condition comparison at each endpoint
        for hour in config["endpoint_hours"]:
            dead_wells = identify_failed_wells(
                df_smooth, assignment,
                endpoint_time_min=hour * 60,
                pct_of_max=config["failed_pct"],
            )
            all_failed.extend(dead_wells)
        all_failed = list(set(all_failed))

        # Extract endpoints
        endpoints = extract_endpoints(
            df_smooth, assignment, config["endpoint_hours"],
            failed_wells=all_failed,
        )
        endpoints["channel"] = channel
        all_endpoints.append(endpoints)

        # Fit curves per group
        if config["curve_model"] != "none" and config.get("titration_concs"):
            fits = _fit_per_group(endpoints, config)
            all_fits[channel] = fits

    # Combine endpoints
    if all_endpoints:
        combined_endpoints = pd.concat(all_endpoints, ignore_index=True)
    else:
        combined_endpoints = pd.DataFrame()

    # Save endpoints CSV
    if not combined_endpoints.empty:
        ep_path = os.path.join(output_dir, "endpoints.csv")
        combined_endpoints.to_csv(ep_path, index=False)
        logger.info(f"  Saved endpoints: {ep_path}")

    # Save fit parameters
    if all_fits:
        _save_fit_params(all_fits, output_dir)

    # Export endpoint data as .txt
    if not combined_endpoints.empty:
        export_endpoint_table(combined_endpoints, config, output_dir)

    return {
        "endpoints": combined_endpoints,
        "fits": all_fits,
        "failed_wells": all_failed,
        "kinetic_data": kinetic_data,
    }


# ── Private helpers ──────────────────────────────────────────────────────

def _load_assignment_from_platemap(platemap_path: str) -> dict:
    """Read well → condition assignment from platemap .xlsx."""
    wb = openpyxl.load_workbook(platemap_path, data_only=True, read_only=True)
    ws = wb["platemap"]
    assignment = {}

    for ri, row in enumerate(ws.iter_rows(min_row=3, values_only=True)):
        if ri >= len(utils.PLATE_ROWS):
            break
        row_letter = utils.PLATE_ROWS[ri]
        for col_idx, val in enumerate(row[1:], start=1):  # skip row label
            if val and isinstance(val, str) and val.strip():
                well = f"{row_letter}{col_idx}"
                assignment[well] = val.strip()

    wb.close()
    return assignment


def _fit_per_group(endpoints: pd.DataFrame, config: dict) -> dict:
    """Fit curves for each group in the endpoint data.

    Groups are determined by the grouped block variants.
    """
    fits = {}
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name")
    details = config.get("condition_details", [])
    conditions = config.get("conditions", [])

    if not titration_name or not details:
        return fits

    # Build group → conditions mapping
    group_keys = list(grouped.keys())
    group_conds = {}  # {group_label: [(conc, condition_name), ...]}

    for i, cond in enumerate(conditions):
        detail = details[i] if i < len(details) else {}
        conc = detail.get(titration_name, 0)

        # Build group label from grouped variants
        group_parts = [str(detail.get(gk, "")) for gk in group_keys]
        group_label = "_".join(group_parts) if group_parts else "all"

        group_conds.setdefault(group_label, []).append((conc, cond))

    # Fit each group at each endpoint hour
    for hour in config["endpoint_hours"]:
        hour_data = endpoints[endpoints["hour"] == hour]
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
                continue

            # Apply manual pre-drops from config["drop_points"]
            manual_drop_concs = set(config.get("drop_points", {}).get(group_label, []))
            manual_dropped = []
            if manual_drop_concs:
                x_filt, y_filt = [], []
                for xv, yv in zip(x_vals, y_vals):
                    if any(abs(xv - mc) < 1e-9 for mc in manual_drop_concs):
                        manual_dropped.append((xv, yv))
                    else:
                        x_filt.append(xv)
                        y_filt.append(yv)
                x_vals, y_vals = x_filt, y_filt

            if len(x_vals) < 3:
                continue

            result = fit_curve_with_dropout(
                np.array(x_vals), np.array(y_vals),
                model=config["curve_model"],
                r2_threshold=config["r2_threshold"],
                max_drop=config.get("max_drop_points", 3),
                min_points=config.get("min_fit_points", 5),
            )
            result["group"] = group_label
            result["hour"] = hour
            result["x_data"] = x_vals
            result["y_data"] = y_vals
            result["manual_dropped_points"] = manual_dropped

            fits[f"{group_label}_h{hour}"] = result

    return fits


def _save_fit_params(all_fits: dict, output_dir: str):
    """Save fit parameters to CSV."""
    rows = []
    for channel, channel_fits in all_fits.items():
        for key, fit in channel_fits.items():
            if fit["params"] is None:
                continue
            dropped = fit.get("dropped_points", [])
            row = {
                "channel": channel,
                "group": fit.get("group", ""),
                "hour": fit.get("hour", ""),
                "model": fit["model"],
                "r2": fit["r2"],
                "fit_ok": fit["fit_ok"],
                "n_dropped": len(dropped),
                "dropped_x": "; ".join(f"{p[0]:.4g}" for p in dropped) if dropped else "",
            }
            row.update(fit["params"])
            rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        path = os.path.join(output_dir, "fit_parameters.csv")
        df.to_csv(path, index=False)
        logger.info(f"  Saved fit parameters: {path}")


def export_endpoint_table(endpoints: pd.DataFrame, config: dict,
                          output_dir: str):
    """Export endpoint data as tab-delimited .txt for easy downstream analysis.

    For each endpoint hour and channel, produces a table with:
      Column 1: x-axis value (concentration)
      Then for each group/curve: MEAN, SD, N

    File: ``endpoint_data_h{hour}.txt``
    """
    os.makedirs(output_dir, exist_ok=True)
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name")
    group_keys = list(grouped.keys())

    if not titration_name or not details:
        return

    # Build group → (conc, condition) mapping
    group_conds = {}
    for i, cond in enumerate(conditions):
        detail = details[i] if i < len(details) else {}
        conc = detail.get(titration_name, 0)
        group_parts = [str(detail.get(gk, "")) for gk in group_keys]
        group_label = "_".join(group_parts) if group_parts else "all"
        group_conds.setdefault(group_label, []).append((conc, cond))

    channels = endpoints["channel"].unique() if "channel" in endpoints.columns else [""]

    for channel in channels:
        ch_data = endpoints
        if channel and "channel" in endpoints.columns:
            ch_data = endpoints[endpoints["channel"] == channel]

        for hour in config["endpoint_hours"]:
            hour_data = ch_data[ch_data["hour"] == hour]
            if hour_data.empty:
                continue

            # Collect unique concentrations (sorted)
            all_concs = sorted(set(
                float(details[i].get(titration_name, 0))
                for i in range(len(conditions)) if i < len(details)
            ))
            group_labels = sorted(group_conds.keys())

            # Build header
            header_parts = [f"{titration_name}_uM"]
            for gl in group_labels:
                header_parts.extend([f"{gl}_mean", f"{gl}_sd", f"{gl}_n"])
            header = "\t".join(header_parts)

            # Build rows
            lines = [header]
            for conc in all_concs:
                row_parts = [f"{conc:g}"]
                for gl in group_labels:
                    # Find the condition matching this group + conc
                    match = None
                    for c, cond_name in group_conds.get(gl, []):
                        if float(c) == float(conc):
                            match = cond_name
                            break
                    if match:
                        row = hour_data[hour_data["condition"] == match]
                        if not row.empty:
                            row_parts.append(f"{row.iloc[0]['mean']:.4f}")
                            row_parts.append(f"{row.iloc[0]['std']:.4f}")
                            row_parts.append(f"{row.iloc[0]['n']}")
                        else:
                            row_parts.extend(["", "", ""])
                    else:
                        row_parts.extend(["", "", ""])
                lines.append("\t".join(row_parts))

            safe_ch = channel.replace("/", "_").replace(" ", "_")
            suffix = f"_{safe_ch}" if safe_ch else ""
            path = os.path.join(output_dir, f"endpoint_data_h{hour}{suffix}.txt")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            logger.info(f"  Saved endpoint table: {path}")

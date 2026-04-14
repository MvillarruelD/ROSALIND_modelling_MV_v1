"""
Multi-replicate aggregation module for IVT Pipeline v2.

Combines endpoint data from multiple biological replicates of the same
experiment, computing cross-replicate means, SEM/SD, and generating
overlay plots with error bars and aggregated heatmaps.

Usage via CLI:
    python -m ivt_pipeline_v2 multirep experiment.yaml

Usage via Python:
    from ivt_pipeline_v2.multirep import run_multirep
    result = run_multirep(config, replicates)
"""

import os
import re
import copy
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import utils
from .schema import load_config
from .parser import process_file, load_kinetic_csv
from .analysis import (
    smooth_dataframe,
    identify_failed_wells,
    extract_endpoints,
    _load_assignment_from_platemap,
)
from .fitting import fit_curve, fit_curve_with_dropout
from .plotting import GROUP_COLORS, HEATMAP_CMAP, _format_log_xaxis, _endpoint_ylabel, _apply_norm
import matplotlib.ticker as ticker

logger = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": ["Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ═════════════════════════════════════════════════════════════════════════
# ═══ REPLICATE LOADING ═══
# ═════════════════════════════════════════════════════════════════════════

def load_replicate(rep_dict: dict, config: dict) -> dict:
    """Load a single biological replicate and extract endpoints.

    Parameters
    ----------
    rep_dict : dict with keys:
        label       : str — replicate identifier (e.g., "rep_a")
        raw_files   : list of str — raw plate reader export paths
        platemap    : str, optional — platemap path (default: auto from config)
        plate_region: str, optional — override plate region
    config : dict — validated experiment config

    Returns
    -------
    dict with keys:
        label       : str
        endpoints   : DataFrame (condition, hour, mean, std, n, wells, channel)
        kinetic_data: dict {channel: DataFrame}
        assignment  : dict {well: condition}
        failed_wells: list
        warnings    : list of str
    """
    label = rep_dict["label"]
    raw_files = rep_dict.get("raw_files", [])
    pm_path = rep_dict.get("platemap")
    warnings = []

    # Load assignment
    if pm_path:
        assignment = _load_assignment_from_platemap(pm_path)
    else:
        # Try default platemap
        eid = config["experiment_id"]
        default_pm = f"experiment_platemap_{eid}.xlsx"
        if os.path.isfile(default_pm):
            assignment = _load_assignment_from_platemap(default_pm)
        else:
            warnings.append(f"[{label}] No platemap found")
            assignment = {}

    # Parse raw files
    reader = config.get("plate_reader", "auto")
    output_dir = f"output_{label}"
    os.makedirs(output_dir, exist_ok=True)

    kinetic_csvs = []
    for xlsx in raw_files:
        if not os.path.isfile(xlsx):
            warnings.append(f"[{label}] Raw file not found: {xlsx}")
            continue
        results = process_file(xlsx, output_dir=output_dir, reader=reader)
        kinetic_csvs.extend(results)

    if not kinetic_csvs:
        # Try to find existing kinetic CSVs
        import glob
        existing = sorted(glob.glob(os.path.join(output_dir, "*_kinetic.csv")))
        kinetic_csvs = [(p, os.path.basename(p).replace("_kinetic.csv", ""))
                        for p in existing]

    # Process each channel
    kinetic_data = {}
    all_endpoints = []
    all_failed = []

    for csv_path, channel in kinetic_csvs:
        df = load_kinetic_csv(csv_path)
        df_smooth = smooth_dataframe(
            df, window=config["smooth_window"], poly=config["smooth_poly"]
        )
        kinetic_data[channel] = df_smooth

        # Identify failed wells
        for hour in config["endpoint_hours"]:
            failed = identify_failed_wells(
                df_smooth, assignment,
                endpoint_time_min=hour * 60,
                pct_of_max=config["failed_pct"],
                outlier_method=config["outlier_method"],
                alpha=config["outlier_alpha"],
            )
            all_failed.extend(failed)

        all_failed = list(set(all_failed))

        # Extract endpoints
        endpoints = extract_endpoints(
            df_smooth, assignment, config["endpoint_hours"],
            failed_wells=all_failed,
        )
        endpoints["channel"] = channel
        endpoints["replicate"] = label
        all_endpoints.append(endpoints)

    if all_endpoints:
        combined = pd.concat(all_endpoints, ignore_index=True)
    else:
        combined = pd.DataFrame()

    return {
        "label": label,
        "endpoints": combined,
        "kinetic_data": kinetic_data,
        "assignment": assignment,
        "failed_wells": all_failed,
        "warnings": warnings,
    }


# ═════════════════════════════════════════════════════════════════════════
# ═══ AGGREGATION ═══
# ═════════════════════════════════════════════════════════════════════════

def aggregate_replicates(rep_results: list, config: dict,
                         error_mode: str = "SEM") -> pd.DataFrame:
    """Aggregate endpoint data across biological replicates.

    For each condition × hour × channel, computes:
      - grand_mean: mean of replicate means
      - grand_std:  SD across replicate means
      - grand_sem:  SEM across replicate means
      - n_reps:     number of replicates contributing
      - per_rep:    dict {label: mean} for each replicate

    Parameters
    ----------
    rep_results : list of dicts from load_replicate()
    config : validated experiment config
    error_mode : "SEM" or "SD"

    Returns
    -------
    DataFrame with aggregated statistics
    """
    # Collect all endpoint data
    all_data = []
    for rep in rep_results:
        if rep["endpoints"].empty:
            continue
        for _, row in rep["endpoints"].iterrows():
            all_data.append({
                "condition": row["condition"],
                "hour": row["hour"],
                "channel": row.get("channel", ""),
                "replicate": rep["label"],
                "mean": row["mean"],
                "std": row["std"],
                "n": row["n"],
            })

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data)

    # Group by condition × hour × channel, aggregate across replicates
    rows = []
    for (cond, hour, channel), grp in df.groupby(["condition", "hour", "channel"]):
        rep_means = grp["mean"].values
        n_reps = len(rep_means)

        grand_mean = np.mean(rep_means)
        grand_std = np.std(rep_means, ddof=1) if n_reps > 1 else 0.0
        grand_sem = grand_std / np.sqrt(n_reps) if n_reps > 1 else 0.0

        error = grand_sem if error_mode == "SEM" else grand_std

        per_rep = {row["replicate"]: row["mean"]
                   for _, row in grp.iterrows()}

        rows.append({
            "condition": cond,
            "hour": hour,
            "channel": channel,
            "grand_mean": round(grand_mean, 4),
            "grand_std": round(grand_std, 4),
            "grand_sem": round(grand_sem, 4),
            "error": round(error, 4),
            "n_reps": n_reps,
            "per_rep": per_rep,
        })

    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════
# ═══ MULTI-REP PLOTTING ═══
# ═════════════════════════════════════════════════════════════════════════

def plot_multirep_endpoints(agg_df: pd.DataFrame, config: dict,
                            output_dir: str = None):
    """Plot aggregated dose-response/repression curves with error bars.

    One figure per hour × channel, with one curve per grouped variant.
    """
    if agg_df.empty:
        return
    if output_dir is None:
        output_dir = config.get("mr_output_dir",
                                f"output_{config['experiment_id']}_multirep")
    os.makedirs(output_dir, exist_ok=True)

    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name")
    group_keys = list(grouped.keys())
    curve_model = config.get("curve_model", "none")
    dpi = config.get("dpi", 300)
    formats = config.get("export_formats", ["png"])

    for (hour, channel), hour_grp in agg_df.groupby(["hour", "channel"]):
        if curve_model == "none":
            _plot_multirep_bars(hour_grp, config, hour, channel,
                                output_dir, dpi, formats)
        else:
            _plot_multirep_curves(hour_grp, config, hour, channel,
                                  output_dir, dpi, formats)


def _plot_multirep_curves(hour_grp, config, hour, channel,
                           output_dir, dpi, formats):
    """Scatter + fit with cross-replicate error bars.

    Supports normalization (none / mef / max), smart point-dropping,
    actual-value x-axis ticks, and individual per-group plots.
    """
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name")
    group_keys = list(grouped.keys())
    curve_model = config.get("curve_model", "none")
    mef_cal = config.get("mef_calibration")
    normalize = config.get("normalize", "none")

    # Map conditions to their details
    cond_to_detail = {}
    for i, cond in enumerate(conditions):
        if i < len(details):
            cond_to_detail[cond] = details[i]

    # Group by grouped variant (raw values)
    group_data = {}
    for _, row in hour_grp.iterrows():
        cond = row["condition"]
        detail = cond_to_detail.get(cond, {})
        group_parts = [str(detail.get(gk, "")) for gk in group_keys]
        group_label = "_".join(group_parts) if group_parts else "all"
        conc = float(detail.get(titration_name, 0)) if titration_name else 0

        group_data.setdefault(group_label, {"x": [], "y": [], "err": [],
                                            "n_reps": []})
        group_data[group_label]["x"].append(conc)
        group_data[group_label]["y"].append(float(row["grand_mean"]))
        group_data[group_label]["err"].append(float(row["error"]))
        group_data[group_label]["n_reps"].append(int(row["n_reps"]))

    # Sort each group by x
    for gl, gd in group_data.items():
        order = np.argsort(gd["x"])
        for k in ("x", "y", "err", "n_reps"):
            gd[k] = [gd[k][i] for i in order]

    # Per-group normalization factor
    norm_factors = {}
    for gl, gd in group_data.items():
        if normalize == "mef" and mef_cal:
            norm_factors[gl] = mef_cal
        elif normalize == "max":
            ref = max(gd["y"]) if gd["y"] else 1.0
            norm_factors[gl] = 1.0 / ref if ref > 0 else 1.0
        else:
            norm_factors[gl] = None

    # ── Fit curves on RAW data (before normalization) ────────────
    all_fits = {}
    for group_label, gd in group_data.items():
        x = np.array(gd["x"])
        y = np.array(gd["y"])

        # Apply manual pre-drops from config["drop_points"]
        manual_drop_concs = set(config.get("drop_points", {}).get(group_label, []))
        manual_dropped = []
        if manual_drop_concs:
            keep_mask = np.array([
                not any(abs(xi - mc) < 1e-9 for mc in manual_drop_concs)
                for xi in x
            ])
            manual_dropped = [(xi, yi) for xi, yi, k in zip(x, y, keep_mask) if not k]
            x, y = x[keep_mask], y[keep_mask]

        mask_pos = x > 0
        if mask_pos.sum() >= 3 and curve_model != "none":
            fit_result = fit_curve_with_dropout(
                x, y, model=curve_model,
                r2_threshold=config.get("r2_threshold", 0.95),
                max_drop=config.get("max_drop_points", 3),
                min_points=config.get("min_fit_points", 5),
            )
            fit_result["manual_dropped_points"] = manual_dropped
            all_fits[group_label] = fit_result

    # ── Overlay figure ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))

    for gi, (group_label, gd) in enumerate(sorted(group_data.items())):
        color = GROUP_COLORS[gi % len(GROUP_COLORS)]
        nf = norm_factors[group_label]
        x = np.array(gd["x"])
        y = _apply_norm(gd["y"], nf)
        err = _apply_norm(gd["err"], nf)

        # Remove auto- and manually-dropped points from overlay
        fit = all_fits.get(group_label)
        dropped_xs = set()
        if fit:
            for p in fit.get("dropped_points", []):
                dropped_xs.add(round(p[0], 8))
            for p in fit.get("manual_dropped_points", []):
                dropped_xs.add(round(p[0], 8))
        keep = np.array([round(xi, 8) not in dropped_xs for xi in x])

        x_k, y_k, err_k = x[keep], y[keep], err[keep]
        mask_pos = x_k > 0
        ax.errorbar(x_k[mask_pos], y_k[mask_pos], yerr=err_k[mask_pos],
                     fmt="o", color=color, markersize=6,
                     capsize=3, linewidth=1.5, label=group_label)

        if (~mask_pos).any():
            x_min_pos = x_k[mask_pos].min() if mask_pos.any() else 1
            ax.errorbar([x_min_pos / 5] * (~mask_pos).sum(),
                         y_k[~mask_pos], yerr=err_k[~mask_pos],
                         fmt="s", color=color, markersize=5,
                         capsize=3, alpha=0.6)

        # Overlay fit
        if fit and fit.get("fit_ok") and len(fit.get("x_fit", [])) > 0:
            y_fit = _apply_norm(fit["y_fit"], nf)
            ax.plot(fit["x_fit"], y_fit, "-",
                     color=color, linewidth=1.5, alpha=0.7)
            params = fit["params"]
            if params:
                key_p = "ec50" if "ec50" in params else "ic50"
                ann = f"R²={fit['r2']:.3f}, {key_p}={params[key_p]:.3f}"
                ax.annotate(ann, xy=(0.02, 0.98 - gi * 0.06),
                             xycoords="axes fraction", fontsize=7,
                             color=color, va="top")

    ax.set_xscale("log")
    _format_log_xaxis(ax, group_data)
    ax.set_xlabel(f"{titration_name} concentration (µM)")
    ax.set_ylabel(_endpoint_ylabel(config))

    n_reps = hour_grp["n_reps"].max()
    error_label = "SEM" if config.get("mr_error_mode", "SEM") == "SEM" else "SD"
    model_label = curve_model.replace("_", " ").title()
    ax.set_title(f"Multi-rep @ {hour}h — {model_label}  "
                  f"(n={n_reps}, error={error_label})"
                  + (f"\n[{channel}]" if channel else ""))
    ax.legend(fontsize=9)

    fig.tight_layout()
    for fmt in formats:
        safe_ch = channel.replace("/", "_").replace(" ", "_")
        path = os.path.join(output_dir,
                             f"multirep_endpoint_h{hour}_{safe_ch}.{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved multirep endpoint: hour={hour}")

    # ── Individual per-group figures ─────────────────────────────
    for gi, (group_label, gd) in enumerate(sorted(group_data.items())):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        color = GROUP_COLORS[gi % len(GROUP_COLORS)]
        nf = norm_factors[group_label]
        x = np.array(gd["x"])
        y = _apply_norm(gd["y"], nf)
        err = _apply_norm(gd["err"], nf)

        mask_pos = x > 0
        ax.errorbar(x[mask_pos], y[mask_pos], yerr=err[mask_pos],
                     fmt="o", color=color, markersize=6,
                     capsize=3, label=group_label)
        if (~mask_pos).any():
            x_min_pos = x[mask_pos].min() if mask_pos.any() else 1
            ax.errorbar([x_min_pos / 5] * (~mask_pos).sum(),
                         y[~mask_pos], yerr=err[~mask_pos],
                         fmt="s", color=color, markersize=5,
                         capsize=3, alpha=0.6)

        fit = all_fits.get(group_label)
        if fit:
            # Auto-dropped: red X
            dropped = fit.get("dropped_points", [])
            if dropped:
                dx = [p[0] for p in dropped]
                dy = _apply_norm([p[1] for p in dropped], nf)
                ax.scatter(dx, dy, marker="x", color="red", s=80,
                           zorder=5, linewidths=2, label="auto-dropped")
            # Manually dropped: gray X
            manual_dropped = fit.get("manual_dropped_points", [])
            if manual_dropped:
                mdx = [p[0] for p in manual_dropped]
                mdy = _apply_norm([p[1] for p in manual_dropped], nf)
                ax.scatter(mdx, mdy, marker="x", color="gray", s=80,
                           zorder=5, linewidths=2, label="manual-dropped")
            if fit.get("fit_ok") and len(fit.get("x_fit", [])) > 0:
                y_fit = _apply_norm(fit["y_fit"], nf)
                ax.plot(fit["x_fit"], y_fit, "-", color=color,
                        linewidth=2, alpha=0.8)
                params = fit["params"]
                if params:
                    key_p = "ec50" if "ec50" in params else "ic50"
                    ann = f"R²={fit['r2']:.3f}, {key_p}={params[key_p]:.3f}"
                    n_drop = len(dropped) + len(manual_dropped)
                    if n_drop:
                        ann += f", dropped {n_drop}pts"
                    ax.annotate(ann, xy=(0.05, 0.95),
                                xycoords="axes fraction", fontsize=8,
                                color=color, va="top", ha="left",
                                bbox=dict(boxstyle="round,pad=0.3",
                                          facecolor="white", alpha=0.7))

        ax.set_xscale("log")
        _format_log_xaxis(ax, {group_label: gd})
        ax.set_xlabel(f"{titration_name} concentration (µM)")
        ax.set_ylabel(_endpoint_ylabel(config))
        ax.set_title(f"Multi-rep @ {hour}h — {group_label}"
                      + (f" [{channel}]" if channel else ""))
        fig.tight_layout()
        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir,
                                 f"multirep_endpoint_h{hour}_{group_label}_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    # Save fit parameters
    if all_fits:
        fit_rows = []
        for grp, fit in all_fits.items():
            if fit["params"]:
                dropped = fit.get("dropped_points", [])
                row = {"group": grp, "hour": hour, "channel": channel,
                       "model": fit["model"], "r2": fit["r2"],
                       "fit_ok": fit["fit_ok"],
                       "n_dropped": len(dropped),
                       "dropped_x": "; ".join(f"{p[0]:.4g}" for p in dropped) if dropped else ""}
                row.update(fit["params"])
                fit_rows.append(row)
        if fit_rows:
            pd.DataFrame(fit_rows).to_csv(
                os.path.join(output_dir, f"multirep_fit_h{hour}.csv"),
                index=False)


def _plot_multirep_bars(hour_grp, config, hour, channel,
                         output_dir, dpi, formats):
    """Grouped bar chart for categorical multi-rep experiments."""
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    grouped = config.get("grouped_variants", {})
    group_keys = list(grouped.keys())

    fig, ax = plt.subplots(figsize=(10, 5))

    cond_to_detail = {}
    for i, cond in enumerate(conditions):
        if i < len(details):
            cond_to_detail[cond] = details[i]

    if len(group_keys) >= 2:
        primary_key = group_keys[0]
        secondary_key = group_keys[1]
        primary_vals = grouped[primary_key]
        secondary_vals = grouped[secondary_key]
        n_groups = len(secondary_vals)
        n_bars = len(primary_vals)
        width = 0.8 / n_bars
        x_pos = np.arange(n_groups)

        for pi, pval in enumerate(primary_vals):
            means, errs = [], []
            for sval in secondary_vals:
                for _, row in hour_grp.iterrows():
                    detail = cond_to_detail.get(row["condition"], {})
                    if (detail.get(primary_key) == pval and
                            detail.get(secondary_key) == sval):
                        means.append(float(row["grand_mean"]))
                        errs.append(float(row["error"]))
                        break
                else:
                    means.append(0)
                    errs.append(0)

            color = GROUP_COLORS[pi % len(GROUP_COLORS)]
            ax.bar(x_pos + pi * width, means, width, yerr=errs,
                    label=pval, color=color, capsize=3, alpha=0.8)

        ax.set_xticks(x_pos + width * (n_bars - 1) / 2)
        ax.set_xticklabels(secondary_vals, rotation=45, ha="right")
        ax.legend(title=primary_key)
    else:
        means, errs, labels = [], [], []
        for _, row in hour_grp.iterrows():
            means.append(float(row["grand_mean"]))
            errs.append(float(row["error"]))
            labels.append(row["condition"])
        colors = [GROUP_COLORS[i % len(GROUP_COLORS)] for i in range(len(means))]
        ax.bar(range(len(means)), means, yerr=errs, color=colors,
                capsize=3, alpha=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    n_reps = hour_grp["n_reps"].max()
    error_label = "SEM" if config.get("mr_error_mode", "SEM") == "SEM" else "SD"
    ax.set_ylabel("Signal (a.u.)")
    ax.set_title(f"Multi-rep @ {hour}h  (n={n_reps}, error={error_label})"
                  + (f"  [{channel}]" if channel else ""))

    fig.tight_layout()
    for fmt in formats:
        safe_ch = channel.replace("/", "_").replace(" ", "_")
        path = os.path.join(output_dir, f"multirep_bar_h{hour}_{safe_ch}.{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved multirep bar chart: hour={hour}")


def plot_multirep_heatmap(agg_df: pd.DataFrame, config: dict,
                           output_dir: str = None):
    """Heatmap of aggregated endpoint values."""
    if agg_df.empty:
        return
    if output_dir is None:
        output_dir = config.get("mr_output_dir",
                                f"output_{config['experiment_id']}_multirep")
    os.makedirs(output_dir, exist_ok=True)

    grouped = config.get("grouped_variants", {})
    group_keys = list(grouped.keys())
    titration_name = config.get("titration_name")
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    dpi = config.get("dpi", 300)
    formats = config.get("export_formats", ["png"])

    cond_to_detail = {}
    for i, cond in enumerate(conditions):
        if i < len(details):
            cond_to_detail[cond] = details[i]

    for (hour, channel), hour_grp in agg_df.groupby(["hour", "channel"]):
        # Determine matrix axes
        if group_keys and titration_name:
            row_labels = grouped[group_keys[0]]
            col_labels = [str(c) for c in config.get("titration_concs", [])]
        elif len(group_keys) >= 2:
            row_labels = grouped[group_keys[0]]
            col_labels = grouped[group_keys[1]]
        else:
            continue

        matrix = np.full((len(row_labels), len(col_labels)), np.nan)

        for _, row in hour_grp.iterrows():
            detail = cond_to_detail.get(row["condition"], {})
            if group_keys and titration_name:
                r_val = str(detail.get(group_keys[0], ""))
                c_val = str(detail.get(titration_name, ""))
            elif len(group_keys) >= 2:
                r_val = str(detail.get(group_keys[0], ""))
                c_val = str(detail.get(group_keys[1], ""))
            else:
                continue

            if r_val in row_labels and c_val in col_labels:
                ri = row_labels.index(r_val)
                ci = col_labels.index(c_val)
                matrix[ri, ci] = float(row["grand_mean"])

        fig, ax = plt.subplots(
            figsize=(max(6, len(col_labels) * 0.8),
                     max(3, len(row_labels) * 0.6)))
        im = ax.imshow(matrix, cmap=HEATMAP_CMAP, aspect="auto")
        plt.colorbar(im, ax=ax, label="Signal (a.u.)")

        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=9)

        for ri in range(len(row_labels)):
            for ci in range(len(col_labels)):
                val = matrix[ri, ci]
                if not np.isnan(val):
                    text_color = ("white" if val > np.nanmax(matrix) * 0.6
                                  else "black")
                    ax.text(ci, ri, f"{val:.0f}", ha="center", va="center",
                            fontsize=7, color=text_color)

        n_reps = hour_grp["n_reps"].max()
        ax.set_title(f"Multi-rep heatmap @ {hour}h (n={n_reps})"
                      + (f"  [{channel}]" if channel else ""))
        fig.tight_layout()

        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir,
                                 f"multirep_heatmap_h{hour}_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved multirep heatmap: hour={hour}")


def plot_replicate_overlay(rep_results: list, config: dict,
                            output_dir: str = None):
    """Overlay kinetic traces from each replicate for visual comparison."""
    if output_dir is None:
        output_dir = config.get("mr_output_dir",
                                f"output_{config['experiment_id']}_multirep")
    os.makedirs(output_dir, exist_ok=True)

    conditions = config.get("conditions", [])
    grouped = config.get("grouped_variants", {})
    group_keys = list(grouped.keys())
    dpi = config.get("dpi", 300)
    formats = config.get("export_formats", ["png"])

    # One figure per channel, overlay all replicates
    # Collect all channels
    all_channels = set()
    for rep in rep_results:
        all_channels.update(rep["kinetic_data"].keys())

    for channel in sorted(all_channels):
        fig, ax = plt.subplots(figsize=(8, 5))

        for ri, rep in enumerate(rep_results):
            df = rep["kinetic_data"].get(channel)
            if df is None:
                continue

            assignment = rep["assignment"]
            times = df["time_min"].values / 60  # hours

            # Plot each well, colored by replicate
            color = GROUP_COLORS[ri % len(GROUP_COLORS)]
            plotted_label = False
            for well in df.columns:
                if well == "time_min" or well not in assignment:
                    continue
                label = rep["label"] if not plotted_label else None
                ax.plot(times, df[well].values, color=color,
                         alpha=0.3, linewidth=0.5, label=label)
                plotted_label = True

        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Signal (a.u.)")
        ax.set_title(f"Replicate overlay [{channel}]")
        ax.legend(fontsize=9)

        fig.tight_layout()
        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir,
                                 f"multirep_overlay_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved replicate overlay: {channel}")


# ═════════════════════════════════════════════════════════════════════════
# ═══ DATA EXPORT ═══
# ═════════════════════════════════════════════════════════════════════════

def export_multirep_table(agg_df: pd.DataFrame, config: dict,
                          output_dir: str):
    """Export aggregated multi-rep endpoint data as tab-delimited .txt.

    For each hour × channel, one file with columns:
      concentration | group1_mean | group1_sd | group1_n | group2_mean | ...
    """
    if agg_df.empty:
        return

    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name")
    group_keys = list(grouped.keys())

    if not titration_name or not details:
        return

    cond_to_detail = {}
    for i, cond in enumerate(conditions):
        if i < len(details):
            cond_to_detail[cond] = details[i]

    for (hour, channel), hour_grp in agg_df.groupby(["hour", "channel"]):
        # Map conditions to groups + concentrations
        group_conds = {}
        for _, row in hour_grp.iterrows():
            cond = row["condition"]
            detail = cond_to_detail.get(cond, {})
            group_parts = [str(detail.get(gk, "")) for gk in group_keys]
            group_label = "_".join(group_parts) if group_parts else "all"
            conc = float(detail.get(titration_name, 0)) if titration_name else 0
            group_conds.setdefault(group_label, {})[conc] = row

        all_concs = sorted(set(
            float(details[i].get(titration_name, 0))
            for i in range(len(conditions)) if i < len(details)
        ))
        group_labels = sorted(group_conds.keys())

        header_parts = [f"{titration_name}_uM"]
        for gl in group_labels:
            header_parts.extend([f"{gl}_mean", f"{gl}_sd", f"{gl}_n_reps"])
        header = "\t".join(header_parts)

        lines = [header]
        for conc in all_concs:
            row_parts = [f"{conc:g}"]
            for gl in group_labels:
                data = group_conds.get(gl, {}).get(conc)
                if data is not None:
                    row_parts.append(f"{data['grand_mean']:.4f}")
                    row_parts.append(f"{data['grand_std']:.4f}")
                    row_parts.append(f"{data['n_reps']}")
                else:
                    row_parts.extend(["", "", ""])
            lines.append("\t".join(row_parts))

        safe_ch = channel.replace("/", "_").replace(" ", "_")
        suffix = f"_{safe_ch}" if safe_ch else ""
        path = os.path.join(output_dir, f"multirep_data_h{hour}{suffix}.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        logger.info(f"  Saved multirep data table: {path}")


# ═════════════════════════════════════════════════════════════════════════
# ═══ MAIN ENTRY POINT ═══
# ═════════════════════════════════════════════════════════════════════════

def run_multirep(config: dict, replicates: list,
                  error_mode: str = "SEM") -> dict:
    """Run full multi-replicate analysis.

    Parameters
    ----------
    config : dict — validated experiment config
    replicates : list of dicts, each with:
        label     : str
        raw_files : list of str
        platemap  : str, optional
    error_mode : "SEM" or "SD"

    Returns
    -------
    dict with:
        rep_results  : list of per-replicate dicts
        aggregated   : DataFrame of aggregated statistics
        output_dir   : str
    """
    eid = config["experiment_id"]
    output_dir = config.get("mr_output_dir", f"output_{eid}_multirep")
    os.makedirs(output_dir, exist_ok=True)

    config["mr_error_mode"] = error_mode

    print(f"\n  Multi-replicate analysis: {len(replicates)} replicates")
    print(f"  Error mode: {error_mode}")
    print(f"  Output: {os.path.abspath(output_dir)}/")

    # Load each replicate
    rep_results = []
    for rep_dict in replicates:
        print(f"\n  Loading [{rep_dict['label']}] ...")
        result = load_replicate(rep_dict, config)
        for w in result["warnings"]:
            print(f"    WARNING: {w}")
        n_ep = len(result["endpoints"])
        n_ch = len(result["kinetic_data"])
        print(f"    {n_ep} endpoint rows, {n_ch} channel(s)")
        rep_results.append(result)

    if not rep_results:
        print("  No replicates loaded.")
        return {"rep_results": [], "aggregated": pd.DataFrame(),
                "output_dir": output_dir}

    # Aggregate
    print(f"\n  Aggregating across {len(rep_results)} replicates...")
    agg_df = aggregate_replicates(rep_results, config, error_mode=error_mode)

    if not agg_df.empty:
        # Report coverage
        for hour in config["endpoint_hours"]:
            hour_data = agg_df[agg_df["hour"] == hour]
            n_conds = len(hour_data)
            n_good = (hour_data["n_reps"] >= 2).sum()
            print(f"    {hour}h: {n_conds} conditions, "
                  f"{n_good} with ≥2 replicates")

        # Save aggregated CSV
        save_cols = ["condition", "hour", "channel", "grand_mean",
                     "grand_std", "grand_sem", "error", "n_reps"]
        agg_df[save_cols].to_csv(
            os.path.join(output_dir, "multirep_aggregated.csv"), index=False)

    # Export data tables
    if not agg_df.empty:
        export_multirep_table(agg_df, config, output_dir=output_dir)

    # Generate plots
    print(f"\n  Generating plots...")
    plot_multirep_endpoints(agg_df, config, output_dir=output_dir)
    plot_multirep_heatmap(agg_df, config, output_dir=output_dir)
    plot_replicate_overlay(rep_results, config, output_dir=output_dir)

    n_plots = len([f for f in os.listdir(output_dir)
                   if f.endswith((".png", ".svg"))])
    print(f"\n  {n_plots} figures saved to {os.path.abspath(output_dir)}/")

    return {
        "rep_results": rep_results,
        "aggregated": agg_df,
        "output_dir": output_dir,
    }

"""
Visualization module for IVT experiments.

Generates kinetic traces, endpoint dose-response/repression curves,
and heatmaps. Adapts plot type based on experiment configuration.
"""

import os
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap

logger = logging.getLogger(__name__)

# ── Plot style ───────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": ["Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "legend.title_fontsize": 10,
})

# Wong colorblind-safe palette (8 distinct colors)
GROUP_COLORS = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#000000",  # black
]

# Bright green-scale colormap for heatmaps
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "ivt_green", ["#FFFFFF", "#E8F5E9", "#81C784", "#43A047", "#2E7D32"]
)


# ── Kinetic traces ───────────────────────────────────────────────────────

def plot_kinetics(kinetic_df: pd.DataFrame, assignment: dict,
                  config: dict, channel: str = "",
                  failed_wells: list = None,
                  output_dir: str = None):
    """Plot kinetic traces grouped by condition.

    Produces one figure per grouped variant (e.g., per DNA operator),
    with traces colored by titration concentration.
    """
    if failed_wells is None:
        failed_wells = []
    if output_dir is None:
        output_dir = config.get("output_dir", "output")
    os.makedirs(output_dir, exist_ok=True)

    times = kinetic_df["time_min"].values / 60  # hours
    conditions = config["conditions"]
    details = config["condition_details"]
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name")

    # Group conditions by grouped variant
    group_keys = list(grouped.keys())
    groups = {}  # {group_label: [(conc_or_label, wells), ...]}

    cond_wells = {}
    for well, cond in assignment.items():
        if well in failed_wells or well not in kinetic_df.columns:
            continue
        cond_wells.setdefault(cond, []).append(well)

    for i, cond in enumerate(conditions):
        detail = details[i] if i < len(details) else {}
        group_parts = [str(detail.get(gk, "")) for gk in group_keys]
        group_label = "_".join(group_parts) if group_parts else "all"

        conc_label = str(detail.get(titration_name, "")) if titration_name else cond
        wells = cond_wells.get(cond, [])

        groups.setdefault(group_label, []).append((conc_label, wells, cond))

    # ── Y-axis transform (MEF / normalization) ────────────────────
    mef_cal = config.get("mef_calibration")         # fluorescence → µM FITC
    normalize = config.get("normalize", "none")      # "none", "mef", "max"

    def _transform_y(y_arr, ref_max=None):
        """Apply MEF or max-normalization to a y array."""
        y = np.asarray(y_arr, dtype=float)
        if normalize == "mef" and mef_cal:
            return y * mef_cal
        elif normalize == "max" and ref_max and ref_max > 0:
            return y / ref_max
        return y

    def _ylabel():
        if normalize == "mef" and mef_cal:
            return "Signal (µM eq. FITC)"
        elif normalize == "max":
            return "Normalized signal"
        return "Signal (a.u.)"

    # Plot each group — mean ± SD with shaded fill
    dpi = config.get("dpi", 300)
    formats = config.get("export_formats", ["png"])

    # Pre-compute per-group ref_max for normalization
    group_ref_max = {}
    if normalize == "max":
        for group_label, entries in groups.items():
            # ref_max = highest mean across conditions (typically the zero-TF condition)
            best = 0
            for _, wells, _ in entries:
                if wells:
                    mean_trace = np.nanmean(
                        np.column_stack([kinetic_df[w].values for w in wells]),
                        axis=1,
                    )
                    best = max(best, np.nanmax(mean_trace))
            group_ref_max[group_label] = best

    for group_label, entries in groups.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        ref_max = group_ref_max.get(group_label)

        n_entries = len(entries)
        cmap = plt.cm.viridis
        colors = [cmap(i / max(n_entries - 1, 1)) for i in range(n_entries)]

        for idx, (conc_label, wells, cond) in enumerate(entries):
            color = colors[idx]
            if not wells:
                continue
            traces = np.column_stack([kinetic_df[w].values for w in wells])
            mean_y = _transform_y(np.nanmean(traces, axis=1), ref_max)
            std_y  = _transform_y(np.nanstd(traces, axis=1, ddof=1) if traces.shape[1] > 1 else np.zeros(len(mean_y)), ref_max)
            # For normalized std, divide by same ref_max (already done via transform)
            if normalize == "max" and ref_max and ref_max > 0:
                # std was already divided by ref_max via _transform_y, but that's wrong —
                # we need raw std / ref_max.  Re-compute:
                raw_std = np.nanstd(traces, axis=1, ddof=1) if traces.shape[1] > 1 else np.zeros(len(mean_y))
                std_y = raw_std / ref_max

            ax.plot(times, mean_y, color=color, linewidth=1.5, label=conc_label)
            ax.fill_between(times, mean_y - std_y, mean_y + std_y,
                            color=color, alpha=0.2)

        ax.set_xlabel("Time (hours)")
        ax.set_ylabel(_ylabel())
        ax.set_title(f"Kinetics — {group_label}" +
                      (f" [{channel}]" if channel else ""))
        ax.legend(title=titration_name or "Condition",
                  bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

        fig.tight_layout()
        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir,
                                f"kinetics_{group_label}_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved kinetics: {group_label}")

    # Overlay: one line per group (average of all concentrations within group)
    if len(groups) > 1:
        fig, ax = plt.subplots(figsize=(8, 5))

        for gi, (group_label, entries) in enumerate(sorted(groups.items())):
            group_color = GROUP_COLORS[gi % len(GROUP_COLORS)]
            ref_max = group_ref_max.get(group_label)

            for idx, (conc_label, wells, cond) in enumerate(entries):
                if not wells:
                    continue
                traces = np.column_stack([kinetic_df[w].values for w in wells])
                mean_y = _transform_y(np.nanmean(traces, axis=1), ref_max)
                alpha_val = 0.4 + (0.5 * idx / max(len(entries) - 1, 1))
                label = group_label if idx == 0 else None
                ax.plot(times, mean_y, color=group_color,
                        alpha=alpha_val, linewidth=0.9, label=label)

        ax.set_xlabel("Time (hours)")
        ax.set_ylabel(_ylabel())
        ax.set_title(f"Kinetics Overlay" +
                      (f" [{channel}]" if channel else ""))
        ax.legend(title="Group", fontsize=9)

        fig.tight_layout()
        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir, f"kinetics_overlay_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved kinetics overlay")


# ── Endpoint dose-response / repression curves ──────────────────────────

def plot_endpoints(endpoints_df: pd.DataFrame, fits: dict,
                   config: dict, channel: str = "",
                   output_dir: str = None):
    """Plot endpoint scatter with curve fits.

    For titration experiments: scatter + Hill fit per group.
    For selectivity: grouped bar chart.
    """
    if output_dir is None:
        output_dir = config.get("output_dir", "output")
    os.makedirs(output_dir, exist_ok=True)

    curve_model = config.get("curve_model", "none")
    dpi = config.get("dpi", 300)
    formats = config.get("export_formats", ["png"])

    if curve_model == "none":
        _plot_bar_chart(endpoints_df, config, channel, output_dir, dpi, formats)
        return

    _plot_dose_response(endpoints_df, fits, config, channel,
                        output_dir, dpi, formats)


def _format_log_xaxis(ax, group_data):
    """Set x-axis ticks to show actual data concentrations on a log scale.

    Collects all unique positive x-values across groups, uses them as major
    ticks with nicely formatted labels, and adds minor ticks between decades.
    """
    all_x = set()
    for gd in group_data.values():
        for v in gd["x"]:
            if v > 0:
                all_x.add(float(v))
    if not all_x:
        return

    all_x = sorted(all_x)

    # Use actual data values as major ticks
    ax.set_xticks(all_x)
    labels = []
    for v in all_x:
        if v >= 1:
            labels.append(f"{v:g}")
        elif v >= 0.01:
            labels.append(f"{v:.3g}")
        else:
            labels.append(f"{v:.1e}")
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    # Minor ticks: 2-9 within each decade
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=50))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

    # Pad limits slightly
    ax.set_xlim(min(all_x) * 0.5, max(all_x) * 2)


def _endpoint_ylabel(config):
    """Return y-axis label for endpoint plots based on normalization."""
    normalize = config.get("normalize", "none")
    if normalize == "mef" and config.get("mef_calibration"):
        return "Signal (µM eq. FITC)"
    elif normalize == "max":
        return "Normalized signal"
    return "Signal (a.u.)"


def _apply_norm(val, factor):
    """Multiply scalar or array by normalization factor."""
    out = np.asarray(val, dtype=float)
    if factor is not None and factor != 1.0:
        out = out * factor
    return out


def _plot_dose_response(endpoints_df, fits, config, channel,
                        output_dir, dpi, formats):
    """Scatter + Hill curve fit for titration experiments."""
    grouped = config.get("grouped_variants", {})
    titration_name = config.get("titration_name", "concentration")
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    group_keys = list(grouped.keys())

    mef_cal = config.get("mef_calibration")
    normalize = config.get("normalize", "none")

    for hour in config["endpoint_hours"]:
        hour_data = endpoints_df[
            (endpoints_df["hour"] == hour) &
            (endpoints_df["channel"] == channel if "channel" in endpoints_df.columns else True)
        ]
        if hour_data.empty:
            continue

        # Group data points (raw values first)
        group_data = {}
        for i, cond in enumerate(conditions):
            detail = details[i] if i < len(details) else {}
            group_parts = [str(detail.get(gk, "")) for gk in group_keys]
            group_label = "_".join(group_parts) if group_parts else "all"
            conc = float(detail.get(titration_name, 0))

            row = hour_data[hour_data["condition"] == cond]
            if not row.empty:
                group_data.setdefault(group_label, {"x": [], "y": [], "err": []})
                group_data[group_label]["x"].append(conc)
                group_data[group_label]["y"].append(float(row.iloc[0]["mean"]))
                group_data[group_label]["err"].append(float(row.iloc[0]["std"]))

        # Compute per-group normalization factor
        norm_factors = {}
        for gl, gd in group_data.items():
            if normalize == "mef" and mef_cal:
                norm_factors[gl] = mef_cal
            elif normalize == "max":
                ref = max(gd["y"]) if gd["y"] else 1.0
                norm_factors[gl] = 1.0 / ref if ref > 0 else 1.0
            else:
                norm_factors[gl] = None

        # ── Overlay figure ───────────────────────────────────────
        fig, ax = plt.subplots(figsize=(7, 5))

        for gi, (group_label, gd) in enumerate(sorted(group_data.items())):
            color = GROUP_COLORS[gi % len(GROUP_COLORS)]
            nf = norm_factors[group_label]
            x = np.array(gd["x"])
            y = _apply_norm(gd["y"], nf)
            err = _apply_norm(gd["err"], nf)

            # Remove auto- and manually-dropped points from overlay
            fit_key = f"{group_label}_h{hour}"
            channel_fits = fits.get(channel, {})
            fit = channel_fits.get(fit_key)
            dropped_xs = set()
            if fit:
                for p in fit.get("dropped_points", []):
                    dropped_xs.add(round(p[0], 8))
                for p in fit.get("manual_dropped_points", []):
                    dropped_xs.add(round(p[0], 8))
            keep = np.array([round(xi, 8) not in dropped_xs for xi in x])

            x_k, y_k, err_k = x[keep], y[keep], err[keep]

            # Scatter with error bars
            ax.errorbar(x_k[x_k > 0], y_k[x_k > 0], yerr=err_k[x_k > 0],
                        fmt="o", color=color, markersize=6,
                        capsize=3, label=group_label)
            # Plot zero point separately
            if 0 in x_k:
                zero_idx = np.where(x_k == 0)[0]
                pos_x = x_k[x_k > 0]
                zero_x_pos = pos_x.min() / 5 if len(pos_x) > 0 else 0.001
                ax.errorbar([zero_x_pos] * len(zero_idx),
                            y_k[zero_idx], yerr=err_k[zero_idx],
                            fmt="s", color=color, markersize=5,
                            capsize=3, alpha=0.6)

            # Overlay fit
            if fit:
                if fit.get("fit_ok") and len(fit.get("x_fit", [])) > 0:
                    y_fit = _apply_norm(fit["y_fit"], nf)
                    ax.plot(fit["x_fit"], y_fit, "-", color=color,
                            linewidth=1.5, alpha=0.7)
                    params = fit["params"]
                    if params:
                        key_param = "ec50" if "ec50" in params else "ic50"
                        ann = f"R²={fit['r2']:.3f}, {key_param}={params[key_param]:.2f}"
                        ax.annotate(ann, xy=(0.02, 0.98 - gi * 0.06),
                                    xycoords="axes fraction", fontsize=7,
                                    color=color, va="top")

        ax.set_xscale("log")
        _format_log_xaxis(ax, group_data)
        ax.set_xlabel(f"{titration_name} concentration (µM)")
        ax.set_ylabel(_endpoint_ylabel(config))

        model_label = config["curve_model"].replace("_", " ").title()
        ax.set_title(f"Endpoint @ {hour}h — {model_label}" +
                      (f" [{channel}]" if channel else ""))
        ax.legend(fontsize=9)

        fig.tight_layout()
        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir,
                                f"endpoint_h{hour}_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved endpoint plot: hour={hour}")

        # Create individual per-group figures
        for gi, (group_label, gd) in enumerate(sorted(group_data.items())):
            fig, ax = plt.subplots(figsize=(6, 4.5))
            color = GROUP_COLORS[gi % len(GROUP_COLORS)]
            nf = norm_factors[group_label]
            x = np.array(gd["x"])
            y = _apply_norm(gd["y"], nf)
            err = _apply_norm(gd["err"], nf)

            # Scatter with error bars
            ax.errorbar(x[x > 0], y[x > 0], yerr=err[x > 0],
                        fmt="o", color=color, markersize=6,
                        capsize=3, label=group_label)
            # Plot zero point separately
            if 0 in x:
                zero_idx = np.where(x == 0)[0]
                pos_x = x[x > 0]
                zero_x_pos = pos_x.min() / 5 if len(pos_x) > 0 else 0.001
                ax.errorbar([zero_x_pos] * len(zero_idx),
                            y[zero_idx], yerr=err[zero_idx],
                            fmt="s", color=color, markersize=5,
                            capsize=3, alpha=0.6)

            # Overlay fit and mark dropped points
            fit_key = f"{group_label}_h{hour}"
            channel_fits = fits.get(channel, {})
            n_points = len(y)
            if fit_key in channel_fits:
                fit = channel_fits[fit_key]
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
                        key_param = "ec50" if "ec50" in params else "ic50"
                        ann = f"R²={fit['r2']:.3f}, {key_param}={params[key_param]:.2f}"
                        n_drop = len(dropped) + len(manual_dropped)
                        if n_drop:
                            ann += f", dropped {n_drop}pts"
                        ax.annotate(ann, xy=(0.05, 0.95),
                                    xycoords="axes fraction", fontsize=8,
                                    color=color, va="top", ha="left",
                                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
                    else:
                        ax.annotate(f"R²={fit['r2']:.3f}", xy=(0.05, 0.95),
                                    xycoords="axes fraction", fontsize=8,
                                    color=color, va="top", ha="left",
                                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
                else:
                    ann = f"fit failed (R²={fit['r2']:.3f})"
                    ax.annotate(ann, xy=(0.05, 0.95),
                                xycoords="axes fraction", fontsize=8,
                                color="red", va="top", ha="left",
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
            else:
                ax.annotate(f"n={n_points}", xy=(0.05, 0.95),
                            xycoords="axes fraction", fontsize=8,
                            color=color, va="top", ha="left",
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

            ax.set_xscale("log")
            _format_log_xaxis(ax, {group_label: gd})
            ax.set_xlabel(f"{titration_name} concentration (µM)")
            ax.set_ylabel(_endpoint_ylabel(config))

            model_label = config["curve_model"].replace("_", " ").title()
            ax.set_title(f"Endpoint @ {hour}h — {group_label} — {model_label}" +
                          (f" [{channel}]" if channel else ""))

            fig.tight_layout()
            for fmt in formats:
                safe_ch = channel.replace("/", "_").replace(" ", "_")
                safe_group = group_label.replace("/", "_").replace(" ", "_")
                path = os.path.join(output_dir,
                                    f"endpoint_h{hour}_{group_label}_{safe_ch}.{fmt}")
                fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"  Saved individual endpoint plot: hour={hour}, group={group_label}")


def _plot_bar_chart(endpoints_df, config, channel, output_dir, dpi, formats):
    """Grouped bar chart for selectivity/categorical experiments."""
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    grouped = config.get("grouped_variants", {})
    group_keys = list(grouped.keys())

    for hour in config["endpoint_hours"]:
        hour_data = endpoints_df[
            (endpoints_df["hour"] == hour) &
            (endpoints_df["channel"] == channel if "channel" in endpoints_df.columns else True)
        ]
        if hour_data.empty:
            continue

        # For selectivity: group by first grouped key, x-axis by second
        if len(group_keys) >= 2:
            primary_key = group_keys[0]
            secondary_key = group_keys[1]
        elif len(group_keys) == 1:
            primary_key = group_keys[0]
            secondary_key = None
        else:
            primary_key = None
            secondary_key = None

        fig, ax = plt.subplots(figsize=(10, 5))

        if primary_key and secondary_key:
            # Grouped bar chart
            primary_vals = grouped[primary_key]
            secondary_vals = grouped[secondary_key]
            n_groups = len(secondary_vals)
            n_bars = len(primary_vals)
            width = 0.8 / n_bars
            x_pos = np.arange(n_groups)

            for pi, pval in enumerate(primary_vals):
                means = []
                errs = []
                for sval in secondary_vals:
                    # Find matching condition
                    for i, det in enumerate(details):
                        if det.get(primary_key) == pval and det.get(secondary_key) == sval:
                            cond = conditions[i]
                            row = hour_data[hour_data["condition"] == cond]
                            if not row.empty:
                                means.append(float(row.iloc[0]["mean"]))
                                errs.append(float(row.iloc[0]["std"]))
                            else:
                                means.append(0)
                                errs.append(0)
                            break
                    else:
                        means.append(0)
                        errs.append(0)

                color = GROUP_COLORS[pi % len(GROUP_COLORS)]
                ax.bar(x_pos + pi * width, means, width, yerr=errs,
                       label=pval, color=color, capsize=3, alpha=0.8)

            ax.set_xticks(x_pos + width * (n_bars - 1) / 2)
            ax.set_xticklabels(secondary_vals, rotation=45, ha="right")
        else:
            # Simple bar chart
            means = []
            errs = []
            labels = []
            for i, cond in enumerate(conditions):
                row = hour_data[hour_data["condition"] == cond]
                if not row.empty:
                    means.append(float(row.iloc[0]["mean"]))
                    errs.append(float(row.iloc[0]["std"]))
                    labels.append(cond)
            colors = [GROUP_COLORS[i % len(GROUP_COLORS)] for i in range(len(means))]
            ax.bar(range(len(means)), means, yerr=errs, color=colors,
                   capsize=3, alpha=0.8)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

        ax.set_ylabel("Signal (a.u.)")
        ax.set_title(f"Endpoint @ {hour}h" +
                      (f" [{channel}]" if channel else ""))
        if primary_key:
            ax.legend(title=primary_key)

        fig.tight_layout()
        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir, f"bar_h{hour}_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved bar chart: hour={hour}")


# ── Heatmap ──────────────────────────────────────────────────────────────

def plot_heatmap(endpoints_df: pd.DataFrame, config: dict,
                 channel: str = "", output_dir: str = None):
    """Generate a condition × value heatmap."""
    if output_dir is None:
        output_dir = config.get("output_dir", "output")
    os.makedirs(output_dir, exist_ok=True)

    grouped = config.get("grouped_variants", {})
    group_keys = list(grouped.keys())
    titration_name = config.get("titration_name")
    conditions = config.get("conditions", [])
    details = config.get("condition_details", [])
    dpi = config.get("dpi", 300)
    formats = config.get("export_formats", ["png"])

    for hour in config["endpoint_hours"]:
        hour_data = endpoints_df[
            (endpoints_df["hour"] == hour) &
            (endpoints_df["channel"] == channel if "channel" in endpoints_df.columns else True)
        ]
        if hour_data.empty:
            continue

        # Build matrix
        if len(group_keys) >= 1 and titration_name:
            row_labels = grouped[group_keys[0]] if group_keys else conditions
            col_labels = [str(c) for c in config.get("titration_concs", [])]
        elif len(group_keys) >= 2:
            row_labels = grouped[group_keys[0]]
            col_labels = grouped[group_keys[1]]
        else:
            continue  # Not enough dimensions for heatmap

        matrix = np.full((len(row_labels), len(col_labels)), np.nan)

        for i, cond in enumerate(conditions):
            detail = details[i] if i < len(details) else {}
            row = hour_data[hour_data["condition"] == cond]
            if row.empty:
                continue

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
                matrix[ri, ci] = float(row.iloc[0]["mean"])

        fig, ax = plt.subplots(figsize=(max(6, len(col_labels) * 0.8),
                                         max(3, len(row_labels) * 0.6)))
        im = ax.imshow(matrix, cmap=HEATMAP_CMAP, aspect="auto")
        plt.colorbar(im, ax=ax, label="Signal (a.u.)")

        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=9)

        # Annotate cells
        for ri in range(len(row_labels)):
            for ci in range(len(col_labels)):
                val = matrix[ri, ci]
                if not np.isnan(val):
                    ax.text(ci, ri, f"{val:.0f}", ha="center", va="center",
                            fontsize=7, color="white" if val > np.nanmax(matrix) * 0.6 else "black")

        ax.set_title(f"Heatmap @ {hour}h" + (f" [{channel}]" if channel else ""))
        fig.tight_layout()

        for fmt in formats:
            safe_ch = channel.replace("/", "_").replace(" ", "_")
            path = os.path.join(output_dir, f"heatmap_h{hour}_{safe_ch}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved heatmap: hour={hour}")


# ── Master function ──────────────────────────────────────────────────────

def generate_all_plots(analysis_result: dict, config: dict,
                       output_dir: str = None):
    """Generate all plots from analysis results.

    Parameters
    ----------
    analysis_result : dict from analysis.run_analysis()
    config : validated config dict
    output_dir : str, optional
    """
    if output_dir is None:
        output_dir = config.get("output_dir", "output")

    assignment_path = f"experiment_platemap_{config['experiment_id']}.xlsx"
    # Try to load assignment
    try:
        from .analysis import _load_assignment_from_platemap
        assignment = _load_assignment_from_platemap(assignment_path)
    except Exception:
        assignment = {}

    endpoints = analysis_result.get("endpoints", pd.DataFrame())
    fits = analysis_result.get("fits", {})
    failed = analysis_result.get("failed_wells", [])
    kinetic_data = analysis_result.get("kinetic_data", {})

    for channel, df in kinetic_data.items():
        if assignment:
            plot_kinetics(df, assignment, config, channel=channel,
                          failed_wells=failed, output_dir=output_dir)
        if not endpoints.empty:
            plot_endpoints(endpoints, fits, config, channel=channel,
                           output_dir=output_dir)
            plot_heatmap(endpoints, config, channel=channel,
                         output_dir=output_dir)

    n_plots = len([f for f in os.listdir(output_dir)
                   if f.endswith((".png", ".svg"))])
    print(f"\n  {n_plots} figures saved to {os.path.abspath(output_dir)}/")

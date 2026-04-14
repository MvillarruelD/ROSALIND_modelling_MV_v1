"""
YAML config loader, validator, and default-filler for IVT experiments.

Reads a single YAML file and returns a validated, complete configuration
dictionary with all derived values computed.
"""

import os
import copy
from datetime import datetime
from typing import Any, Dict, List, Optional

import yaml

from . import utils


# ── Default values ───────────────────────────────────────────────────────

_REACTION_DEFAULTS = {
    "volume_uL": 5.0,
    "replicates": 3,
    "pipetting_error_pct": 10.0,
    "min_pipettable_uL": 0.5,
    "prep_excess_pct": 100.0,
}

_PLATE_DEFAULTS = {
    "region": "A1:H12",
    "block_rows": 1,
    "block_cols": None,  # defaults to replicates if not set
}

_ANALYSIS_DEFAULTS = {
    "curve_model": "auto",
    "endpoint_hours": [1],
    "r2_threshold": 0.95,
    "outlier_method": "grubbs",
    "outlier_alpha": 0.05,
    "failed_pct": 10.0,          # % of per-condition max; tech rep filter
    "smooth_window": 11,
    "smooth_poly": 3,
    "dpi": 300,
    "export_formats": ["png"],
    "plate_reader": "auto",      # "auto", "biotek", or "varioskan"
    "mef_calibration": None,     # fluorescence-to-µM-eq-FITC factor
    "normalize": "none",         # "none", "mef", or "max"
    "drop_points": {},           # {group_label: [conc1, conc2, ...]} manual pre-drop
}


# ── Loader ───────────────────────────────────────────────────────────────

def load_yaml(path: str) -> dict:
    """Load and parse a YAML config file."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(raw).__name__}")
    return raw


# ── Validation helpers ───────────────────────────────────────────────────

def _require(d: dict, key: str, context: str = "") -> Any:
    """Raise ValueError if key is missing."""
    if key not in d or d[key] is None:
        ctx = f" in '{context}'" if context else ""
        raise ValueError(f"Required field '{key}' is missing{ctx}.")
    return d[key]


def _fill_defaults(d: dict, defaults: dict) -> dict:
    """Fill missing keys from defaults (non-recursive)."""
    out = dict(defaults)
    out.update({k: v for k, v in d.items() if v is not None})
    return out


# ── Block validation ─────────────────────────────────────────────────────

VALID_ROLES = {"constant", "titrated", "grouped"}


def _validate_block(block: dict, index: int) -> dict:
    """Validate and normalize a single block definition."""
    name = _require(block, "name", f"block[{index}]")
    role = block.get("role", "constant")
    if role not in VALID_ROLES:
        raise ValueError(
            f"Block '{name}': role must be one of {VALID_ROLES}, got '{role}'."
        )

    b = {
        "name": name,
        "role": role,
        "volume_uL": block.get("volume_uL", "auto"),
        "in_master_mix": block.get("in_master_mix", False),
    }

    # Components (for master_mix block)
    if "components" in block:
        b["components"] = block["components"]

    # Templates (for dna block)
    if "templates" in block:
        b["templates"] = block["templates"]

    # Reagents (for tf, inducer, polymerase blocks)
    if "reagents" in block:
        b["reagents"] = block["reagents"]

    return b


# ── Main config builder ─────────────────────────────────────────────────

def build_config(raw: dict) -> Dict[str, Any]:
    """Validate raw YAML dict and build complete experiment configuration.

    Parameters
    ----------
    raw : dict
        Parsed YAML content (from load_yaml).

    Returns
    -------
    dict
        Complete, validated configuration with derived values.

    Raises
    ------
    ValueError
        If validation fails.
    """
    config = {}

    # ── Experiment identity ──────────────────────────────────────────
    exp = raw.get("experiment", {})
    config["experiment_id"] = _require(exp, "id", "experiment")
    config["experiment_date"] = exp.get("date", datetime.now().strftime("%Y-%m-%d"))
    config["operator_name"] = exp.get("operator", "")
    config["experiment_notes"] = exp.get("notes", "")

    # ── Reaction parameters ──────────────────────────────────────────
    rxn = _fill_defaults(raw.get("reaction", {}), _REACTION_DEFAULTS)
    config["reaction_vol"] = float(rxn["volume_uL"])
    config["replicates"] = int(rxn["replicates"])
    config["pipetting_error_pct"] = float(rxn["pipetting_error_pct"])
    config["min_pipettable_uL"] = float(rxn["min_pipettable_uL"])
    config["prep_excess_pct"] = float(rxn.get("prep_excess_pct", 100.0))

    # ── Blocks ───────────────────────────────────────────────────────
    raw_blocks = raw.get("blocks", [])
    if not raw_blocks:
        raise ValueError("At least one block must be defined under 'blocks:'.")

    blocks = []
    titrated_block = None
    grouped_blocks = []

    for i, rb in enumerate(raw_blocks):
        b = _validate_block(rb, i)
        blocks.append(b)
        if b["role"] == "titrated":
            if titrated_block is not None:
                raise ValueError(
                    f"Only one block can have role 'titrated'. Found both "
                    f"'{titrated_block['name']}' and '{b['name']}'."
                )
            titrated_block = b
        elif b["role"] == "grouped":
            grouped_blocks.append(b)

    config["blocks"] = blocks
    config["titrated_block"] = titrated_block
    config["grouped_blocks"] = grouped_blocks

    # ── Validate block volumes ───────────────────────────────────────
    auto_blocks = [b for b in blocks if b["volume_uL"] == "auto"]
    fixed_blocks = [b for b in blocks if b["volume_uL"] != "auto"]

    if len(auto_blocks) > 1:
        names = [b["name"] for b in auto_blocks]
        raise ValueError(
            f"Only one block can have volume_uL: auto. Found: {names}"
        )

    fixed_vol = sum(float(b["volume_uL"]) for b in fixed_blocks)
    if auto_blocks:
        auto_vol = config["reaction_vol"] - fixed_vol
        if auto_vol < 0:
            raise ValueError(
                f"Fixed block volumes ({fixed_vol:.2f} µL) exceed reaction "
                f"volume ({config['reaction_vol']} µL). No room for "
                f"'{auto_blocks[0]['name']}' (auto)."
            )
        auto_blocks[0]["volume_uL"] = round(auto_vol, 4)
        config["mm_block_vol"] = auto_vol
    else:
        total = fixed_vol
        if abs(total - config["reaction_vol"]) > 0.01:
            raise ValueError(
                f"Block volumes sum to {total:.2f} µL but reaction volume is "
                f"{config['reaction_vol']} µL. They must match."
            )
        config["mm_block_vol"] = 0.0

    # ── Compute titration concentrations ─────────────────────────────
    if titrated_block:
        config["titration_concs"] = _compute_titration_concs(titrated_block)
        config["titration_name"] = titrated_block["name"]
    else:
        config["titration_concs"] = []
        config["titration_name"] = None

    # ── Validate DNA volumes fit in block ────────────────────────────
    _validate_dna_volumes(blocks, config["reaction_vol"])

    # ── Compute grouped variants ─────────────────────────────────────
    config["grouped_variants"] = _compute_grouped_variants(grouped_blocks)

    # ── Compute condition space ──────────────────────────────────────
    config["conditions"], config["condition_details"] = _compute_conditions(config)
    config["n_conditions"] = len(config["conditions"])
    config["n_reactions"] = config["n_conditions"] * config["replicates"]
    config["n_reactions_err"] = utils.n_with_error(
        config["n_reactions"], config["pipetting_error_pct"]
    )

    # ── Plate layout ─────────────────────────────────────────────────
    plate = _fill_defaults(raw.get("plate", {}), _PLATE_DEFAULTS)
    config["plate_region"] = plate["region"]
    config["block_rows"] = int(plate["block_rows"])
    config["block_cols"] = (
        int(plate["block_cols"]) if plate["block_cols"] is not None
        else config["replicates"]
    )

    # Validate block geometry
    if config["block_rows"] * config["block_cols"] != config["replicates"]:
        raise ValueError(
            f"block_rows ({config['block_rows']}) × block_cols "
            f"({config['block_cols']}) = "
            f"{config['block_rows'] * config['block_cols']}, but "
            f"replicates = {config['replicates']}."
        )

    # ── Analysis parameters ──────────────────────────────────────────
    analysis = _fill_defaults(raw.get("analysis", {}), _ANALYSIS_DEFAULTS)
    config["curve_model"] = _resolve_curve_model(
        analysis["curve_model"], titrated_block
    )
    config["endpoint_hours"] = analysis["endpoint_hours"]
    config["r2_threshold"] = float(analysis["r2_threshold"])
    config["outlier_method"] = analysis["outlier_method"]
    config["outlier_alpha"] = float(analysis["outlier_alpha"])
    config["failed_pct"] = float(analysis["failed_pct"])
    config["smooth_window"] = int(analysis["smooth_window"])
    config["smooth_poly"] = int(analysis["smooth_poly"])
    config["dpi"] = int(analysis["dpi"])
    config["export_formats"] = list(analysis["export_formats"])
    config["plate_reader"] = analysis.get("plate_reader", "auto")

    # MEF calibration & normalization
    mef_val = analysis.get("mef_calibration")
    config["mef_calibration"] = float(mef_val) if mef_val is not None else None
    norm = analysis.get("normalize", "none")
    if norm not in ("none", "mef", "max"):
        raise ValueError(
            f"'normalize' must be one of 'none', 'mef', 'max'. Got '{norm}'."
        )
    if norm == "mef" and config["mef_calibration"] is None:
        raise ValueError(
            "normalize: mef requires a mef_calibration value in analysis."
        )
    config["normalize"] = norm

    # Manual pre-drop points: {group_label: [conc, ...]}
    raw_drop = analysis.get("drop_points", {})
    if not isinstance(raw_drop, dict):
        raise ValueError("'drop_points' must be a dict mapping group labels to lists of concentrations.")
    config["drop_points"] = {
        str(k): [float(v) for v in vals]
        for k, vals in raw_drop.items()
    }

    # ── Metadata (optional, for platemap) ────────────────────────────
    config["metadata"] = raw.get("metadata", {})
    config["mef_factors"] = raw.get("mef_factors", {})

    # ── Output directories ───────────────────────────────────────────
    eid = config["experiment_id"]
    config["output_dir"] = f"output_{eid}"

    return config


# ── Private helpers ──────────────────────────────────────────────────────

def _validate_dna_volumes(blocks: list, reaction_vol: float):
    """Warn if any DNA template requires more volume than its block allows."""
    import warnings
    for b in blocks:
        if b["name"] != "dna" or "templates" not in b:
            continue
        block_vol = b["volume_uL"]
        if not isinstance(block_vol, (int, float)):
            continue
        for t in b["templates"]:
            conc_ng = t.get("conc_ng_uL", 0)
            length_bp = t.get("length_bp", 0)
            target_nM = t.get("target_nM", 0)
            if conc_ng <= 0 or length_bp <= 0 or target_nM <= 0:
                continue
            conc_nM = utils.ng_to_nM(conc_ng, length_bp)
            if conc_nM <= 0:
                continue
            vol_needed = (target_nM / conc_nM) * reaction_vol
            if vol_needed > block_vol:
                warnings.warn(
                    f"DNA template '{t['name']}': stock is {conc_nM:.1f} nM but "
                    f"targeting {target_nM} nM requires {vol_needed:.2f} µL/rxn, "
                    f"exceeding the {block_vol} µL block. Concentrate your stock "
                    f"or lower the target.",
                    stacklevel=3,
                )


def _compute_titration_concs(block: dict) -> list:
    """Extract or generate the titration concentration series from a block."""
    if block["name"] == "dna" and "templates" in block:
        # DNA titration: use range_nM from the first template
        t = block["templates"][0]
        rng = t.get("range_nM")
        if rng is None:
            raise ValueError(
                "DNA block with role 'titrated' needs 'range_nM' in templates."
            )
        n = t.get("n_points", 6)
        spacing = t.get("spacing", "log")
        include_zero = t.get("include_zero", True)
        if spacing == "log":
            return utils.log_series(rng[0], rng[1], n, include_zero)
        else:
            return utils.linear_series(rng[0], rng[1], n, include_zero)

    # For reagent-based blocks (TF, inducer, polymerase)
    if "reagents" not in block or not block["reagents"]:
        raise ValueError(
            f"Titrated block '{block['name']}' needs at least one reagent."
        )
    r = block["reagents"][0]

    # Check for explicit concentrations list
    if "concentrations_uM" in r:
        concs = list(r["concentrations_uM"])
        if r.get("include_zero", True) and 0.0 not in concs:
            concs = [0.0] + concs
        return concs

    # Generate from range
    rng = r.get("range_uM")
    if rng is None:
        raise ValueError(
            f"Titrated reagent '{r.get('name', '?')}' needs 'range_uM' or "
            f"'concentrations_uM'."
        )
    n = r.get("n_points", 6)
    spacing = r.get("spacing", "log")
    include_zero = r.get("include_zero", True)

    if spacing == "log":
        return utils.log_series(rng[0], rng[1], n, include_zero)
    else:
        return utils.linear_series(rng[0], rng[1], n, include_zero)


def _compute_grouped_variants(grouped_blocks: list) -> Dict[str, list]:
    """Extract variant names from grouped blocks.

    Returns dict: {block_name: [variant_names]}
    """
    variants = {}
    for b in grouped_blocks:
        if "templates" in b:
            variants[b["name"]] = [t["name"] for t in b["templates"]]
        elif "reagents" in b:
            variants[b["name"]] = [r["name"] for r in b["reagents"]]
        else:
            variants[b["name"]] = [b["name"]]
    return variants


def _compute_conditions(config: dict) -> tuple:
    """Compute the full condition list and detail dicts.

    Returns (condition_names: list[str], condition_details: list[dict])
    """
    grouped = config["grouped_variants"]  # {block_name: [variant_names]}
    titration = config["titration_concs"]
    titration_name = config.get("titration_name")

    # Build the Cartesian product of grouped variants
    import itertools

    group_names = list(grouped.keys())
    if group_names:
        group_lists = [grouped[g] for g in group_names]
        group_combos = list(itertools.product(*group_lists))
    else:
        group_combos = [()]  # single "combo" with no grouped variants

    conditions = []
    details = []

    if titration:
        # Titration experiment: groups × concentrations
        for combo in group_combos:
            for conc in titration:
                # Build condition name
                parts = list(combo)
                parts.append(f"{conc}")
                cond_name = "_".join(str(p) for p in parts)
                conditions.append(cond_name)

                detail = {}
                for i, gname in enumerate(group_names):
                    detail[gname] = combo[i]
                detail[titration_name] = conc
                details.append(detail)
    else:
        # No titration (e.g., selectivity screen): just grouped variants
        for combo in group_combos:
            parts = list(combo)
            cond_name = "_".join(str(p) for p in parts)
            conditions.append(cond_name)

            detail = {}
            for i, gname in enumerate(group_names):
                detail[gname] = combo[i]
            details.append(detail)

    return conditions, details


def _resolve_curve_model(model: str, titrated_block: Optional[dict]) -> str:
    """Resolve 'auto' curve model based on what's being titrated."""
    if model != "auto":
        return model
    if titrated_block is None:
        return "none"
    name = titrated_block["name"].lower()
    if name in ("transcription_factor", "tf", "repressor"):
        return "hill_repression"
    else:
        # inducer, polymerase, dna → signal increases with concentration
        return "hill_induction"


# ── Pretty-print config summary ─────────────────────────────────────────

def print_summary(config: dict) -> None:
    """Print a concise summary of the experiment configuration."""
    c = config
    sep = "=" * 70

    print(f"\n{sep}")
    print("EXPERIMENT CONFIGURATION SUMMARY")
    print(sep)

    print(f"\n  ID:           {c['experiment_id']}")
    print(f"  Date:         {c['experiment_date']}")
    print(f"  Operator:     {c.get('operator_name') or '—'}")
    print(f"  Notes:        {c.get('experiment_notes') or '—'}")

    print(f"\n  Reaction vol: {c['reaction_vol']} µL")
    print(f"  Replicates:   {c['replicates']}")
    print(f"  Pip. error:   {c['pipetting_error_pct']}%")

    print(f"\n  BLOCKS:")
    for b in c["blocks"]:
        vol = b["volume_uL"]
        vol_str = f"{vol:.2f} µL" if isinstance(vol, (int, float)) else str(vol)
        role_tag = f"  [{b['role'].upper()}]" if b["role"] != "constant" else ""
        print(f"    {b['name']:25s}  {vol_str:>10s}{role_tag}")

    if c["titration_concs"]:
        print(f"\n  Titration ({c['titration_name']}):")
        concs = c["titration_concs"]
        if len(concs) <= 10:
            print(f"    {concs}")
        else:
            print(f"    {concs[:5]} ... {concs[-3:]}  ({len(concs)} points)")

    if c["grouped_variants"]:
        print(f"\n  Grouped variants:")
        for bname, variants in c["grouped_variants"].items():
            print(f"    {bname}: {variants}")

    print(f"\n  Conditions:   {c['n_conditions']}")
    print(f"  Reactions:    {c['n_reactions']} (× {c['replicates']} reps)")
    print(f"  With error:   {c['n_reactions_err']:.0f}")

    print(f"\n  Curve model:  {c['curve_model']}")
    print(f"  Endpoints:    {c['endpoint_hours']} h")
    print(f"  Plate region: {c['plate_region']}")

    print(f"\n  Output:       {c['output_dir']}/")
    print(sep + "\n")


# ── Convenience: load + build in one call ────────────────────────────────

def load_config(path: str) -> dict:
    """Load YAML file and build validated config in one step."""
    raw = load_yaml(path)
    return build_config(raw)

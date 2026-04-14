"""
Block-based condition generator and well layout engine.

Handles the mapping from experiment blocks → conditions → well assignments
on a 384-well plate.
"""

from typing import Dict, List, Tuple, Optional
from . import utils


# ── Well layout ──────────────────────────────────────────────────────────

def layout_conditions(conditions: list, plate_region: str,
                      replicates: int, block_rows: int = 1,
                      block_cols: int = None) -> Tuple[dict, list]:
    """Assign wells to conditions using rectangular block layout.

    Each condition occupies a block_rows × block_cols rectangle of wells.
    Blocks are placed in row-major order within the available region.

    Parameters
    ----------
    conditions : list of str
        Condition names to place.
    plate_region : str
        Well range (e.g., 'A1:H12').
    replicates : int
        Number of technical replicates per condition.
    block_rows, block_cols : int
        Block geometry. Must satisfy block_rows × block_cols == replicates.

    Returns
    -------
    assignment : dict
        {well_name: condition_name}
    well_order : list of str
        Wells in the order they were assigned.
    """
    if block_cols is None:
        block_cols = replicates

    if block_rows * block_cols != replicates:
        raise ValueError(
            f"block_rows ({block_rows}) × block_cols ({block_cols}) = "
            f"{block_rows * block_cols}, but replicates = {replicates}."
        )

    available_wells = utils.parse_well_range(plate_region)
    total_needed = len(conditions) * replicates

    if total_needed > len(available_wells):
        raise ValueError(
            f"Need {total_needed} wells ({len(conditions)} conditions × "
            f"{replicates} reps) but only {len(available_wells)} available "
            f"in '{plate_region}'."
        )

    avail_coords = set(utils.well_to_coords(w) for w in available_wells)
    all_rows = sorted(set(r for r, c in avail_coords))
    all_cols = sorted(set(c for r, c in avail_coords))

    assignment = {}
    well_order = []
    used_coords = set()

    for cond in conditions:
        placed = False
        for r0 in all_rows:
            for c0 in all_cols:
                block = []
                ok = True
                for dr in range(block_rows):
                    for dc in range(block_cols):
                        coord = (r0 + dr, c0 + dc)
                        if coord not in avail_coords or coord in used_coords:
                            ok = False
                            break
                    if not ok:
                        break
                    for dc in range(block_cols):
                        block.append((r0 + dr, c0 + dc))

                if ok and len(block) == replicates:
                    for coord in block:
                        w = utils.coords_to_well(*coord)
                        assignment[w] = cond
                        well_order.append(w)
                        used_coords.add(coord)
                    placed = True
                    break
            if placed:
                break

        if not placed:
            raise ValueError(
                f"Could not place condition '{cond}' — no free "
                f"{block_rows}×{block_cols} block remaining."
            )

    return assignment, well_order


# ── Volume calculations per block ────────────────────────────────────────

def compute_master_mix_volumes(config: dict) -> dict:
    """Compute master mix component volumes.

    Returns dict with 'components' (list of dicts) and 'total_vol'.
    """
    mm_block = None
    for b in config["blocks"]:
        if b["name"] == "master_mix":
            mm_block = b
            break
    if mm_block is None:
        return {"components": [], "total_vol": 0.0}

    n_rxns = utils.n_with_error(
        config["n_reactions"], config["pipetting_error_pct"]
    )
    rxn_vol = config["reaction_vol"]
    mm_vol = float(mm_block["volume_uL"])

    # Collect components from master_mix block
    components = mm_block.get("components", [])

    # Also fold in reagents from blocks marked in_master_mix
    for b in config["blocks"]:
        if b.get("in_master_mix") and b["name"] != "master_mix":
            for r in b.get("reagents", []):
                components.append(r)

    rows = []
    total_in_rxn = 0.0

    for comp in components:
        name = comp.get("name", "?")
        stock = comp.get("stock", comp.get("stock_uM", comp.get("stock_U_uL", 0)))
        aim = comp.get("aim", comp.get("aim_uM", comp.get("aim_U_uL", 0)))

        if stock > 0 and aim > 0:
            v_per_rxn = (aim / stock) * rxn_vol
        elif comp.get("in_rxn") is not None:
            v_per_rxn = comp["in_rxn"]
        else:
            v_per_rxn = 0.0

        total_in_rxn += v_per_rxn
        rows.append({
            "name": name,
            "stock": stock,
            "aim": aim,
            "vol_per_rxn_uL": round(v_per_rxn, 4),
            "vol_total_uL": round(v_per_rxn * n_rxns, 2),
        })

    # Water fills the gap
    water_per_rxn = max(0, mm_vol - total_in_rxn)
    rows.append({
        "name": "H2O",
        "stock": "—",
        "aim": round(water_per_rxn, 4),
        "vol_per_rxn_uL": round(water_per_rxn, 4),
        "vol_total_uL": round(water_per_rxn * n_rxns, 2),
    })

    total_vol = sum(r["vol_total_uL"] for r in rows)
    return {"components": rows, "total_vol": round(total_vol, 2)}


def compute_dna_block_volumes(config: dict) -> dict:
    """Compute DNA template addition volumes.

    Returns dict with per-template volumes and diluent.
    """
    dna_block = None
    for b in config["blocks"]:
        if b["name"] == "dna":
            dna_block = b
            break
    if dna_block is None:
        return {"templates": [], "total_vol": 0.0}

    block_vol = float(dna_block["volume_uL"])
    rxn_vol = config["reaction_vol"]
    templates = dna_block.get("templates", [])
    titrated = dna_block.get("role") == "titrated"

    rows = []
    for t in templates:
        name = t["name"]
        conc_ng = t.get("conc_ng_uL", 0)
        length_bp = t.get("length_bp", 0)
        conc_nM = utils.ng_to_nM(conc_ng, length_bp) if conc_ng and length_bp else 0

        if titrated:
            # DNA titration: volumes vary per concentration point
            target_nMs = config["titration_concs"]
            vol_per_conc = []
            for target in target_nMs:
                if target <= 0 or conc_nM <= 0:
                    vol_per_conc.append(0.0)
                else:
                    v = (target / conc_nM) * rxn_vol
                    vol_per_conc.append(round(v, 4))
            rows.append({
                "name": name,
                "conc_ng_uL": conc_ng,
                "conc_nM": round(conc_nM, 2),
                "targets_nM": target_nMs,
                "volumes_uL": vol_per_conc,
            })
        else:
            # Fixed concentration
            target_nM = t.get("target_nM", 80)
            if conc_nM > 0:
                v_dna = (target_nM / conc_nM) * rxn_vol
            else:
                v_dna = 0.0
            v_water = max(0, block_vol - v_dna)

            # Per-operator reaction count
            n_conds_per_op = config["n_conditions"] // max(len(templates), 1)
            n_rxns_per_op = utils.n_with_error(
                n_conds_per_op * config["replicates"],
                config["pipetting_error_pct"]
            )

            rows.append({
                "name": name,
                "conc_ng_uL": conc_ng,
                "conc_nM": round(conc_nM, 2),
                "target_nM": target_nM,
                "vol_dna_per_rxn_uL": round(v_dna, 4),
                "vol_water_per_rxn_uL": round(v_water, 4),
                "vol_dna_total_uL": round(v_dna * n_rxns_per_op, 2),
                "vol_water_total_uL": round(v_water * n_rxns_per_op, 2),
            })

    return {"templates": rows}


def compute_titration_block_volumes(config: dict) -> dict:
    """Compute volumes for the titrated block (inducer, TF, or polymerase).

    Returns dict with dilution prep steps and per-reaction volumes.
    """
    tb = config.get("titrated_block")
    if tb is None:
        return {}

    block_vol = float(tb["volume_uL"])
    rxn_vol = config["reaction_vol"]
    concs = config["titration_concs"]

    if not tb.get("reagents"):
        return {"name": tb["name"], "concs": concs}

    reagent = tb["reagents"][0]
    # Accept either master_stock_uM (for inducers with a concentrated stock)
    # or stock_uM (for proteins where stock IS the master stock)
    master_stock = reagent.get("master_stock_uM",
                               reagent.get("stock_uM", 0))
    diluent = reagent.get("diluent", "H2O")

    # Compute working concentrations (in the block before mixing)
    # target_in_rxn = conc × (rxn_vol / block_vol)... wait, reversed:
    # final_conc = working_conc × (block_vol / rxn_vol)
    # so working_conc = final_conc × (rxn_vol / block_vol)
    working_concs = []
    for c in concs:
        wc = c * (rxn_vol / block_vol) if c > 0 else 0.0
        working_concs.append(round(wc, 6))

    # Dilution prep: compute serial dilution from master stock
    dilution_steps = _compute_dilution_prep(
        master_stock, working_concs, diluent
    )

    # Per-reaction volumes
    per_rxn = []
    for i, (final_c, work_c) in enumerate(zip(concs, working_concs)):
        if work_c <= 0 or master_stock <= 0:
            v_reagent = 0.0
        else:
            # Volume of working stock needed per reaction
            v_reagent = block_vol  # entire block is this reagent at working conc
        v_diluent = block_vol - v_reagent if v_reagent < block_vol else 0.0
        per_rxn.append({
            "final_conc_uM": final_c,
            "working_conc_uM": work_c,
            "vol_reagent_uL": round(v_reagent, 4),
            "vol_diluent_uL": round(v_diluent, 4),
        })

    return {
        "name": tb["name"],
        "reagent_name": reagent.get("name", "?"),
        "master_stock_uM": master_stock,
        "diluent": diluent,
        "concs_final_uM": concs,
        "concs_working_uM": working_concs,
        "dilution_steps": dilution_steps,
        "per_reaction": per_rxn,
    }


def compute_constant_block_volumes(config: dict) -> list:
    """Compute volumes for constant blocks (non-MM, non-titrated, non-grouped).

    Returns list of block volume dicts.
    """
    results = []
    n_rxns = utils.n_with_error(
        config["n_reactions"], config["pipetting_error_pct"]
    )
    rxn_vol = config["reaction_vol"]

    for b in config["blocks"]:
        if b["name"] == "master_mix":
            continue
        if b["role"] in ("titrated", "grouped"):
            continue
        if b.get("in_master_mix"):
            continue

        block_vol = float(b["volume_uL"])
        reagents_info = []

        for r in b.get("reagents", []):
            name = r.get("name", "?")
            stock = r.get("stock_uM", r.get("stock", 0))
            aim = r.get("aim_uM", r.get("aim", r.get("target_uM", 0)))

            if stock > 0 and aim > 0:
                v_per_rxn = (aim / stock) * rxn_vol
            else:
                v_per_rxn = 0.0

            v_diluent = max(0, block_vol - v_per_rxn)
            reagents_info.append({
                "name": name,
                "stock": stock,
                "aim": aim,
                "vol_per_rxn_uL": round(v_per_rxn, 4),
                "vol_diluent_uL": round(v_diluent, 4),
                "vol_total_uL": round(v_per_rxn * n_rxns, 2),
                "vol_diluent_total_uL": round(v_diluent * n_rxns, 2),
            })

        results.append({
            "block_name": b["name"],
            "block_vol_uL": block_vol,
            "reagents": reagents_info,
        })

    return results


# ── Dilution helpers ─────────────────────────────────────────────────────

def _compute_dilution_prep(master_stock: float, working_concs: list,
                           diluent: str, prep_vol: float = 50.0) -> list:
    """Compute a dilution protocol to reach all working concentrations.

    Uses decade dilutions (10× serial) from master stock, then single-step
    dilutions from the nearest decade to each target.

    Returns list of dilution step dicts.
    """
    if master_stock <= 0:
        return []

    # Find all non-zero working concentrations
    targets = sorted(set(c for c in working_concs if c > 0))
    if not targets:
        return []

    steps = []

    # Phase 1: Decade dilutions down from master stock
    decades = [master_stock]
    current = master_stock
    min_target = min(targets)
    while current / 10 >= min_target / 2:
        current = current / 10
        decades.append(round(current, 6))

    for i in range(1, len(decades)):
        steps.append({
            "phase": "decade",
            "from_conc_uM": decades[i - 1],
            "to_conc_uM": decades[i],
            "dilution_factor": 10,
            "vol_stock_uL": round(prep_vol / 10, 2),
            "vol_diluent_uL": round(prep_vol * 9 / 10, 2),
            "total_vol_uL": prep_vol,
            "diluent": diluent,
        })

    # Phase 2: Single-step dilution from nearest decade to each target
    for target in targets:
        # Find nearest decade that's >= target
        source = min((d for d in decades if d >= target), default=master_stock)
        if abs(source - target) < 0.001:
            continue  # already at a decade concentration
        factor = source / target
        steps.append({
            "phase": "working",
            "from_conc_uM": source,
            "to_conc_uM": target,
            "dilution_factor": round(factor, 2),
            "vol_stock_uL": round(prep_vol / factor, 2),
            "vol_diluent_uL": round(prep_vol * (1 - 1 / factor), 2),
            "total_vol_uL": prep_vol,
            "diluent": diluent,
        })

    return steps

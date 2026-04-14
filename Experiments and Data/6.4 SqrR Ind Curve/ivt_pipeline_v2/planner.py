"""
Platemap and pipetting guide generator for IVT experiments.

Reads a validated config (from schema.build_config) and produces:
  - experiment_platemap_<id>.xlsx with well assignments and pipetting guide
  - Console summary of conditions and volumes
"""

import os
from typing import Dict, List, Tuple
from datetime import datetime

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle

from . import utils
from .blocks import (
    layout_conditions,
    compute_master_mix_volumes,
    compute_dna_block_volumes,
    compute_titration_block_volumes,
    compute_constant_block_volumes,
)


# ── Excel styling constants ──────────────────────────────────────────────

_C = {
    "dark_blue":  "2F5496",
    "light_blue": "D6E4F0",
    "white":      "FFFFFF",
    "text":       "333333",
    "green_bg":   "E2EFDA",
    "green_fg":   "375623",
    "warn_bg":    "FFF2CC",
    "warn_fg":    "833C00",
    "section_bg": "D6E4F0",
}

_thin  = Side(style="thin",   color=_C["dark_blue"])
_thick = Side(style="medium", color=_C["dark_blue"])

PALETTE = [
    "D6E4F0", "FCE4D6", "E2EFDA", "FFF2CC", "F4E6F1", "E8F4F8",
    "FDEBD0", "D5DBDB", "EAECEE", "F9E79F",
]


def _bdr(left=None, right=None, top=None, bottom=None):
    return Border(
        left=left or _thin, right=right or _thin,
        top=top or _thin, bottom=bottom or _thin,
    )


def _fmt(ws, cell, value=None, bold=False, bg=None, fg=None,
         size=9, halign="left", wrap=False, border=None):
    """Apply formatting to a cell."""
    c = ws[cell]
    if value is not None:
        c.value = value
    c.font = Font(name="Arial", bold=bold, size=size,
                  color=fg or _C["text"])
    if bg:
        c.fill = PatternFill("solid", fgColor=bg)
    c.alignment = Alignment(horizontal=halign, vertical="center",
                            wrap_text=wrap)
    if border:
        c.border = border


def _col_hdr(ws, cell, text):
    """Format a column header cell."""
    _fmt(ws, cell, value=text, bold=True, bg=_C["dark_blue"],
         fg=_C["white"], halign="center", size=8,
         border=_bdr(_thick, _thick, _thick, _thick))


def _section_header(ws, row, text, cols="A:F"):
    """Write a merged section header row."""
    start, end = cols.split(":")
    ws.merge_cells(f"{start}{row}:{end}{row}")
    _fmt(ws, f"{start}{row}", value=text, bold=True, size=9,
         bg=_C["section_bg"], fg=_C["dark_blue"],
         border=_bdr(_thick, _thick, _thick, _thick))
    ws.row_dimensions[row].height = 20


# ── Sheet builders ───────────────────────────────────────────────────────

def _build_platemap_sheet(ws, assignment: dict, config: dict):
    """Fill platemap sheet with condition names on a 384-well grid."""
    plate_rows = utils.PLATE_ROWS
    ws.merge_cells("A1:Z1")
    c = ws["A1"]
    c.value = (
        f"PLATE MAP — {config['experiment_id']}  |  "
        f"{config['experiment_date']}  |  "
        f"{config.get('experiment_notes', '')}"
    )
    c.font = Font(name="Arial", bold=True, size=9, color=_C["warn_fg"])
    c.fill = PatternFill("solid", fgColor=_C["warn_bg"])
    c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    c.border = Border(bottom=Side(style="medium", color=_C["dark_blue"]))
    ws.row_dimensions[1].height = 28

    # Column headers
    _fmt(ws, "A2", value="Row\\Col", bold=True, bg=_C["dark_blue"],
         fg=_C["white"], halign="center", size=8,
         border=_bdr(_thick, _thick, _thick, _thick))
    ws.column_dimensions["A"].width = 7
    for col in range(1, 25):
        cl = get_column_letter(col + 1)
        _fmt(ws, f"{cl}2", value=col, bold=True, bg=_C["dark_blue"],
             fg=_C["white"], halign="center", size=8, border=_bdr())
        ws.column_dimensions[cl].width = 9

    # Grid
    for ri, row_letter in enumerate(plate_rows):
        er = ri + 3
        bg = _C["light_blue"] if ri % 2 == 0 else _C["white"]
        _fmt(ws, f"A{er}", value=row_letter, bold=True, bg=_C["dark_blue"],
             fg=_C["white"], halign="center", size=8, border=_bdr())
        ws.row_dimensions[er].height = 18
        for col in range(1, 25):
            cl = get_column_letter(col + 1)
            wid = f"{row_letter}{col}"
            cond = assignment.get(wid, "")
            cell_bg = _C["green_bg"] if cond else bg
            _fmt(ws, f"{cl}{er}", value=cond or None,
                 bg=cell_bg, fg=_C["green_fg"] if cond else _C["text"],
                 size=7, halign="center", border=_bdr())

    ws.freeze_panes = "B3"


def _build_guide_sheet(ws, assignment: dict, well_order: list,
                       conditions: list, config: dict):
    """Build pipetting guide sheet with experiment summary and well map."""
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 14
    ws.column_dimensions["D"].width = 14
    ws.column_dimensions["E"].width = 15
    ws.column_dimensions["F"].width = 15
    ws.column_dimensions["G"].width = 15
    ws.column_dimensions["H"].width = 15

    r = 1
    # Title
    ws.merge_cells(f"A{r}:F{r}")
    _fmt(ws, f"A{r}", value="PIPETTING GUIDE", bold=True, size=11,
         bg=_C["dark_blue"], fg=_C["white"],
         border=_bdr(_thick, _thick, _thick, _thick))
    ws.row_dimensions[r].height = 26
    r += 2

    # ── Experiment summary ───────────────────────────────────────────
    _section_header(ws, r, "EXPERIMENT SUMMARY")
    r += 1

    tit_name = config.get("titration_name", "—")
    tit_concs = config.get("titration_concs", [])
    grouped = config.get("grouped_variants", {})

    summary_items = [
        ("Experiment ID", config["experiment_id"]),
        ("Date", config["experiment_date"]),
        ("Reaction volume", f"{config['reaction_vol']} µL"),
        ("Replicates", str(config["replicates"])),
        ("Curve model", config["curve_model"]),
        ("Titrated variable", tit_name or "none"),
        ("Titration points", str(len(tit_concs))),
        ("Plate region", config["plate_region"]),
        ("Total conditions", str(config["n_conditions"])),
        ("Total wells", str(len(well_order))),
    ]
    for gname, variants in grouped.items():
        summary_items.append((f"Grouped ({gname})", ", ".join(str(v) for v in variants)))

    for i, (k, v) in enumerate(summary_items):
        bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
        ws.merge_cells(f"B{r}:C{r}")
        ws.merge_cells(f"D{r}:F{r}")
        _fmt(ws, f"A{r}", bg=bg, border=_bdr())
        _fmt(ws, f"B{r}", value=k, bold=True, bg=bg, size=9, border=_bdr())
        _fmt(ws, f"D{r}", value=v, bg=bg, size=9, border=_bdr())
        ws.row_dimensions[r].height = 16
        r += 1

    r += 1

    # ── Block volumes summary ────────────────────────────────────────
    _section_header(ws, r, "BLOCK VOLUMES (per reaction)")
    r += 1
    for cl, hdr in [("A", "#"), ("B", "Block"), ("C", "Volume (µL)"),
                    ("D", "Role"), ("E", ""), ("F", "")]:
        _col_hdr(ws, f"{cl}{r}", hdr)
    r += 1

    for i, b in enumerate(config["blocks"]):
        bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
        vol = b["volume_uL"]
        vol_str = f"{vol:.2f}" if isinstance(vol, (int, float)) else str(vol)
        _fmt(ws, f"A{r}", value=i + 1, bg=bg, halign="center", size=9, border=_bdr())
        _fmt(ws, f"B{r}", value=b["name"], bold=True, bg=bg, size=9, border=_bdr())
        _fmt(ws, f"C{r}", value=vol_str, bg=bg, halign="center", size=9, border=_bdr())
        _fmt(ws, f"D{r}", value=b["role"].upper(), bg=bg, halign="center", size=9, border=_bdr())
        _fmt(ws, f"E{r}", bg=bg, border=_bdr())
        _fmt(ws, f"F{r}", bg=bg, border=_bdr())
        ws.row_dimensions[r].height = 16
        r += 1

    r += 1

    # ── Master mix table ─────────────────────────────────────────────
    mm = compute_master_mix_volumes(config)
    if mm["components"]:
        _section_header(ws, r, "MASTER MIX PREPARATION")
        r += 1
        for cl, hdr in [("A", "#"), ("B", "Component"), ("C", "Stock"),
                        ("D", "Aim"), ("E", "Per rxn (µL)"), ("F", "Total (µL)")]:
            _col_hdr(ws, f"{cl}{r}", hdr)
        r += 1

        for i, comp in enumerate(mm["components"]):
            bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
            _fmt(ws, f"A{r}", value=i + 1, bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"B{r}", value=comp["name"], bg=bg, size=9, border=_bdr())
            _fmt(ws, f"C{r}", value=str(comp["stock"]), bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"D{r}", value=str(comp["aim"]), bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"E{r}", value=f"{comp['vol_per_rxn_uL']:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"F{r}", value=f"{comp['vol_total_uL']:.1f}", bg=bg, halign="center", size=9, border=_bdr())
            ws.row_dimensions[r].height = 16
            r += 1

        # Total row
        _fmt(ws, f"A{r}", bg=_C["dark_blue"], border=_bdr())
        _fmt(ws, f"B{r}", value="TOTAL", bold=True, bg=_C["dark_blue"],
             fg=_C["white"], size=9, border=_bdr())
        for cl in ["C", "D", "E"]:
            _fmt(ws, f"{cl}{r}", bg=_C["dark_blue"], border=_bdr())
        _fmt(ws, f"F{r}", value=f"{mm['total_vol']:.1f}", bold=True,
             bg=_C["dark_blue"], fg=_C["white"], halign="center", size=9, border=_bdr())
        ws.row_dimensions[r].height = 18
        r += 2

    # ── DNA block table ──────────────────────────────────────────────
    dna_info = compute_dna_block_volumes(config)
    if dna_info.get("templates"):
        _section_header(ws, r, "DNA BLOCK PREPARATION")
        r += 1
        for cl, hdr in [("A", "#"), ("B", "Template"), ("C", "Stock (nM)"),
                        ("D", "Target (nM)"), ("E", "DNA/rxn (µL)"),
                        ("F", "H2O/rxn (µL)"), ("G", "DNA total (µL)"),
                        ("H", "H2O total (µL)")]:
            _col_hdr(ws, f"{cl}{r}", hdr)
        r += 1

        for i, t in enumerate(dna_info["templates"]):
            bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
            _fmt(ws, f"A{r}", value=i + 1, bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"B{r}", value=t["name"], bg=bg, size=9, border=_bdr())
            _fmt(ws, f"C{r}", value=f"{t['conc_nM']:.1f}", bg=bg, halign="center", size=9, border=_bdr())
            if "target_nM" in t:
                _fmt(ws, f"D{r}", value=f"{t['target_nM']}", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"E{r}", value=f"{t['vol_dna_per_rxn_uL']:.3f}", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"F{r}", value=f"{t['vol_water_per_rxn_uL']:.3f}", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"G{r}", value=f"{t.get('vol_dna_total_uL', 0):.2f}", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"H{r}", value=f"{t.get('vol_water_total_uL', 0):.2f}", bg=bg, halign="center", size=9, border=_bdr())
            else:
                _fmt(ws, f"D{r}", value="titrated", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"E{r}", value="varies", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"F{r}", value="varies", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"G{r}", value="varies", bg=bg, halign="center", size=9, border=_bdr())
                _fmt(ws, f"H{r}", value="varies", bg=bg, halign="center", size=9, border=_bdr())
            ws.row_dimensions[r].height = 16
            r += 1
        r += 1

    # ── Titration block dilution prep ────────────────────────────────
    tit_info = compute_titration_block_volumes(config)
    if tit_info and tit_info.get("dilution_steps"):
        _section_header(ws, r, f"TITRATION PREP: {tit_info.get('reagent_name', '?')}")
        r += 1

        # Dilution steps
        for cl, hdr in [("A", "Phase"), ("B", "From (µM)"), ("C", "To (µM)"),
                        ("D", "Factor"), ("E", "Stock (µL)"), ("F", "Diluent (µL)")]:
            _col_hdr(ws, f"{cl}{r}", hdr)
        r += 1

        for i, step in enumerate(tit_info["dilution_steps"]):
            bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
            _fmt(ws, f"A{r}", value=step["phase"], bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"B{r}", value=f"{step['from_conc_uM']:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"C{r}", value=f"{step['to_conc_uM']:.4f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"D{r}", value=f"{step['dilution_factor']}×", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"E{r}", value=f"{step['vol_stock_uL']:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"F{r}", value=f"{step['vol_diluent_uL']:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            ws.row_dimensions[r].height = 16
            r += 1
        r += 1

    # ── Per-reaction titration additions ─────────────────────────────
    if tit_info and tit_info.get("per_reaction"):
        tit_diluent = tit_info.get("diluent", "Diluent")
        tit_block_vol = float(config["titrated_block"]["volume_uL"])
        reagent_name = tit_info.get("reagent_name", "?")

        _section_header(ws, r, f"PER-REACTION ADDITIONS: {reagent_name}")
        r += 1

        for cl, hdr in [("A", "#"), ("B", f"[{reagent_name}] (µM)"),
                        ("C", "Working (µM)"), ("D", f"Stock (µL)"),
                        ("E", f"{tit_diluent} (µL)"), ("F", "Total (µL)")]:
            _col_hdr(ws, f"{cl}{r}", hdr)
        r += 1

        for i, pt in enumerate(tit_info["per_reaction"]):
            bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
            final_c = pt["final_conc_uM"]
            work_c = pt["working_conc_uM"]

            if final_c == 0:
                label = "0 (ctrl)"
                v_stock = 0.0
                v_dil = tit_block_vol
            else:
                label = f"{final_c:.4g}"
                v_stock = tit_block_vol
                v_dil = 0.0

            _fmt(ws, f"A{r}", value=i + 1, bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"B{r}", value=label, bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"C{r}", value=f"{work_c:.4g}" if work_c > 0 else "—", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"D{r}", value=f"{v_stock:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"E{r}", value=f"{v_dil:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"F{r}", value=f"{tit_block_vol:.2f}", bg=bg, halign="center", size=9, border=_bdr())
            ws.row_dimensions[r].height = 16
            r += 1

        # Note about pre-mixed tubes
        r += 1
        ws.merge_cells(f"A{r}:F{r}")
        _fmt(ws, f"A{r}",
             value=f"Each tube is pre-diluted to working conc. Add {tit_block_vol:.1f} µL of the matching tube per reaction.",
             bg=_C["warn_bg"], fg=_C["warn_fg"], size=8, wrap=True, border=_bdr())
        ws.row_dimensions[r].height = 28
        r += 2

    # ── Constant block tables ────────────────────────────────────────
    const_blocks = compute_constant_block_volumes(config)
    for cb in const_blocks:
        _section_header(ws, r, f"{cb['block_name'].upper()} BLOCK ({cb['block_vol_uL']:.2f} µL/rxn)")
        r += 1
        for cl, hdr in [("A", "#"), ("B", "Reagent"), ("C", "Stock (µM)"),
                        ("D", "Aim (µM)"), ("E", "Reagent/rxn (µL)"),
                        ("F", "Diluent/rxn (µL)"), ("G", "Reagent total (µL)"),
                        ("H", "Diluent total (µL)")]:
            _col_hdr(ws, f"{cl}{r}", hdr)
        r += 1

        for i, rg in enumerate(cb["reagents"]):
            bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
            _fmt(ws, f"A{r}", value=i + 1, bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"B{r}", value=rg["name"], bg=bg, size=9, border=_bdr())
            _fmt(ws, f"C{r}", value=str(rg["stock"]), bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"D{r}", value=str(rg["aim"]), bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"E{r}", value=f"{rg['vol_per_rxn_uL']:.3f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"F{r}", value=f"{rg['vol_diluent_uL']:.3f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"G{r}", value=f"{rg['vol_total_uL']:.1f}", bg=bg, halign="center", size=9, border=_bdr())
            _fmt(ws, f"H{r}", value=f"{rg['vol_diluent_total_uL']:.1f}", bg=bg, halign="center", size=9, border=_bdr())
            ws.row_dimensions[r].height = 16
            r += 1
        r += 1

    # ── Plate diagram ────────────────────────────────────────────────
    _section_header(ws, r, "PLATE DIAGRAM")
    r += 1

    used_rows = sorted(set(w[0] for w in assignment), key=lambda x: utils.PLATE_ROWS.index(x))
    used_cols = sorted(set(int(w[1:]) for w in assignment))
    if used_rows and used_cols:
        ri_s = max(0, utils.PLATE_ROWS.index(used_rows[0]) - 1)
        ri_e = min(15, utils.PLATE_ROWS.index(used_rows[-1]) + 1)
        ci_s = max(1, min(used_cols) - 1)
        ci_e = min(24, max(used_cols) + 1)
    else:
        ri_s, ri_e, ci_s, ci_e = 0, 3, 1, 12

    # Condition colours
    cond_colours = {}
    for i, cond in enumerate(conditions):
        cond_colours[cond] = PALETTE[i % len(PALETTE)]

    # Column headers
    _fmt(ws, f"A{r}", value="", bg=_C["dark_blue"], border=_bdr())
    for ci, col in enumerate(range(ci_s, ci_e + 1)):
        cl = get_column_letter(ci + 2)
        _fmt(ws, f"{cl}{r}", value=col, bold=True, bg=_C["dark_blue"],
             fg=_C["white"], halign="center", size=8, border=_bdr())
    r += 1

    for ri2, row_letter in enumerate(utils.PLATE_ROWS[ri_s:ri_e + 1]):
        _fmt(ws, f"A{r}", value=row_letter, bold=True, bg=_C["dark_blue"],
             fg=_C["white"], halign="center", size=8, border=_bdr())
        for ci, col in enumerate(range(ci_s, ci_e + 1)):
            cl = get_column_letter(ci + 2)
            wid = f"{row_letter}{col}"
            cond = assignment.get(wid)
            if cond:
                idx = conditions.index(cond) + 1
                label = str(idx)
                bg = cond_colours[cond]
            else:
                label = ""
                bg = _C["white"] if ri2 % 2 == 0 else _C["light_blue"]
            _fmt(ws, f"{cl}{r}", value=label, bg=bg, fg=_C["dark_blue"],
                 halign="center", size=8, bold=bool(cond), border=_bdr())
        ws.row_dimensions[r].height = 16
        r += 1

    r += 1

    # ── Condition legend ─────────────────────────────────────────────
    _section_header(ws, r, "CONDITION LEGEND")
    r += 1

    # Build dynamic headers from condition details
    detail_keys = []
    if config["condition_details"]:
        detail_keys = list(config["condition_details"][0].keys())

    headers = ["#", "Condition"] + detail_keys + ["Wells"]
    col_letters = [get_column_letter(i + 1) for i in range(len(headers))]
    for cl, hdr in zip(col_letters, headers):
        _col_hdr(ws, f"{cl}{r}", hdr)
    r += 1

    # Build well → condition map
    cond_wells = {}
    for w in well_order:
        cond = assignment[w]
        cond_wells.setdefault(cond, []).append(w)

    for i, cond in enumerate(conditions):
        bg = cond_colours.get(cond, _C["white"])
        detail = config["condition_details"][i] if i < len(config["condition_details"]) else {}
        wells_str = ", ".join(cond_wells.get(cond, []))

        col_idx = 0
        _fmt(ws, f"{col_letters[col_idx]}{r}", value=i + 1, bold=True, bg=bg,
             halign="center", size=9, border=_bdr())
        col_idx += 1
        _fmt(ws, f"{col_letters[col_idx]}{r}", value=cond, bold=True, bg=bg,
             fg=_C["green_fg"], size=8, border=_bdr())
        col_idx += 1
        for key in detail_keys:
            val = detail.get(key, "")
            _fmt(ws, f"{col_letters[col_idx]}{r}", value=str(val), bg=bg,
                 halign="center", size=9, border=_bdr())
            col_idx += 1
        _fmt(ws, f"{col_letters[col_idx]}{r}", value=wells_str, bg=bg,
             size=8, wrap=True, border=_bdr())
        ws.row_dimensions[r].height = 18
        r += 1

    # ── Well-by-well reference ───────────────────────────────────────
    r += 1
    _section_header(ws, r, "WELL-BY-WELL REFERENCE")
    r += 1

    well_headers = ["Well", "Condition"] + detail_keys + ["Rep #"]
    well_col_letters = [get_column_letter(i + 1) for i in range(len(well_headers))]
    for cl, hdr in zip(well_col_letters, well_headers):
        _col_hdr(ws, f"{cl}{r}", hdr)
    r += 1

    rep_counters = {}
    for w in well_order:
        cond = assignment[w]
        rep_counters[cond] = rep_counters.get(cond, 0) + 1
        rep_num = rep_counters[cond]
        i = conditions.index(cond)
        bg = cond_colours.get(cond, _C["white"])
        detail = config["condition_details"][i] if i < len(config["condition_details"]) else {}

        col_idx = 0
        _fmt(ws, f"{well_col_letters[col_idx]}{r}", value=w, bold=True, bg=bg,
             halign="center", size=9, border=_bdr())
        col_idx += 1
        _fmt(ws, f"{well_col_letters[col_idx]}{r}", value=cond, bg=bg,
             fg=_C["green_fg"], size=8, border=_bdr())
        col_idx += 1
        for key in detail_keys:
            val = detail.get(key, "")
            _fmt(ws, f"{well_col_letters[col_idx]}{r}", value=str(val), bg=bg,
                 halign="center", size=9, border=_bdr())
            col_idx += 1
        _fmt(ws, f"{well_col_letters[col_idx]}{r}", value=rep_num, bg=bg,
             halign="center", size=9, border=_bdr())
        ws.row_dimensions[r].height = 16
        r += 1


def _build_metadata_sheet(ws, metadata: dict):
    """Build metadata sheet."""
    ws.merge_cells("A1:B1")
    c = ws["A1"]
    c.value = "METADATA — shown as annotation on figures"
    c.font = Font(name="Arial", bold=True, size=9, color=_C["warn_fg"])
    c.fill = PatternFill("solid", fgColor=_C["warn_bg"])
    c.alignment = Alignment(horizontal="left", vertical="center")
    c.border = Border(bottom=Side(style="medium", color=_C["dark_blue"]))
    ws.row_dimensions[1].height = 28

    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 30
    for cl, hdr in [("A", "Key"), ("B", "Value")]:
        _col_hdr(ws, f"{cl}2", hdr)

    for i, (k, v) in enumerate(metadata.items()):
        r = i + 3
        bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
        _fmt(ws, f"A{r}", value=k, bg=bg, size=9, border=_bdr())
        _fmt(ws, f"B{r}", value=v, bg=bg, size=9, border=_bdr())
        ws.row_dimensions[r].height = 18


def _build_mef_sheet(ws, mef_factors: dict):
    """Build MEF factors sheet."""
    ws.merge_cells("A1:B1")
    c = ws["A1"]
    c.value = "MEF FACTORS — channel name must match kinetic CSV filename"
    c.font = Font(name="Arial", bold=True, size=9, color=_C["warn_fg"])
    c.fill = PatternFill("solid", fgColor=_C["warn_bg"])
    c.alignment = Alignment(horizontal="left", vertical="center")
    c.border = Border(bottom=Side(style="medium", color=_C["dark_blue"]))
    ws.row_dimensions[1].height = 28

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 18
    for cl, hdr in [("A", "Channel"), ("B", "MEF factor")]:
        _col_hdr(ws, f"{cl}2", hdr)

    for i, (ch, fac) in enumerate(mef_factors.items()):
        r = i + 3
        bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
        _fmt(ws, f"A{r}", value=ch, bg=bg, size=9, border=_bdr())
        _fmt(ws, f"B{r}", value=fac, bg=bg, size=9, border=_bdr())
        ws.row_dimensions[r].height = 18

    # Empty rows for user to fill
    for i in range(len(mef_factors), len(mef_factors) + 6):
        r = i + 3
        bg = _C["light_blue"] if i % 2 == 0 else _C["white"]
        _fmt(ws, f"A{r}", bg=bg, size=9, border=_bdr())
        _fmt(ws, f"B{r}", bg=bg, size=9, border=_bdr())


# ── PDF generation using matplotlib ────────────────────────────────────────

def generate_guide_pdf(config: dict, assignment: dict, well_order: list,
                       conditions: list, output_path: str = None) -> str:
    """Generate a print-ready pipetting guide PDF using matplotlib.

    Parameters
    ----------
    config : dict
        Validated config from schema.build_config().
    assignment : dict
        Well-to-condition assignment {well: condition_name}.
    well_order : list
        Ordered list of well IDs.
    conditions : list
        Ordered list of condition names.
    output_path : str, optional
        Output PDF path. Defaults to pipetting_guide_<experiment_id>.pdf.

    Returns
    -------
    output_path : str
        Path to generated PDF file.
    """
    eid = config["experiment_id"]
    if output_path is None:
        output_path = f"pipetting_guide_{eid}.pdf"

    # Color scheme
    DARK_BLUE = "#2F5496"
    LIGHT_BLUE = "#D6E4F0"
    WHITE = "#FFFFFF"
    TEXT_COLOR = "#333333"

    # Create PDF with landscape orientation, suitable for lab notebook
    fig = plt.figure(figsize=(11, 14), dpi=100)
    fig.patch.set_facecolor('white')

    # Start at top, track y position
    y_pos = 0.98
    margin_left = 0.05
    margin_right = 0.95
    line_height = 0.012

    def add_section_title(ax, title, y):
        """Add a section title."""
        ax.text(0.5, y, title, ha='center', va='top', fontsize=14, weight='bold',
                color=DARK_BLUE, transform=ax.transAxes)
        return y - 0.02

    def add_table(ax, data, headers, y, row_height=0.015, col_widths=None):
        """Add a table to the plot."""
        if col_widths is None:
            col_widths = [1.0 / len(headers)] * len(headers)

        n_rows = len(data) + 1
        n_cols = len(headers)

        # Create cell colors and text
        cell_colors = []
        cell_text = []

        # Header row
        header_colors = [DARK_BLUE] * n_cols
        cell_colors.append(header_colors)
        cell_text.append(headers)

        # Data rows
        for i, row in enumerate(data):
            bg_color = LIGHT_BLUE if i % 2 == 0 else WHITE
            cell_colors.append([bg_color] * n_cols)
            cell_text.append(row)

        # Create table
        table = ax.table(cellText=cell_text, cellColours=cell_colors,
                        colWidths=col_widths, loc='upper left',
                        bbox=[margin_left, y - row_height * n_rows,
                              margin_right - margin_left, row_height * n_rows])

        table.auto_set_font_size(False)
        table.set_fontsize(8)

        # Format header cells
        for i in range(n_cols):
            table[(0, i)].set_text_props(weight='bold', color='white')

        # Format data cells
        for i in range(1, n_rows):
            for j in range(n_cols):
                cell = table[(i, j)]
                if j == 0:
                    cell.set_text_props(ha='center')
                cell.set_text_props(va='center')

        return y - row_height * n_rows - 0.01

    # Create main axes for all content
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    y = y_pos

    # ── Title ────────────────────────────────────────────────────────────
    ax.text(0.5, y, "PIPETTING GUIDE", ha='center', va='top', fontsize=16,
            weight='bold', color='white', transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor=DARK_BLUE, edgecolor=DARK_BLUE, pad=0.5))
    y -= 0.04

    # ── Experiment summary ───────────────────────────────────────────────
    y = add_section_title(ax, "EXPERIMENT SUMMARY", y)

    tit_name = config.get("titration_name", "—")
    tit_concs = config.get("titration_concs", [])
    grouped = config.get("grouped_variants", {})

    summary_items = [
        ("Experiment ID", config["experiment_id"]),
        ("Date", config["experiment_date"]),
        ("Operator", config.get("operator", "—")),
        ("Reaction volume", f"{config['reaction_vol']} µL"),
        ("Replicates", str(config["replicates"])),
        ("Curve model", config["curve_model"]),
        ("Titrated variable", tit_name or "none"),
        ("Titration points", str(len(tit_concs))),
        ("Plate region", config["plate_region"]),
        ("Total conditions", str(config["n_conditions"])),
        ("Total wells", str(len(well_order))),
    ]
    for gname, variants in grouped.items():
        summary_items.append((f"Grouped ({gname})", ", ".join(str(v) for v in variants)))

    summary_data = [[k, v] for k, v in summary_items]
    y = add_table(ax, summary_data, ["Key", "Value"], y, col_widths=[0.25, 0.7])

    # ── Block volumes summary ────────────────────────────────────────────
    y = add_section_title(ax, "BLOCK VOLUMES (per reaction)", y)

    block_data = []
    for i, b in enumerate(config["blocks"]):
        vol = b["volume_uL"]
        vol_str = f"{vol:.2f}" if isinstance(vol, (int, float)) else str(vol)
        block_data.append([str(i + 1), b["name"], vol_str, b["role"].upper()])

    y = add_table(ax, block_data, ["#", "Block", "Volume (µL)", "Role"], y,
                 col_widths=[0.08, 0.25, 0.2, 0.25])

    # ── Master mix table ─────────────────────────────────────────────────
    mm = compute_master_mix_volumes(config)
    if mm["components"]:
        y = add_section_title(ax, "MASTER MIX PREPARATION", y)

        mm_data = []
        for i, comp in enumerate(mm["components"]):
            mm_data.append([
                str(i + 1),
                comp["name"],
                str(comp["stock"]),
                str(comp["aim"]),
                f"{comp['vol_per_rxn_uL']:.2f}",
                f"{comp['vol_total_uL']:.1f}",
            ])
        # Add total row
        mm_data.append(["", "TOTAL", "", "", "", f"{mm['total_vol']:.1f}"])

        y = add_table(ax, mm_data,
                     ["#", "Component", "Stock", "Aim", "Per rxn (µL)", "Total (µL)"],
                     y, col_widths=[0.08, 0.25, 0.15, 0.15, 0.15, 0.15])

    # ── DNA block table ──────────────────────────────────────────────────
    dna_info = compute_dna_block_volumes(config)
    if dna_info.get("templates"):
        y = add_section_title(ax, "DNA BLOCK PREPARATION", y)

        dna_data = []
        for i, t in enumerate(dna_info["templates"]):
            row = [str(i + 1), t["name"], f"{t['conc_nM']:.1f}"]
            if "target_nM" in t:
                row.extend([
                    f"{t['target_nM']}",
                    f"{t['vol_dna_per_rxn_uL']:.3f}",
                    f"{t['vol_water_per_rxn_uL']:.3f}",
                    f"{t.get('vol_dna_total_uL', 0):.2f}",
                    f"{t.get('vol_water_total_uL', 0):.2f}",
                ])
            else:
                row.extend(["titrated", "varies", "varies", "varies", "varies"])
            dna_data.append(row)

        y = add_table(ax, dna_data,
                     ["#", "Template", "Stock (nM)", "Target (nM)",
                      "DNA/rxn (µL)", "H2O/rxn (µL)", "DNA total (µL)", "H2O total (µL)"],
                     y, col_widths=[0.08, 0.15, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])

    # ── Titration dilution prep ──────────────────────────────────────────
    tit_info = compute_titration_block_volumes(config)
    if tit_info and tit_info.get("dilution_steps"):
        y = add_section_title(ax, f"TITRATION PREP: {tit_info.get('reagent_name', '?')}", y)

        dil_data = []
        for step in tit_info["dilution_steps"]:
            dil_data.append([
                step["phase"],
                f"{step['from_conc_uM']:.2f}",
                f"{step['to_conc_uM']:.4f}",
                f"{step['dilution_factor']}x",
                f"{step['vol_stock_uL']:.2f}",
                f"{step['vol_diluent_uL']:.2f}",
            ])

        y = add_table(ax, dil_data,
                     ["Phase", "From (µM)", "To (µM)", "Factor", "Stock (µL)", "Diluent (µL)"],
                     y, col_widths=[0.12, 0.15, 0.15, 0.12, 0.15, 0.15])

    # ── Per-reaction titration additions ──────────────────────────────────
    if tit_info and tit_info.get("per_reaction"):
        tit_diluent = tit_info.get("diluent", "Diluent")
        tit_block_vol = float(config["titrated_block"]["volume_uL"])
        reagent_name = tit_info.get("reagent_name", "?")

        y = add_section_title(ax, f"PER-REACTION ADDITIONS: {reagent_name}", y)

        per_rxn_data = []
        for i, pt in enumerate(tit_info["per_reaction"]):
            final_c = pt["final_conc_uM"]
            work_c = pt["working_conc_uM"]

            if final_c == 0:
                label = "0 (ctrl)"
                v_stock = 0.0
                v_dil = tit_block_vol
            else:
                label = f"{final_c:.4g}"
                v_stock = tit_block_vol
                v_dil = 0.0

            per_rxn_data.append([
                str(i + 1),
                label,
                f"{work_c:.4g}" if work_c > 0 else "—",
                f"{v_stock:.2f}",
                f"{v_dil:.2f}",
                f"{tit_block_vol:.2f}",
            ])

        y = add_table(ax, per_rxn_data,
                     ["#", f"[{reagent_name}] (µM)", "Working (µM)",
                      "Stock (µL)", f"{tit_diluent} (µL)", "Total (µL)"],
                     y, col_widths=[0.08, 0.15, 0.15, 0.15, 0.15, 0.15])

    # ── Constant block tables ────────────────────────────────────────────
    const_blocks = compute_constant_block_volumes(config)
    for cb in const_blocks:
        y = add_section_title(ax, f"{cb['block_name'].upper()} BLOCK ({cb['block_vol_uL']:.2f} µL/rxn)", y)

        const_data = []
        for i, rg in enumerate(cb["reagents"]):
            const_data.append([
                str(i + 1),
                rg["name"],
                str(rg["stock"]),
                str(rg["aim"]),
                f"{rg['vol_per_rxn_uL']:.3f}",
                f"{rg['vol_diluent_uL']:.3f}",
                f"{rg['vol_total_uL']:.1f}",
                f"{rg['vol_diluent_total_uL']:.1f}",
            ])

        y = add_table(ax, const_data,
                     ["#", "Reagent", "Stock (µM)", "Aim (µM)", "Reagent/rxn (µL)",
                      "Diluent/rxn (µL)", "Reagent total (µL)", "Diluent total (µL)"],
                     y, col_widths=[0.08, 0.12, 0.1, 0.1, 0.15, 0.15, 0.15, 0.15])

    # ── Plate diagram (simplified color-coded grid) ───────────────────────
    y = add_section_title(ax, "PLATE DIAGRAM", y)

    used_rows = sorted(set(w[0] for w in assignment), key=lambda x: utils.PLATE_ROWS.index(x))
    used_cols = sorted(set(int(w[1:]) for w in assignment))
    if used_rows and used_cols:
        ri_s = max(0, utils.PLATE_ROWS.index(used_rows[0]) - 1)
        ri_e = min(15, utils.PLATE_ROWS.index(used_rows[-1]) + 1)
        ci_s = max(1, min(used_cols) - 1)
        ci_e = min(24, max(used_cols) + 1)
    else:
        ri_s, ri_e, ci_s, ci_e = 0, 3, 1, 12

    # Condition colours
    cond_colours = {}
    for i, cond in enumerate(conditions):
        hex_color = PALETTE[i % len(PALETTE)]
        cond_colours[cond] = "#" + hex_color

    # Draw plate grid
    y -= 0.02
    plate_y = y
    cell_width = (margin_right - margin_left) / (ci_e - ci_s + 2)
    cell_height = 0.012

    # Column headers
    for ci, col in enumerate(range(ci_s, ci_e + 1)):
        ax.text(margin_left + cell_width * (ci + 1.5), plate_y,
               str(col), ha='center', va='top', fontsize=7, weight='bold',
               color='white', transform=ax.transAxes,
               bbox=dict(boxstyle='round', facecolor=DARK_BLUE, pad=0.2))

    plate_y -= cell_height * 1.5

    # Row data
    for ri2, row_letter in enumerate(utils.PLATE_ROWS[ri_s:ri_e + 1]):
        ax.text(margin_left - 0.02, plate_y - cell_height / 2, row_letter,
               ha='right', va='center', fontsize=7, weight='bold',
               color='white', transform=ax.transAxes,
               bbox=dict(boxstyle='round', facecolor=DARK_BLUE, pad=0.2))

        for ci, col in enumerate(range(ci_s, ci_e + 1)):
            wid = f"{row_letter}{col}"
            cond = assignment.get(wid)
            if cond:
                idx = conditions.index(cond) + 1
                label = str(idx)
                bg_color = cond_colours[cond]
            else:
                label = ""
                bg_color = LIGHT_BLUE if ri2 % 2 == 0 else WHITE

            rect = Rectangle((margin_left + cell_width * ci, plate_y - cell_height),
                           cell_width, cell_height, linewidth=0.5,
                           edgecolor=DARK_BLUE, facecolor=bg_color,
                           transform=ax.transAxes)
            ax.add_patch(rect)

            if label:
                ax.text(margin_left + cell_width * (ci + 0.5), plate_y - cell_height / 2,
                       label, ha='center', va='center', fontsize=7, weight='bold',
                       color=DARK_BLUE, transform=ax.transAxes)

        plate_y -= cell_height

    y = plate_y - 0.015

    # ── Condition legend ─────────────────────────────────────────────────
    y = add_section_title(ax, "CONDITION LEGEND", y)

    # Build dynamic headers from condition details
    detail_keys = []
    if config["condition_details"]:
        detail_keys = list(config["condition_details"][0].keys())

    # Build well → condition map
    cond_wells = {}
    for w in well_order:
        cond = assignment[w]
        cond_wells.setdefault(cond, []).append(w)

    legend_data = []
    for i, cond in enumerate(conditions):
        detail = config["condition_details"][i] if i < len(config["condition_details"]) else {}
        wells_str = ", ".join(cond_wells.get(cond, []))

        row = [str(i + 1), cond]
        for key in detail_keys:
            row.append(str(detail.get(key, "")))
        row.append(wells_str)

        legend_data.append(row)

    legend_headers = ["#", "Condition"] + detail_keys + ["Wells"]
    y = add_table(ax, legend_data, legend_headers, y,
                 col_widths=[0.08] + [0.15] * (len(legend_headers) - 1))

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', dpi=100, bbox_inches='tight')
    plt.close(fig)

    return output_path


# ── Main entry point ─────────────────────────────────────────────────────

def run_planner(config: dict, output_path: str = None) -> Tuple[str, dict, list]:
    """Generate platemap .xlsx with pipetting guide from validated config.

    Parameters
    ----------
    config : dict
        Validated config from schema.build_config().
    output_path : str, optional
        Output file path. Defaults to experiment_platemap_<id>.xlsx.

    Returns
    -------
    output_path : str
    assignment : dict  {well: condition_name}
    conditions : list of str
    """
    eid = config["experiment_id"]
    if output_path is None:
        output_path = f"experiment_platemap_{eid}.xlsx"

    conditions = config["conditions"]
    replicates = config["replicates"]

    print(f"\n  Planning experiment {eid}")
    print(f"  {len(conditions)} conditions × {replicates} replicates "
          f"= {len(conditions) * replicates} wells")

    # Layout conditions on plate
    assignment, well_order = layout_conditions(
        conditions, config["plate_region"], replicates,
        block_rows=config["block_rows"],
        block_cols=config["block_cols"],
    )
    print(f"  Layout complete — {len(assignment)} wells assigned in {config['plate_region']}")

    # Build workbook
    wb = openpyxl.Workbook()

    ws_pm = wb.active
    ws_pm.title = "platemap"
    ws_pg = wb.create_sheet("pipetting_guide")
    ws_md = wb.create_sheet("metadata")
    ws_mef = wb.create_sheet("mef_factors")

    ws_pm.sheet_properties.tabColor = "2F5496"
    ws_pg.sheet_properties.tabColor = "833C00"
    ws_md.sheet_properties.tabColor = "2F5496"
    ws_mef.sheet_properties.tabColor = "2F5496"

    _build_platemap_sheet(ws_pm, assignment, config)
    _build_guide_sheet(ws_pg, assignment, well_order, conditions, config)
    _build_metadata_sheet(ws_md, config.get("metadata", {}))
    _build_mef_sheet(ws_mef, config.get("mef_factors", {}))

    wb.save(output_path)
    print(f"  Saved: {os.path.abspath(output_path)}")

    # Generate PDF pipetting guide
    pdf_output = output_path.replace(".xlsx", "").replace("experiment_platemap_", "pipetting_guide_") + "_pipetting_guide.pdf"
    if pdf_output.count("pipetting_guide") > 1:
        # Avoid double naming if replacement logic creates it
        pdf_output = f"pipetting_guide_{config['experiment_id']}.pdf"
    generate_guide_pdf(config, assignment, well_order, conditions, pdf_output)
    print(f"  Saved: {os.path.abspath(pdf_output)}")

    return output_path, assignment, conditions

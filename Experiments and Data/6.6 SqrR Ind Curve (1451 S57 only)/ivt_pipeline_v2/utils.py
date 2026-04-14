"""
Shared utility functions for the IVT pipeline.

Unit conversions, well coordinate math, and common helpers.
"""

import math
import numpy as np

# ── 384-well plate constants ──────────────────────────────────────────────

PLATE_ROWS = [chr(i) for i in range(ord("A"), ord("P") + 1)]  # A–P (16 rows)
PLATE_COLS = list(range(1, 25))                                 # 1–24
PLATE_SIZE = len(PLATE_ROWS) * len(PLATE_COLS)                  # 384

# BioTek Gen5 block row offsets (physical rows for each export block)
BLOCK_ROW_OFFSETS = [ord(r) - ord("A") for r in ["A", "E", "I", "M"]]


# ── Unit conversions ─────────────────────────────────────────────────────

def ng_to_nM(conc_ng_uL: float, length_bp: int) -> float:
    """Convert DNA concentration from ng/µL to nM.

    Formula: (conc_ng_uL / (length_bp × 660)) × 1e6
    """
    if length_bp <= 0 or conc_ng_uL <= 0:
        return 0.0
    return (conc_ng_uL / (length_bp * 660)) * 1e6


def nM_to_ng(conc_nM: float, length_bp: int) -> float:
    """Convert DNA concentration from nM to ng/µL."""
    return conc_nM * length_bp * 660 / 1e6


def uM_to_nM(conc_uM: float) -> float:
    """Convert µM to nM."""
    return conc_uM * 1000


# ── Pipetting helpers ────────────────────────────────────────────────────

def n_with_error(n: float, error_pct: float) -> float:
    """Apply pipetting error correction: n × (1 + error/100)."""
    return round(n * (1 + error_pct / 100), 4)


def dilution_volume(target_conc: float, stock_conc: float,
                    final_vol: float) -> float:
    """Volume of stock needed to reach target concentration in final_vol."""
    if stock_conc <= 0:
        return 0.0
    return (target_conc / stock_conc) * final_vol


# ── Concentration series generators ─────────────────────────────────────

def log_series(low: float, high: float, n_points: int,
               include_zero: bool = True) -> list:
    """Generate log-spaced concentration series.

    Returns sorted list of floats. If include_zero, prepends 0.0.
    """
    if n_points < 1:
        return [0.0] if include_zero else []
    pts = np.logspace(math.log10(low), math.log10(high), n_points).tolist()
    pts = [round(p, 6) for p in pts]
    if include_zero:
        pts = [0.0] + pts
    return pts


def linear_series(low: float, high: float, n_points: int,
                  include_zero: bool = True) -> list:
    """Generate linearly-spaced concentration series."""
    if n_points < 1:
        return [0.0] if include_zero else []
    pts = np.linspace(low, high, n_points).tolist()
    pts = [round(p, 6) for p in pts]
    if include_zero and pts[0] != 0.0:
        pts = [0.0] + pts
    return pts


# ── Well coordinate math ────────────────────────────────────────────────

def well_to_coords(well: str) -> tuple:
    """Convert well name to (row_index, col_index). 'B3' → (1, 2)."""
    row = PLATE_ROWS.index(well[0].upper())
    col = int(well[1:]) - 1
    return (row, col)


def coords_to_well(row_idx: int, col_idx: int) -> str:
    """Convert (row_index, col_index) to well name. (1, 2) → 'B3'."""
    return f"{PLATE_ROWS[row_idx]}{col_idx + 1}"


def parse_well_range(range_str: str) -> list:
    """Parse a well range string like 'A1:H12' into a sorted list of well names.

    Returns wells in row-major order (A1, A2, ... A12, B1, B2, ...).
    """
    parts = range_str.replace(" ", "").split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid well range: '{range_str}'. Expected 'X1:Y2'.")
    r1, c1 = well_to_coords(parts[0])
    r2, c2 = well_to_coords(parts[1])
    wells = []
    for r in range(min(r1, r2), max(r1, r2) + 1):
        for c in range(min(c1, c2), max(c1, c2) + 1):
            wells.append(coords_to_well(r, c))
    return wells


def to_physical_well(well: str, block_index: int) -> str:
    """Map Gen5 exported well name to physical 384-well position.

    Gen5 exports data in 4 blocks (A-D rows each). This maps back to
    physical rows A/E/I/M.
    """
    exp_row = well[0]
    col_part = well[1:]
    offset = BLOCK_ROW_OFFSETS[block_index % 4]
    phys_row = chr(ord("A") + offset + (ord(exp_row) - ord("A")))
    return f"{phys_row}{col_part}"


# ── Nice number helpers (for pipetting-friendly concentrations) ──────────

NICE_DIVISORS = [1, 2, 4, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000]


def propose_concentrations(master_stock: float, target_range: tuple,
                           n_points: int, spacing: str = "log",
                           include_zero: bool = True) -> list:
    """Generate pipetting-friendly concentration series.

    Snaps each concentration to the nearest 'nice' dilution from the
    master stock (whole-number divisors).
    """
    low, high = target_range
    if spacing == "log":
        raw = log_series(low, high, n_points, include_zero=False)
    else:
        raw = linear_series(low, high, n_points, include_zero=False)

    # Snap to nice dilution factors
    snapped = []
    for c in raw:
        if c <= 0:
            snapped.append(0.0)
            continue
        ratio = master_stock / c
        # Find nearest nice divisor
        best = min(NICE_DIVISORS, key=lambda d: abs(d - ratio))
        snapped.append(round(master_stock / best, 6))

    # Remove duplicates, keep order
    seen = set()
    unique = []
    for c in snapped:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    if include_zero:
        unique = [0.0] + unique

    return unique

"""
Plate reader data parser.

Converts kinetic .xlsx exports from multiple plate readers into standardized
kinetic CSVs with physical well positions as columns.

Supported readers:
  - biotek   : BioTek Synergy / Gen5 exports (384-well block-remapping)
  - varioskan: Thermo Varioskan Lux / SkanIt exports (direct well mapping)
  - auto     : auto-detect from file content (default)
"""

import os
import re
import datetime
import logging

import numpy as np
import pandas as pd
import openpyxl

from . import utils

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════
# ═══ AUTO-DETECTION ═══
# ═════════════════════════════════════════════════════════════════════════

def detect_reader(xlsx_path: str) -> str:
    """Auto-detect which plate reader generated the file.

    Heuristics:
      - Varioskan: has sheets named like "Fluorescence *" or "General information"
      - BioTek: has "Time" header in column B and block-based layout
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    sheet_names = wb.sheetnames

    # Varioskan fingerprint: specific sheet names from SkanIt software
    varioskan_markers = {"General information", "Session information",
                         "Instrument information", "Protocol parameters"}
    if varioskan_markers & set(sheet_names):
        wb.close()
        return "varioskan"

    # Check for Fluorescence sheets (also Varioskan)
    if any(s.startswith("Fluorescence") or s.startswith("Absorbance")
           or s.startswith("Luminescence") for s in sheet_names):
        wb.close()
        return "varioskan"

    # BioTek fingerprint: single sheet with "Time" in header
    ws = wb.active
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i > 50:
            break
        if len(row) > 1 and row[1] == "Time":
            wb.close()
            return "biotek"

    wb.close()
    return "biotek"  # default fallback


# ═════════════════════════════════════════════════════════════════════════
# ═══ MAIN DISPATCH ═══
# ═════════════════════════════════════════════════════════════════════════

def process_file(xlsx_path: str, output_dir: str = None,
                 reader: str = "auto") -> list:
    """Parse a plate reader .xlsx export into kinetic CSVs.

    Parameters
    ----------
    xlsx_path : str
        Path to the raw .xlsx export.
    output_dir : str, optional
        Directory for output CSVs. Defaults to same directory as input.
    reader : str
        Plate reader type: "biotek", "varioskan", or "auto" (default).

    Returns
    -------
    list of (csv_path, channel_name) tuples
    """
    if output_dir is None:
        output_dir = os.path.dirname(xlsx_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    if reader == "auto":
        reader = detect_reader(xlsx_path)
        logger.info(f"  Auto-detected plate reader: {reader}")

    if reader == "varioskan":
        return _process_varioskan(xlsx_path, output_dir)
    elif reader == "biotek":
        return _process_biotek(xlsx_path, output_dir)
    else:
        raise ValueError(f"Unknown plate reader: '{reader}'. "
                         f"Use 'biotek', 'varioskan', or 'auto'.")


# ═════════════════════════════════════════════════════════════════════════
# ═══ VARIOSKAN LUX / SKANIT PARSER ═══
# ═════════════════════════════════════════════════════════════════════════

# Pattern to extract well ID from Varioskan column headers like "Un0001 (A01)"
_VARIOSKAN_WELL_RE = re.compile(r"\(([A-P])(\d{1,2})\)")


def _parse_varioskan_well(header: str) -> str:
    """Extract physical well name from Varioskan column header.

    'Un0001 (A01)' → 'A1'
    'Un0025 (B01)' → 'B1'
    """
    m = _VARIOSKAN_WELL_RE.search(header)
    if m:
        row_letter = m.group(1)
        col_num = int(m.group(2))  # strip leading zero
        return f"{row_letter}{col_num}"
    return None


def _process_varioskan(xlsx_path: str, output_dir: str) -> list:
    """Parse Varioskan Lux / SkanIt .xlsx export.

    Format:
      - Data sheets named "Fluorescence 1_01", "Absorbance 1_01", etc.
      - Row 4: channel name (e.g., "Fluorescence 1")
      - Row 5: wavelength info (e.g., "Ex 487 nm, Em 510 nm")
      - Row 9: header → "Reading | avg. time [s] | Un0001 (A01) | Un0002 (A02) | ..."
      - Row 10+: data → reading_num | time_seconds | value | value | ...
      - Wells are directly addressable (no block remapping needed)
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    base = os.path.splitext(os.path.basename(xlsx_path))[0]
    results = []

    # Find data sheets (Fluorescence, Absorbance, Luminescence)
    data_sheets = [s for s in wb.sheetnames
                   if any(s.startswith(prefix) for prefix in
                          ("Fluorescence", "Absorbance", "Luminescence"))]

    if not data_sheets:
        logger.warning(f"No data sheets found in {xlsx_path}")
        wb.close()
        return []

    for sheet_name in data_sheets:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))

        # Extract channel name from row 4 (index 4)
        channel = "unknown"
        for ri in range(min(8, len(rows))):
            val = rows[ri][0] if rows[ri] else None
            if isinstance(val, str) and any(val.startswith(p) for p in
                                             ("Fluorescence", "Absorbance",
                                              "Luminescence")):
                channel = val.strip()
                break

        # Extract wavelength info from row 5
        wavelength_info = ""
        for ri in range(min(8, len(rows))):
            val = rows[ri][0] if rows[ri] else None
            if isinstance(val, str) and ("Ex " in val or "nm" in val):
                wavelength_info = val.strip()
                break

        # Find header row (contains "avg. time" or "Reading")
        header_row_idx = None
        for ri in range(min(15, len(rows))):
            row = rows[ri]
            for cell in row:
                if isinstance(cell, str) and "avg. time" in cell.lower():
                    header_row_idx = ri
                    break
            if header_row_idx is not None:
                break

        if header_row_idx is None:
            logger.warning(f"  No header row found in sheet '{sheet_name}'")
            continue

        header = rows[header_row_idx]

        # Build column → well mapping from header
        col_to_well = {}
        for j, cell in enumerate(header):
            if not isinstance(cell, str):
                continue
            well = _parse_varioskan_well(cell)
            if well:
                col_to_well[j] = well

        if not col_to_well:
            logger.warning(f"  No well columns found in sheet '{sheet_name}'")
            continue

        # Find time column (the one with "avg. time")
        time_col = None
        for j, cell in enumerate(header):
            if isinstance(cell, str) and "avg. time" in cell.lower():
                time_col = j
                break

        if time_col is None:
            logger.warning(f"  No time column found in sheet '{sheet_name}'")
            continue

        # Parse data rows
        times = []
        well_data = {w: [] for w in col_to_well.values()}

        for ri in range(header_row_idx + 1, len(rows)):
            row = rows[ri]
            if row is None or len(row) <= time_col:
                break

            # Time value (in seconds)
            t_val = row[time_col]
            if t_val is None:
                break
            try:
                t_sec = float(t_val)
            except (ValueError, TypeError):
                break

            t_min = round(t_sec / 60.0, 4)
            times.append(t_min)

            # Well values
            for j, well in col_to_well.items():
                if j < len(row) and row[j] is not None:
                    try:
                        well_data[well].append(float(row[j]))
                    except (ValueError, TypeError):
                        well_data[well].append(np.nan)
                else:
                    well_data[well].append(np.nan)

        if not times:
            logger.warning(f"  No data rows in sheet '{sheet_name}'")
            continue

        # Build DataFrame
        wells_sorted = sorted(well_data.keys(),
                               key=lambda w: (w[0], int(w[1:])))
        data = {"time_min": times}
        for well in wells_sorted:
            vals = well_data[well]
            if len(vals) == len(times):
                data[well] = vals

        df = pd.DataFrame(data)

        # Save CSV
        safe_ch = channel.replace("/", "_").replace("\\", "_").replace(" ", "_")
        csv_name = f"{base}_{safe_ch}_kinetic.csv"
        csv_path = os.path.join(output_dir, csv_name)
        df.to_csv(csv_path, index=False)

        n_wells = len([c for c in df.columns if c != "time_min"])
        logger.info(f"  [{sheet_name}] → {csv_path} "
                     f"({n_wells} wells, {len(times)} timepoints)")
        print(f"  Parsed {sheet_name}: {n_wells} wells, "
              f"{len(times)} readings, channel={channel}")
        if wavelength_info:
            print(f"    {wavelength_info}")

        results.append((csv_path, channel))

    wb.close()
    return results


# ═════════════════════════════════════════════════════════════════════════
# ═══ BIOTEK / GEN5 PARSER ═══
# ═════════════════════════════════════════════════════════════════════════

def _time_to_min(t):
    """Convert datetime.time to minutes since midnight."""
    return t.hour * 60 + t.minute + t.second / 60.0


def _parse_date(rows):
    """Extract date from first 30 rows of Gen5 export."""
    for row in rows[:30]:
        if row[0] == "Date" and row[1] is not None:
            d = row[1]
            return d.strftime("%Y-%m-%d") if isinstance(d, datetime.datetime) else str(d)
    return ""


def _find_blocks(rows):
    """Locate data blocks in Gen5 export.

    Returns list of dicts with: channel, header_row, data_start, data_end, col_map
    """
    header_idx = [i for i, r in enumerate(rows) if len(r) > 1 and r[1] == "Time"]
    if not header_idx:
        return []

    canonical = rows[header_idx[0]]
    exported_map = {j: v.strip() for j, v in enumerate(canonical)
                    if j > 2 and isinstance(v, str) and v.strip()}

    blocks = []
    for hi in header_idx:
        channel = "unknown"
        for scan in range(max(0, hi - 5), hi):
            val = rows[scan][0]
            if isinstance(val, str) and val.strip() and val.strip() != "Date":
                channel = val.strip()
                break

        data_start = hi + 1
        data_end = data_start
        for ri in range(data_start, len(rows)):
            if rows[ri][1] is None or not isinstance(rows[ri][1], datetime.time):
                break
            data_end = ri + 1

        blocks.append({
            "channel": channel,
            "header_row": hi,
            "data_start": data_start,
            "data_end": data_end,
            "col_map": exported_map,
        })

    return blocks


def _process_biotek(xlsx_path: str, output_dir: str) -> list:
    """Parse a BioTek Gen5 .xlsx export into kinetic CSVs.

    Gen5 exports 384-well data in 4 blocks (A-D, E-H, I-L, M-P).
    Each block maps back to physical rows via BLOCK_ROW_OFFSETS.
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    blocks = _find_blocks(rows)
    if not blocks:
        logger.warning(f"No data blocks found in {xlsx_path}")
        return []

    base = os.path.splitext(os.path.basename(xlsx_path))[0]
    results = []

    # Group blocks by channel
    channel_blocks = {}
    for b in blocks:
        channel_blocks.setdefault(b["channel"], []).append(b)

    for channel, ch_blocks in channel_blocks.items():
        all_times = set()
        well_data = {}

        for block_idx, block in enumerate(ch_blocks):
            col_map = block["col_map"]
            for ri in range(block["data_start"], block["data_end"]):
                row = rows[ri]
                t = row[1]
                if not isinstance(t, datetime.time):
                    continue
                t_min = round(_time_to_min(t), 4)
                all_times.add(t_min)

                for j, exported_well in col_map.items():
                    if j >= len(row):
                        continue
                    val = row[j]
                    if val is None:
                        continue
                    try:
                        val = float(val)
                    except (ValueError, TypeError):
                        continue

                    phys = utils.to_physical_well(exported_well, block_idx)
                    if phys not in well_data:
                        well_data[phys] = {}
                    well_data[phys][t_min] = val

        if not all_times:
            continue

        times = sorted(all_times)
        wells = sorted(well_data.keys(), key=lambda w: (w[0], int(w[1:])))
        data = {"time_min": times}
        for well in wells:
            data[well] = [well_data[well].get(t, np.nan) for t in times]

        df = pd.DataFrame(data)

        safe_channel = channel.replace("/", "_").replace("\\", "_").replace(" ", "_")
        csv_name = f"{base}_{safe_channel}_kinetic.csv"
        csv_path = os.path.join(output_dir, csv_name)
        df.to_csv(csv_path, index=False)

        n_wells = len([c for c in df.columns if c != "time_min"])
        logger.info(f"  Saved {csv_path} ({n_wells} wells, {len(times)} timepoints)")
        print(f"  Parsed BioTek: {n_wells} wells, {len(times)} readings, "
              f"channel={channel}")
        results.append((csv_path, channel))

    return results


# ═════════════════════════════════════════════════════════════════════════
# ═══ KINETIC CSV LOADER ═══
# ═════════════════════════════════════════════════════════════════════════

def load_kinetic_csv(csv_path: str) -> pd.DataFrame:
    """Load a kinetic CSV and return DataFrame with time_min as first column."""
    df = pd.read_csv(csv_path)
    if "time_min" not in df.columns:
        raise ValueError(f"Expected 'time_min' column in {csv_path}")
    return df

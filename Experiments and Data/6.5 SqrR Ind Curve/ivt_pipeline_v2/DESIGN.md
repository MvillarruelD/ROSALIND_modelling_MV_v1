# IVT Pipeline v2 — Design Document

## Core Principle

**One YAML file = one experiment.** This file is the single source of truth that
drives both platemap/pipetting-guide generation AND downstream data analysis.
You write it once before the experiment; when data comes back, the same file
tells the analysis code what was titrated, what model to fit, and how to label
the axes.

---

## The Block Abstraction

Every TX-TL reaction is a series of **addition steps** (blocks) that together
fill the reaction volume. Each block has:

- A **name** (master_mix, dna, transcription_factor, inducer, polymerase, …)
- A **volume** in µL (or "auto" for master_mix, which fills the remainder)
- A **role**: `constant`, `titrated`, or `grouped`
  - `constant` — same concentration in every well
  - `titrated` — THIS is the independent variable (x-axis). Exactly one block
    must have this role per experiment.
  - `grouped` — multiple variants that each get their own curve (e.g., different
    DNA operators). Each variant is plotted as a separate series.

The **condition space** is:  grouped_variants × titrated_concentrations

For example: 3 DNA operators (grouped) × 7 inducer concentrations (titrated)
= 21 unique conditions × N replicates.

---

## YAML Schema (annotated)

```yaml
# ─── Experiment identity ───────────────────────────────────────
experiment:
  id: "6_01"                    # Required. Used in filenames.
  date: "2026-04-06"            # Optional. Auto-filled if omitted.
  operator: "Matias"            # Optional.
  notes: "SqrR Selex Rep Curve"  # Optional.

# ─── Reaction parameters ──────────────────────────────────────
reaction:
  volume_uL: 10.0
  replicates: 2                 # Technical replicates per condition
  pipetting_error_pct: 10       # Extra volume to prepare
  min_pipettable_uL: 0.5       # Smallest volume you trust

# ─── Addition blocks (in order of pipetting) ──────────────────
blocks:

  # --- Master mix (always first) ---
  - name: master_mix
    volume_uL: auto             # Fills remaining after all other blocks
    components:                 # List of reagents at fixed concentrations
      - {name: "T7 IVT 10x Buffer", stock: 10.0, aim: 1}
      - {name: "rNTP mix", stock: 25.0, aim: 2.5}
      - {name: "TIPP", stock: 2, aim: 0.015}
      - {name: "DFHBI-1T", stock: 4, aim: 0.020}
      - {name: "DTT", stock: 1, aim: 0.0}
        
      # If RNAP goes in master mix (activator experiments):
      #- {name: "T7 RNAP", stock_uM: 13.3, aim_uM: 0.8}

  # --- DNA block ---
  - name: dna
    role: grouped               # Each template = one curve in the plot
    volume_uL: 0.5
    templates:
      - {name: "1451", conc_ng_uL: 260, length_bp: 443, target_nM: 25}
      - {name: "0785", conc_ng_uL: 230, length_bp: 323, target_nM: 25}
      - {name: "Seq1", conc_ng_uL: 270, length_bp: 443, target_nM: 25}
      - {name: "Seq57", conc_ng_uL: 230, length_bp: 443, target_nM: 25}

  - name: transcription_factor
    role: titrated                # independent variable (x-axis)
    volume_uL: 3.5
    reagents:
      - name: "SqrR"
        stock_uM: 53
        range_uM: [0.025, 2]
        n_points: 12
        include_zero: true
        spacing: log
        diluent: "1x IVT buffer"

  - name: polymerase
    role: constant                # RNAP added after TF equilibration
    volume_uL: 1
    reagents:
      - {name: "T7 RNAP", stock_uM: 50, aim_uM: 5}

# ─── Plate layout ─────────────────────────────────────────────
plate:
  region: "A1:D24"
  block_rows: 1                 # Replicate block geometry
  block_cols: 2                 # block_rows × block_cols must = replicates

# ─── Analysis settings ────────────────────────────────────────
analysis:
  curve_model: auto             # auto, hill_induction, hill_repression
  endpoint_hours: [1]
  r2_threshold: 0.95
  outlier_method: grubbs        # grubbs or iqr
  outlier_alpha: 0.02
  dpi: 300
  export_formats: [png]
```

---

## Example Configs for Each Experiment Type

### 1. Induction Dose-Response (your current standard)
- DNA: `grouped` (multiple operators, each gets its own curve)
- TF: `constant`, `in_master_mix: true`
- Inducer: `titrated` (x-axis = inducer concentration)
- RNAP: in master_mix components
- Curve model: `hill_induction`

### 2. Repression / TF Titration
- DNA: `grouped`
- TF: `titrated` (x-axis = TF concentration)
- Inducer: omitted entirely (or constant if testing basal repression with inducer)
- RNAP: separate block, `role: constant` (NOT in master mix)
- Curve model: `hill_repression`

### 3. Polymerase Titration
- DNA: `grouped` or `constant` (single template)
- TF: `constant` or omitted
- Inducer: omitted or `constant`
- RNAP: `titrated` (x-axis = RNAP concentration)
- Curve model: `hill_induction` (signal goes up with more RNAP)

### 4. DNA Titration
- DNA: `titrated` (x-axis = DNA concentration in nM)
- TF: `constant`
- Inducer: omitted or `constant`
- RNAP: in master_mix or separate constant block
- Curve model: `hill_induction` or `saturation`

### 5. Selectivity Screen
- DNA: `grouped` (multiple operator–TF pairs)
- TF: `constant`
- Inducer: `grouped` (multiple metals, each at fixed concentrations)
  - Special: when inducer is `grouped` instead of `titrated`, each
    inducer becomes a categorical variable (bar chart, not curve)
- RNAP: in master_mix
- Curve model: `none` (no curve fitting — bar/heatmap comparison)

---

## How the Pipeline Uses the YAML

### Step 1: Plan (before experiment)
```
python -m ivt_pipeline plan experiment.yaml
```
Reads the YAML → generates:
- `experiment_platemap_5_01.xlsx` (well assignments + formatting)
- `pipetting_guide_5_01.xlsx` or `.pdf` (volumes for each block)
- Prints summary to console

### Step 2: Analyze (after data collection)
```
python -m ivt_pipeline analyze experiment.yaml --raw data1.xlsx data2.xlsx
```
Reads the SAME YAML → knows:
- Which block is titrated → that's the x-axis
- Which block is grouped → those are the curve series
- What curve model to fit
- All analysis parameters

Generates: kinetic plots, endpoint scatter, curve fits, heatmaps, CSVs.

### Step 3: Multi-replicate (optional)
```
python -m ivt_pipeline multirep experiment.yaml --replicates rep_a.yaml rep_b.yaml
```

---

## Module Structure

```
ivt_pipeline_v2/
├── __init__.py
├── __main__.py              # CLI entry point (plan / analyze / multirep)
├── schema.py                # YAML loader, validator, default-filler
├── blocks.py                # Block abstraction, condition generator
├── planner.py               # Platemap + pipetting guide generation
├── parser.py                # BioTek Gen5 .xlsx → kinetic CSV
├── analysis.py              # Smoothing, outlier detection, endpoint extraction
├── fitting.py               # Hill curve fitting (induction + repression models)
├── plotting.py              # All visualization (kinetics, endpoints, heatmaps)
├── multirep.py              # Multi-replicate aggregation
├── utils.py                 # Shared helpers (unit conversions, well math)
└── templates/               # Example YAML configs
    ├── induction.yaml
    ├── repression.yaml
    ├── selectivity.yaml
    ├── dna_titration.yaml
    └── polymerase_titration.yaml
```

---

## Key Design Decisions

1. **Any block can be titrated.** The system doesn't know about "inductors" vs
   "repressors" — it only knows that one block has `role: titrated`. This makes
   it trivially extensible to new experiment types.

2. **`in_master_mix` flag.** When a block's reagent has `in_master_mix: true`,
   its components get folded into the master mix calculation and the block volume
   becomes pure diluent. This handles the TF-in-mix vs TF-separate case cleanly.

3. **Curve model auto-detection.** If `analysis.curve_model: auto`:
   - If titrated block is inducer → `hill_induction`
   - If titrated block is transcription_factor → `hill_repression`
   - If titrated block is dna or polymerase → `hill_induction` (saturation)
   - If no titrated block (selectivity) → `none`

4. **Grouped blocks produce separate curves.** If DNA has 3 operators and
   inducer has 7 concentrations, you get 3 curves of 7 points each. If BOTH
   DNA and inducer are `grouped` (selectivity), you get a matrix/heatmap.

5. **Backward compatibility.** The new pipeline can import the old
   `biotek_pipeline.py` parser and well-mapping functions — no need to rewrite
   the BioTek Gen5 parsing logic.

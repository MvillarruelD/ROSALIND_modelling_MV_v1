# IVT Pipeline v2

Block-based planning and analysis for in vitro transcription (IVT) experiments.
One YAML file drives both platemap/pipetting guide generation and downstream data analysis.

---

## Running from any directory

Copy these three things into your experiment folder:

```
your_experiment_folder/       ← anywhere on your computer
├── ivt_pipeline_v2/          ← copy the whole folder
├── IVT_Workbench_v2.ipynb    ← copy from ivt_pipeline_v2/
└── experiment.yaml           ← copy from ivt_pipeline_v2/templates/
```

The notebook imports the package from the same directory via `sys.path.insert(0, os.getcwd())`.
No pip install needed — if `ivt_pipeline_v2/` is next to the notebook, it works.

---

## Starting a new experiment

### 1 — Copy three things into your experiment folder

| What | Where to get it |
|---|---|
| `ivt_pipeline_v2/` folder | Copy the entire folder |
| `IVT_Workbench_v2.ipynb` | From inside `ivt_pipeline_v2/` |
| `experiment.yaml` | From `ivt_pipeline_v2/templates/<type>.yaml` |

Pick the template that matches your experiment type:

| Template | What is titrated | Curve model |
|---|---|---|
| `induction.yaml` | Inducer concentration | Hill induction |
| `repression.yaml` | TF concentration | Hill repression |
| `polymerase_titration.yaml` | RNAP concentration | Hill induction |
| `dna_titration.yaml` | DNA concentration | Hill induction |
| `selectivity.yaml` | Nothing (categorical) | Bar chart / heatmap |

### 2 — Edit the YAML

Fill in your actual values. The required fields are:

```yaml
experiment:
  id: "6_01"          # used in output filenames
  operator: "Matias"

reaction:
  volume_uL: 10.0
  replicates: 2

blocks:
  - name: master_mix
    volume_uL: auto
    components:
      - {name: "T7 IVT 10x Buffer", stock: 10.0, aim: 1}
      - {name: "rNTP mix",           stock: 25.0, aim: 2.5}
      - {name: "TIPP",               stock: 2,    aim: 0.015}
      - {name: "DFHBI-1T",           stock: 4,    aim: 0.020}
      - {name: "DTT",                stock: 1,    aim: 0.0}
      # Add T7 RNAP here if it goes in master mix

  - name: dna
    role: grouped          # one curve per template
    volume_uL: 0.5
    templates:
      - {name: "1451", conc_ng_uL: 260, length_bp: 443, target_nM: 25}

  - name: transcription_factor
    role: titrated         # the x-axis variable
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
    role: constant
    volume_uL: 1
    reagents:
      - {name: "T7 RNAP", stock_uM: 50, aim_uM: 5}

plate:
  region: "A1:H24"   # must fit conditions × replicates wells
  block_rows: 1
  block_cols: 2      # block_rows × block_cols must equal replicates

analysis:
  curve_model: auto  # auto-detected from which block is titrated
  endpoint_hours: [1]
  dpi: 300
  export_formats: [png]
```

**Block roles:**
- `constant` — same in every well
- `titrated` — the x-axis (exactly one per experiment)
- `grouped` — separate curve per variant (e.g., each DNA template)

**Curve model auto-detection:**
- TF titrated → `hill_repression`
- Inducer / RNAP / DNA titrated → `hill_induction`
- No titrated block → `none` (bar charts)

### 3 — Run the notebook

Open `IVT_Workbench_v2.ipynb` from your experiment folder. The first cell finds the pipeline automatically regardless of where your folder is.

Cells in order:
1. **Setup** — imports (run once)
2. **Load config** — reads your YAML, prints summary
3. **Plan** — generates `experiment_platemap_<id>.xlsx` with pipetting guide
4. **Parse** — converts raw plate reader `.xlsx` to tidy kinetic CSVs
5. **Analyze** — smoothing, outlier removal, endpoint extraction, curve fitting
6. **Fits** — prints Hill curve parameters (IC50, EC50, n, R²)
7. **Plots** — saves kinetic traces, dose-response curves, heatmaps
8. **Multi-rep** — aggregate biological replicates (optional)

### 4 — Or use the CLI

```bash
# From your experiment folder:
python -m ivt_pipeline_v2 summary  experiment.yaml
python -m ivt_pipeline_v2 plan     experiment.yaml
python -m ivt_pipeline_v2 analyze  experiment.yaml --raw raw_data.xlsx
python -m ivt_pipeline_v2 multirep experiment.yaml \
    --reps rep_a:rep_a_data.xlsx rep_b:rep_b_data.xlsx --error SEM
```

Run from your experiment folder (where `ivt_pipeline_v2/` is located).

---

## Plate reader support

| Reader | Format | Detection |
|---|---|---|
| Thermo Varioskan Lux | Well headers like `Un0001 (A01)`, time in seconds | Auto |
| BioTek Synergy / Gen5 | 4-block structure, time in HH:MM:SS | Auto |

Auto-detection is on by default. Override with `plate_reader: varioskan` in the YAML `analysis:` section, or `--reader varioskan` on the CLI.

---

## Multi-replicate analysis

In the notebook (cell 8), define your replicates:

```python
replicates = [
    {'label': 'rep_a', 'raw_files': ['rep_a_data.xlsx'], 'platemap': None},
    {'label': 'rep_b', 'raw_files': ['rep_b_data.xlsx'], 'platemap': None},
]
mr_result = run_multirep(config, replicates, error_mode='SEM')
```

Each replicate can have its own raw file and platemap. If `platemap` is `None` the default `experiment_platemap_<id>.xlsx` is used.

---

## Common issues

**`ValueError: Need X wells but only Y available`**
Expand `plate.region` in your YAML. Wells needed = conditions × replicates.
Conditions = (number of grouped variants) × (number of titration points).

**`ModuleNotFoundError: No module named 'ivt_pipeline_v2'`**
Make sure `ivt_pipeline_v2/` is in the same directory as the notebook.

**DNA volume warning (`target nM exceeds stock nM`)**
Your DNA stock is too dilute for the block volume. Either increase `volume_uL` for the DNA block or dilute the template less before the experiment.

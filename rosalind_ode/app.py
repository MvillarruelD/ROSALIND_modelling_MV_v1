"""
ROSALIND ODE Model — Interactive Streamlit Simulator
=====================================================
Run: streamlit run rosalind_ode/app.py
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import pandas as pd
import sys
import os
import io
import itertools
from typing import Dict, List, Optional, Tuple
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rosalind_ode.model import ROSALINDModel
from rosalind_ode.parameters import get_system_params, list_systems, ParameterSet


# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="ROSALIND Simulator",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  /* Header bar */
  .app-header {
    background: linear-gradient(135deg, #1a3a5c 0%, #2e6da4 60%, #3d8fb5 100%);
    border-radius: 12px;
    padding: 22px 30px 16px 30px;
    margin-bottom: 18px;
    color: white;
  }
  .app-header h1 { font-size: 2rem; font-weight: 700; margin: 0; color: white; }
  .app-header p  { font-size: 0.95rem; margin: 6px 0 0 0; color: #c8e0f4; opacity: 0.92; }

  /* Info cards */
  .info-card {
    background: #f7fafd;
    border: 1px solid #d0e3f5;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }
  .info-card h4 { color: #1a3a5c; margin-top: 0; font-size: 1.05rem; }

  /* Metric cards */
  [data-testid="stMetricValue"] { font-size: 18px; font-weight: 600; }
  [data-testid="stMetricLabel"] { font-size: 12px; color: #666; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #eef4fb;
    border-radius: 10px 10px 0 0;
    padding: 6px 8px 0 8px;
  }
  .stTabs [data-baseweb="tab-list"] button {
    font-size: 13px;
    font-weight: 500;
    border-radius: 8px 8px 0 0;
    padding: 8px 14px;
  }
  .stTabs [aria-selected="true"] { background: white !important; }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #f4f8fc; }
  [data-testid="stSidebar"] .block-container { padding-top: 1rem; }

  /* Section dividers */
  .section-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #5b7fa6;
    text-transform: uppercase;
    margin: 14px 0 6px 0;
    border-bottom: 1px solid #d0e3f5;
    padding-bottom: 4px;
  }

  /* Expander polish */
  div[data-testid="stExpander"] details summary p { font-weight: 600; color: #1a3a5c; }
</style>
""", unsafe_allow_html=True)

# Colorblind-friendly Tableau 10
PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
]

DNA_PRESETS_NM = [2.5, 5.0, 10.0, 25.0, 50.0, 100.0]


# ═══════════════════════════════════════════════════════════════════════════
# PNG EXPORT
# ═══════════════════════════════════════════════════════════════════════════

def fig_to_png(fig, annotation_text: str = "", width=1600, height=900):
    """Export Plotly figure to PNG bytes, with optional parameter annotation."""
    try:
        export_fig = go.Figure(fig)
        if annotation_text:
            export_fig.add_annotation(
                text=annotation_text,
                xref="paper", yref="paper",
                x=0.0, y=-0.08,
                xanchor="left", yanchor="top",
                showarrow=False,
                font=dict(size=9, color="#555"),
                align="left",
            )
            export_fig.update_layout(margin=dict(b=max(
                export_fig.layout.margin.b or 60, 120)))
        buf = pio.to_image(export_fig, format="png", width=width,
                           height=height, scale=2)
        return buf
    except Exception as e:
        return None


def png_download_button(fig, filename, annotation_text="", key=None):
    """Render a PNG download button."""
    png = fig_to_png(fig, annotation_text)
    if png:
        st.download_button(
            "Export PNG",
            data=png,
            file_name=filename,
            mime="image/png",
            key=key,
        )
    else:
        st.caption("(PNG export unavailable — Chrome not found in this environment)")


# ═══════════════════════════════════════════════════════════════════════════
# HILL EQUATION FITTING
# ═══════════════════════════════════════════════════════════════════════════

def _hill_act(x, fmin, fmax, ec50, n):
    return fmin + (fmax - fmin) * x**n / (ec50**n + x**n)

def _hill_rep(x, fmin, fmax, ic50, n):
    return fmax - (fmax - fmin) * x**n / (ic50**n + x**n)


def fit_hill(concs, fluor) -> Optional[dict]:
    """4-parameter Hill fit. Returns None if insufficient dynamic range."""
    fmin_d, fmax_d = np.min(fluor), np.max(fluor)
    if fmax_d <= fmin_d * 1.05 or len(concs) < 4:
        return None
    mask = concs > 0
    x, y = concs[mask], fluor[mask]
    if len(x) < 4:
        return None
    mid = len(y) // 2
    is_act = np.mean(y[mid:]) > np.mean(y[:mid])
    ec50_g = np.sqrt(x[0] * x[-1])
    p0 = [fmin_d, fmax_d, ec50_g, 1.5]
    bounds = ([0, 0, x[0]*0.01, 0.1], [fmax_d*2, fmax_d*3, x[-1]*100, 20.0])
    try:
        func = _hill_act if is_act else _hill_rep
        popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=5000)
        y_pred = func(x, *popt)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_sq = 1.0 - ss_res / max(ss_tot, 1e-30)
        x_fit = np.logspace(np.log10(x[0]), np.log10(x[-1]), 250)
        return dict(ec50=popt[2], n_hill=popt[3], fmin=popt[0], fmax=popt[1],
                    fit_type="activation" if is_act else "repression",
                    r_squared=r_sq, x_fit=x_fit, y_fit=func(x_fit, *popt))
    except (RuntimeError, ValueError):
        return None


def estimate_ec50(concs, fluor) -> Optional[float]:
    """Half-max interpolation fallback."""
    fmax, fmin = np.max(fluor), np.min(fluor)
    if fmax <= fmin:
        return None
    idx = np.argmin(np.abs(fluor - (fmax + fmin) / 2.0))
    return concs[idx]


def normalize_curve(fluor, mode="percent_max"):
    fmin, fmax = np.min(fluor), np.max(fluor)
    if mode == "percent_max":
        return fluor / max(fmax, 1e-10) * 100.0
    elif mode == "fold_change":
        return fluor / max(fmin, 1e-10)
    return fluor


# ═══════════════════════════════════════════════════════════════════════════
# CACHING
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=600)
def cached_simulate(system_name, DNA_T, TF_T, L_T, RNAP_T, NTP_T, DFHBI_T,
                    t_end_min, n_points=500, **kw):
    try:
        params = get_system_params(system_name)
        for k, v in kw.items():
            if v is not None and hasattr(params, k):
                setattr(params, k, v)
        model = ROSALINDModel(params)
        res = model.simulate(DNA_T=DNA_T, TF_T=TF_T, L_T=L_T, RNAP_T=RNAP_T,
                             NTP_T=NTP_T, DFHBI_T=DFHBI_T,
                             t_end_min=t_end_min, n_points=n_points)
        res["error"] = None
        return res
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=600)
def cached_dose_response(system_name, titrant, conc_tuple, endpoint_min,
                         DNA_T, TF_T, L_T, RNAP_T, NTP_T, DFHBI_T, **kw):
    try:
        params = get_system_params(system_name)
        for k, v in kw.items():
            if v is not None and hasattr(params, k):
                setattr(params, k, v)
        model = ROSALINDModel(params)
        res = model.dose_response(titrant=titrant,
                                  concentrations=np.array(conc_tuple),
                                  endpoint_min=endpoint_min,
                                  DNA_T=DNA_T, TF_T=TF_T, L_T=L_T,
                                  RNAP_T=RNAP_T, NTP_T=NTP_T, DFHBI_T=DFHBI_T)
        res["error"] = None
        return res
    except Exception as e:
        return {"error": str(e)}


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════

def _section(label):
    st.markdown(f'<div class="section-title">{label}</div>', unsafe_allow_html=True)


def sidebar_concentrations(prefix=""):
    """Standard ROSALIND concentrations with lab-correct defaults."""
    system_name = st.selectbox(
        "TF–Ligand system",
        list_systems(), key=f"{prefix}sys",
        format_func=lambda x: x.replace("_", " / "),
    )
    params = get_system_params(system_name)

    _section("DNA template")
    dna_select = st.select_slider(
        "[DNA] (nM)", options=DNA_PRESETS_NM + ["custom"],
        value=25.0, key=f"{prefix}dna_sel",
        format_func=lambda x: f"{x} nM" if x != "custom" else "Custom",
    )
    if dna_select == "custom":
        dna_nm = st.number_input("DNA (nM)", 0.1, 200.0, 25.0,
                                  step=0.5, key=f"{prefix}dna_cust")
    else:
        dna_nm = float(dna_select)
    DNA_T = dna_nm * 1e-9

    _section("Reaction components")
    rnap_um = st.number_input("[T7 RNAP] (µM)", 0.5, 10.0, 5.0,
                               step=0.5, key=f"{prefix}rnap")
    RNAP_T = rnap_um * 1e-6

    ntp_mm = st.number_input("[NTP] per base (mM)", 1.0, 10.0, 2.85,
                              step=0.05, key=f"{prefix}ntp",
                              help="Each NTP (ATP/GTP/CTP/UTP) at this concentration. "
                                   "Total NTP = 4 × value.")
    NTP_T = ntp_mm * 4e-3  # 4 NTPs × mM → M total

    dfhbi_opt = st.radio("[DFHBI-1T]", ["0.02 mM (20 µM)", "0.2 mM (200 µM)"],
                          key=f"{prefix}dfhbi", horizontal=True)
    DFHBI_T = 20e-6 if "0.02" in dfhbi_opt else 200e-6

    return system_name, params, DNA_T, RNAP_T, NTP_T, DFHBI_T


def sidebar_tf_params(params: ParameterSet, prefix=""):
    """Expander for editing TF-specific binding parameters."""
    with st.expander("Edit TF parameters", expanded=False):
        st.caption(
            "Override literature values below. Changes apply to this simulation only."
        )
        c1, c2 = st.columns(2)
        with c1:
            kd_apo_nm = st.number_input(
                "K_D,apo (nM)",
                min_value=0.001, max_value=10000.0,
                value=float(params.K_D_apo * 1e9),
                format="%.4f", step=0.1, key=f"{prefix}kd_apo",
                help="TF dimer–DNA Kd WITHOUT ligand (tight binding)"
            )
            kd_holo_um = st.number_input(
                "K_D,holo (µM)",
                min_value=0.001, max_value=10000.0,
                value=float(params.K_D_holo * 1e6),
                format="%.3f", step=1.0, key=f"{prefix}kd_holo",
                help="TF dimer–DNA Kd WITH ligand bound (weak binding)"
            )
        with c2:
            kd_lig_um = st.number_input(
                "K_D,ligand (µM)",
                min_value=0.0001, max_value=1000.0,
                value=float(params.K_D_L * 1e6),
                format="%.4f", step=0.01, key=f"{prefix}kd_lig",
                help="Ligand–TF dimer Kd"
            )
            kd_dim_nm = st.number_input(
                "K_dimer (nM)",
                min_value=1e-6, max_value=1e6,
                value=float(max(params.K_dimer * 1e9, 1e-6)),
                format="%.6f", step=0.001, key=f"{prefix}kd_dim",
                help="TF monomer dimerization Kd"
            )
    tf_overrides = dict(
        K_D_apo=kd_apo_nm * 1e-9,
        K_D_holo=kd_holo_um * 1e-6,
        K_D_L=kd_lig_um * 1e-6,
        K_dimer=kd_dim_nm * 1e-9,
    )
    return tf_overrides


# ═══════════════════════════════════════════════════════════════════════════
# TAB 0 — MODEL & THEORY
# ═══════════════════════════════════════════════════════════════════════════

def tab_theory():
    st.header("Model & Theory")

    # ── Overview ──────────────────────────────────────────────────────────
    with st.expander("Overview", expanded=True):
        st.markdown("""
**ROSALIND** (**R**apid, **O**ne-pot, **S**ignal **A**mplified **L**igand-**I**nduced
**N**ucleic acid **D**etection) is a cell-free biosensor platform that couples a
transcription factor (TF) to *in vitro* transcription (IVT) of a fluorescent RNA aptamer.
The core readout is the 3WJdB aptamer, which binds DFHBI-1T and activates its fluorescence.

This model is a **hybrid equilibrium–kinetic ODE system** that captures:

- Transcription factor dimerization and DNA binding (fast equilibrium)
- Allosteric modulation by the analyte ligand (metal ion)
- T7 RNA polymerase binding and transcription kinetics
- NTP depletion as a resource constraint
- RNA degradation, RNAP inactivation
- Aptamer folding and fluorophore binding
        """)

    # ── Equilibrium module ────────────────────────────────────────────────
    with st.expander("Equilibrium binding module"):
        st.markdown("#### Transcription factor")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
**TF dimerization** (most ROSALIND TFs are homodimers):
$$M + M \\rightleftharpoons D, \\quad K_{dimer} = \\frac{[M]^2}{[D]}$$

**DNA binding (no ligand):**
$$D + DNA \\rightleftharpoons DNA{\\cdot}D, \\quad K_{D,apo} = \\frac{[D][DNA]}{[DNA{\\cdot}D]}$$

**Ligand–TF binding:**
$$D + L \\rightleftharpoons D{\\cdot}L, \\quad K_{D,L} = \\frac{[D][L]}{[D{\\cdot}L]}$$

**DNA binding (with ligand):**
$$D{\\cdot}L + DNA \\rightleftharpoons DNA{\\cdot}D{\\cdot}L, \\quad K_{D,holo} \\gg K_{D,apo}$$
            """)
        with c2:
            st.markdown("""
**Physical interpretation for repressors:**

| Condition | TF state | DNA accessible? |
|-----------|----------|----------------|
| No ligand | Apo–TF (tight DNA binder) | ❌ Blocked |
| High [metal] | Holo–TF (weak DNA binder) | ✅ Open |

The key parameter ratio is:
$$\\text{Fold derepression} \\approx \\frac{K_{D,holo}}{K_{D,apo}} \\cdot \\frac{[D]}{[D{\\cdot}L]+[D]}$$

For TetR/aTc, $K_{D,holo}/K_{D,apo} \\approx 10^7$ (7 orders of magnitude shift).

**Solving the equilibrium:** The system is solved at each kinetic timestep
by finding the fraction of DNA accessible to RNAP, using bracketed
root-finding (Brent's method) for guaranteed convergence.
            """)

        st.markdown("#### Numerical approach")
        st.markdown("""
Rather than solving a full multi-species equilibrium simultaneously
(which is numerically ill-conditioned for tight binders at nM concentrations),
the model uses a **decoupled approach**:

1. Solve TF–DNA equilibrium *without* RNAP (TF blocks the operator site)
2. Given free DNA, solve RNAP·DNA binding via exact quadratic formula
3. Use the resulting `DNA_accessible` in the ODE system

This is physically correct: TF binds the **operator** sequence while
RNAP binds the **promoter** — they are distinct sites with no
thermodynamic coupling (unless using a promoter-overlap design).
        """)

    # ── Kinetic ODE ───────────────────────────────────────────────────────
    with st.expander("Kinetic ODE module"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### State variables")
            st.markdown("""
| Symbol | Meaning | Units |
|--------|---------|-------|
| $[RNA]$ | Total RNA transcript | M |
| $[NTP]$ | Available nucleotides (total pool) | M |
| $[RNAP^*]$ | Active T7 RNA polymerase | M |
| $[RNA_f]$ | Folded, DFHBI-bound aptamer | M |
| $F$ | Fluorescence signal | µM |
            """)

        with c2:
            st.markdown("#### ODE system")
            st.latex(r"""
\frac{d[RNA]}{dt} = k_{tx} \cdot [RNAP \cdot DNA] - k_{rna} [RNA]
""")
            st.latex(r"""
\frac{d[NTP]}{dt} = -N_{tx} \cdot k_{tx} \cdot [RNAP \cdot DNA]
""")
            st.latex(r"""
\frac{d[RNAP^*]}{dt} = -k_{inact} \cdot [RNAP^*]
""")
            st.latex(r"""
\frac{d[RNA_f]}{dt} = k_{fold} \cdot [DFHBI] \cdot [RNA] - k_{rna} [RNA_f]
""")

        st.markdown("""
**RNAP·DNA complex** (exact quadratic solution, updates at each timestep):
$$[RNAP \\cdot DNA] = \\frac{s - \\sqrt{s^2 - 4 [RNAP^*][DNA_{acc}]}}{2},
\\quad s = [RNAP^*] + [DNA_{acc}] + K_{D,RNAP}$$

**NTP limiting term** (transcription stops when NTPs run out):
$$k_{tx,eff} = k_{tx} \\cdot \\frac{[NTP]}{K_m^{NTP} + [NTP]}$$
        """)

    # ── Parameter table ───────────────────────────────────────────────────
    with st.expander("Parameter reference table"):
        param_df = pd.DataFrame([
            ["K_D,apo", "TF·DNA without ligand", "nM", "0.01 – 10", "Literature (EMSA, ITC)"],
            ["K_D,holo", "TF·DNA with ligand", "µM", "1 – 10,000", "Literature; K_D,holo >> K_D,apo"],
            ["K_D,L", "Ligand–TF affinity", "nM–µM", "0.1 – 1,000", "Literature (ITC, SPR)"],
            ["K_D,RNAP", "T7 RNAP–promoter", "nM", "~5", "Jia & Patel 1997"],
            ["K_dimer", "TF dimerization", "nM", "<0.001 – 50", "Constitutive (TetR) or relevant (CadC)"],
            ["k_tx", "Transcription rate", "s⁻¹", "0.01 – 0.1", "Martin et al. 1988; Maslak & Martin 1994"],
            ["k_rna_deg", "RNA degradation", "s⁻¹", "1e-5 – 1e-3", "Cell-free extract RNase activity"],
            ["k_rnap_inact", "RNAP inactivation", "s⁻¹", "1e-5 – 1e-4", "Empirical; ~3–4 h half-life"],
            ["k_fold", "Aptamer folding + DFHBI bind", "s⁻¹", "0.001 – 0.1", "3WJdB aptamer; Filonov et al. 2014"],
        ], columns=["Parameter", "Physical meaning", "Units",
                    "Typical range", "Source"])
        st.dataframe(param_df, use_container_width=True, hide_index=True)

    # ── Limitations ───────────────────────────────────────────────────────
    with st.expander("Assumptions and limitations"):
        st.markdown("""
**What this model does well:**
- Captures the Hill-like dose–response shape arising from cooperative TF binding
- Correctly handles the >7 order-of-magnitude range in TF–DNA affinities
- Reproduces the kinetic saturation (NTP depletion, RNAP inactivation)
- Numerically stable for tight binders (pM range) via Brent's root-finding

**Key simplifications to keep in mind:**
- TF dimerization is treated as a simple 1-step equilibrium (no cooperativity in dimerization)
- Ligand binding uses a single K_D per dimer (not resolved per subunit)
- The model does not account for crowding, non-specific binding, or extract variability
- RNA aptamer folding is lumped as a first-order process (ignores misfolding kinetics)
- At very high [TF] relative to [DNA], the model may slightly underestimate repression because
  non-specific DNA binding is not modeled

**On fitting:** The Hill equation overlay is a *post-hoc phenomological description* of
the dose–response curve — it tells you EC50 and cooperativity but does not correspond
to any single physical parameter. The mechanistic ODE model is what you should use
to extract K_D values. Discrepancy between Hill n and 1 often reflects the ratio
of [DNA] to K_D,apo (the tighter the binding relative to DNA, the steeper the apparent Hill).
        """)

    # ── What "fluorescence µM" means ───────────────────────────────────────
    with st.expander("What does 'fluorescence (µM)' mean?"):
        st.markdown(r"""
The model expresses fluorescence as a **µM-equivalent concentration of folded,
DFHBI-bound 3WJdB aptamer** — it is *not* a direct readout of instrument raw
fluorescence (RFU / arbitrary units).

Internally, the state variable $[RNA_f]$ (M) tracks how much aptamer has folded
and captured a DFHBI-1T molecule. The plotted signal is

$$F(t)\ [\mu M] \;=\; \text{scale\_factor} \cdot [RNA_f](t) \cdot 10^{6}$$

`scale_factor` is dimensionless (default = 1). Its role is to translate the
model's µM-aptamer into the instrument's RFU when fitting experimental data:
it absorbs the product of the fluorophore's molar brightness, the gain setting
of the plate reader, and the path length. When you fit data, `scale_factor`
is almost always one of the free parameters.

**Practical consequences:**

1. An endpoint of "0.3 µM" means ≈0.3 µM of the folded aptamer-DFHBI complex,
   assuming DFHBI is not limiting — typical signals fall in the 0.01–1 µM range
   for 60-min IVT with 2–25 nM DNA.
2. If you compare model to plate-reader data, you must fit `scale_factor` *or*
   calibrate against a known DFHBI-aptamer standard curve. Raw RFU numbers are
   not directly comparable across instruments or gain settings.
3. All signal-related parameters ($k_{tx}$, $k_{fold}$, DNA, RNAP) produce a
   linear response in the limit of small $[RNA_f]$ — so the scale factor is
   structurally non-identifiable unless at least one absolute concentration
   is pinned.
        """)

    # ── CSV data format ────────────────────────────────────────────────────
    with st.expander("CSV format for uploading experimental data"):
        st.markdown("""
Two CSV formats are supported across the app. Column headers are case-insensitive
and matched by keyword.

**1. Dose–response CSV** (used in the Dose–Response tab and the Solver tab):

```
concentration_uM,fluorescence,std,group
0.001,0.012,0.001,replicate1
0.01,0.015,0.002,replicate1
0.1,0.089,0.008,replicate1
1.0,0.245,0.019,replicate1
10.0,0.301,0.022,replicate1
0.001,0.014,0.002,replicate2
...
```

- `concentration_uM` *(required)* — titrant concentration in **µM**
- `fluorescence` *(required)* — endpoint signal (µM-equivalent or RFU; use Solver
  tab to fit scale_factor if RFU)
- `std` *(optional)* — error bars
- `group` *(optional)* — lets you upload replicates or multiple conditions on
  one file; each group plots as a separate series

**2. Kinetic trace CSV** (used in the Solver tab for time-course fitting):

```
time_min,fluorescence
0,0.0
5,0.012
10,0.045
15,0.093
...
```

- `time_min` *(required)* — time in **minutes** since reaction start
- `fluorescence` *(required)* — signal at each time point

**Common issues:**

- Units matter: concentrations in µM, time in min. If your data is in M or s,
  convert it before uploading.
- Blank/baseline subtraction should be done *before* upload if you want the
  model baseline (pre-transcription fluorescence ≈ 0) to match.
- For kinetic data, if the first point is not at $t=0$ the model still fits,
  but the initial transient may be poorly captured.
        """)

    # ── Literature ────────────────────────────────────────────────────────
    with st.expander("Key references"):
        st.markdown("""
1. **Jung et al. (2022)** *Nat Chem Biol* 18, 385–393 — ROSALIND TMSD platform
2. **Li et al. (2025)** *Nat Chem Biol* 21, 949–958 — PSR ROSALIND model
3. **Lederer et al. (1996)** *Biochemistry* 35, 7439 — TetR–tetO Kd
4. **Kamionka et al. (2004)** *J Mol Biol* 337, 733 — TetR–aTc Kd
5. **VanZile et al. (2002)** *Biochemistry* 41, 9765 — SmtB Kd values
6. **Sun et al. (2001)** *Biochemistry* 40, 13466 — CadC Kd, dimerization
7. **Maslak & Martin (1994)** *Biochemistry* 33, 6918 — T7 RNAP kinetics
8. **Jia & Patel (1997)** *Biochemistry* 36, 4223 — T7 RNAP–promoter Kd
9. **Filonov et al. (2014)** *J Am Chem Soc* 136, 16299 — 3WJdB / Spinach aptamers
        """)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — DOSE-RESPONSE  (primary analysis tab)
# ═══════════════════════════════════════════════════════════════════════════

def tab_dose_response():
    st.header("Dose–Response")
    st.caption(
        "Simulate repression and induction curves. Compare multiple conditions "
        "and overlay experimental data."
    )

    col_ctrl, col_plot = st.columns([1, 3], gap="large")

    with col_ctrl:
        system_name, params, DNA_T, RNAP_T, NTP_T, DFHBI_T = \
            sidebar_concentrations("dr_")
        tf_overrides = sidebar_tf_params(params, "dr_")

        _section("Titration axis")
        titrant = st.selectbox("Titrant (x-axis)",
                               ["ligand", "tf", "dna", "rnap"],
                               key="dr_titrant",
                               format_func=lambda x: {
                                   "ligand": "Ligand (analyte)",
                                   "tf": "TF concentration",
                                   "dna": "DNA template",
                                   "rnap": "T7 RNAP",
                               }[x])

        if titrant == "ligand":
            c1, c2 = st.columns(2)
            with c1:
                lig_min_um = st.number_input("Min [Ligand] (µM)", 1e-4, 10.0,
                                              0.001, format="%.4f", key="dr_lmin")
            with c2:
                lig_max_um = st.number_input("Max [Ligand] (µM)", 0.01, 1000.0,
                                              100.0, format="%.1f", key="dr_lmax")
            log_min = np.log10(lig_min_um * 1e-6)
            log_max = np.log10(lig_max_um * 1e-6)
        else:
            c1, c2 = st.columns(2)
            with c1:
                log_min = st.slider("log10 min (M)", -12.0, -4.0, -9.0,
                                    step=0.5, key="dr_lmin2")
            with c2:
                log_max = st.slider("log10 max (M)", -9.0, -3.0, -5.0,
                                    step=0.5, key="dr_lmax2")

        n_pts = st.slider("Points", 15, 80, 40, step=5, key="dr_npts")
        endpoint_min = st.slider("Endpoint (min)", 5, 240, 60, step=5, key="dr_ep")

        _section("Display")
        y_mode = st.radio("Y-axis", ["Absolute (µM)", "Normalised (% max)",
                                      "Fold change"],
                           key="dr_ymode", horizontal=True)
        x_scale = st.radio("X-axis scale", ["Log", "Linear"],
                           key="dr_xscale", horizontal=True)
        show_hill = st.checkbox("Hill equation fit", value=False, key="dr_hill",
                                help="Fit 4-parameter Hill equation for EC50/n_Hill "
                                     "(phenomological — see Model tab for caveats)")

        _section("Overlay curves")
        overlay_mode = st.radio("Mode",
                                ["Single curve", "Sweep second variable",
                                 "Compare systems", "Custom conditions",
                                 "TF × DNA grid"],
                                key="dr_overlay")

        # Fixed background concentrations
        if titrant != "tf":
            tf_nm_fixed = st.number_input("[TF] fixed (nM)", 0.0, 5000.0,
                                           float(params.TF_T_default * 1e9),
                                           step=50.0, key="dr_tf_fix")
            TF_T_fixed = tf_nm_fixed * 1e-9
        else:
            TF_T_fixed = params.TF_T_default

        if titrant != "ligand":
            lig_um_fixed = st.number_input("[Ligand] fixed (µM)", 0.0, 1000.0,
                                            0.0, step=0.1, key="dr_lig_fix")
            L_T_fixed = lig_um_fixed * 1e-6
        else:
            L_T_fixed = 0.0

        sweep_curves = []  # (label, TF_T, L_T, system, overrides)

        if overlay_mode == "Single curve":
            sweep_curves.append(("Simulation", TF_T_fixed, L_T_fixed,
                                  system_name, tf_overrides))

        elif overlay_mode == "Sweep second variable":
            sv = st.selectbox("Variable", ["TF", "Ligand", "DNA", "RNAP"],
                               key="dr_sv")
            if sv == "TF":
                default_vals = "0, 100, 250, 500, 1000"
                hint = "TF concentrations in nM"
            elif sv == "Ligand":
                default_vals = "0, 0.01, 0.1, 1, 10"
                hint = "Ligand concentrations in µM"
            elif sv == "DNA":
                default_vals = "2.5, 5, 10, 25"
                hint = "DNA concentrations in nM"
            else:
                default_vals = "1, 2, 5, 10"
                hint = "RNAP concentrations in µM"

            raw = st.text_input(f"{hint} (comma-separated)", default_vals,
                                 key="dr_sv_vals")
            try:
                sweep_vals = [float(v.strip()) for v in raw.split(",")]
            except ValueError:
                sweep_vals = [0, 250, 500]

            for sv_val in sweep_vals:
                if sv == "TF":
                    sweep_curves.append((f"TF={sv_val:.0f}nM",
                                         sv_val*1e-9, L_T_fixed,
                                         system_name, tf_overrides))
                elif sv == "Ligand":
                    sweep_curves.append((f"Lig={sv_val}µM",
                                         TF_T_fixed, sv_val*1e-6,
                                         system_name, tf_overrides))
                elif sv == "DNA":
                    ov = dict(**tf_overrides)
                    sweep_curves.append((f"DNA={sv_val}nM",
                                         TF_T_fixed, L_T_fixed,
                                         system_name, {**tf_overrides,
                                                        "DNA_T_override": sv_val*1e-9}))
                elif sv == "RNAP":
                    sweep_curves.append((f"RNAP={sv_val}µM",
                                         TF_T_fixed, L_T_fixed,
                                         system_name, {**tf_overrides,
                                                        "RNAP_T_override": sv_val*1e-6}))

        elif overlay_mode == "Compare systems":
            sel = st.multiselect("Systems", list_systems(),
                                  default=[system_name], key="dr_syslist")
            for sn in sel:
                p2 = get_system_params(sn)
                sweep_curves.append((sn.replace("_", "/"), TF_T_fixed, L_T_fixed,
                                      sn, {}))  # use each system's own params

        elif overlay_mode == "Custom conditions":
            n_cust = int(st.number_input("Curves", 1, 8, 2, key="dr_nc"))
            for ci in range(n_cust):
                with st.expander(f"Curve {ci+1}", expanded=(ci < 2)):
                    lbl = st.text_input("Label", f"Curve {ci+1}", key=f"dr_cl{ci}")
                    tf_i = st.number_input("[TF] (nM)", 0.0, 5000.0, 250.0,
                                            key=f"dr_ct{ci}")
                    li_i = st.number_input("[Lig] (µM)", 0.0, 1000.0, 0.0,
                                            key=f"dr_cli{ci}")
                    sweep_curves.append((lbl, tf_i*1e-9, li_i*1e-6,
                                          system_name, tf_overrides))

        elif overlay_mode == "TF × DNA grid":
            c1, c2 = st.columns(2)
            with c1:
                tf_text = st.text_input("TF values (nM)", "0, 100, 250, 500",
                                        key="dr_tf_grid")
            with c2:
                dna_text = st.text_input("DNA values (nM)", "2.5, 5, 10, 25",
                                         key="dr_dna_grid")

            grid_mode = st.radio("Grid mode", ["Paired", "All combinations"],
                                key="dr_grid_mode", horizontal=True)

            try:
                tf_vals = [float(v.strip()) for v in tf_text.split(",")]
            except ValueError:
                tf_vals = [0, 100, 250, 500]

            try:
                dna_vals = [float(v.strip()) for v in dna_text.split(",")]
            except ValueError:
                dna_vals = [2.5, 5, 10, 25]

            if grid_mode == "Paired":
                # Pad shorter list with its last value
                max_len = max(len(tf_vals), len(dna_vals))
                if len(tf_vals) < max_len:
                    tf_vals = tf_vals + [tf_vals[-1]] * (max_len - len(tf_vals))
                if len(dna_vals) < max_len:
                    dna_vals = dna_vals + [dna_vals[-1]] * (max_len - len(dna_vals))

                for tf_v, dna_v in zip(tf_vals, dna_vals):
                    label = f"TF={tf_v:.0f}nM DNA={dna_v:.1f}nM"
                    sweep_curves.append((label, tf_v*1e-9, L_T_fixed,
                                        system_name,
                                        {**tf_overrides,
                                         "DNA_T_override": dna_v*1e-9}))

            else:  # All combinations
                for tf_v, dna_v in itertools.product(tf_vals, dna_vals):
                    label = f"TF={tf_v:.0f}nM DNA={dna_v:.1f}nM"
                    sweep_curves.append((label, tf_v*1e-9, L_T_fixed,
                                        system_name,
                                        {**tf_overrides,
                                         "DNA_T_override": dna_v*1e-9}))

        _section("Experimental data")
        exp_data = None
        with st.expander("Upload CSV"):
            st.caption("Columns: `concentration_uM`, `fluorescence` "
                       "(optional: `std`, `group`)")
            upl = st.file_uploader("CSV file", type=["csv"], key="dr_upl")
            if upl:
                exp_data = pd.read_csv(upl)
                st.dataframe(exp_data.head(), use_container_width=True)

    # ── BUILD PLOT ──────────────────────────────────────────────────────
    with col_plot:
        concentrations = np.logspace(log_min, log_max, n_pts)
        conc_tuple = tuple(concentrations.tolist())
        x_um = concentrations * 1e6
        x_labels = {"ligand": "Ligand (µM)", "tf": "TF (µM)",
                    "dna": "DNA (µM)", "rnap": "RNAP (µM)"}
        x_label = x_labels.get(titrant, "Concentration (µM)")

        fig = go.Figure()
        all_results = []
        all_hill_fits = []

        for idx, (label, tf_t, l_t, sn, overrides) in enumerate(sweep_curves):
            color = PALETTE[idx % len(PALETTE)]
            dna_sim = overrides.pop("DNA_T_override", DNA_T) \
                if "DNA_T_override" in overrides else DNA_T
            rnap_sim = overrides.pop("RNAP_T_override", RNAP_T) \
                if "RNAP_T_override" in overrides else RNAP_T

            tf_dr = 0.0 if titrant == "tf" else tf_t
            l_dr  = 0.0 if titrant == "ligand" else l_t

            res = cached_dose_response(sn, titrant, conc_tuple, endpoint_min,
                                       dna_sim, tf_dr, l_dr, rnap_sim,
                                       NTP_T, DFHBI_T, **overrides)
            if res.get("error"):
                st.warning(f"'{label}': {res['error']}")
                continue

            fluor = res["Fluor_endpoint_uM"]
            all_results.append((label, concentrations, fluor, color))

            y_vals = (normalize_curve(fluor, "percent_max") if y_mode.startswith("Norm")
                      else normalize_curve(fluor, "fold_change") if "Fold" in y_mode
                      else fluor)

            fig.add_trace(go.Scatter(
                x=x_um, y=y_vals, mode="lines+markers", name=label,
                line=dict(color=color, width=2.5), marker=dict(size=5),
                hovertemplate=f"<b>{label}</b><br>[x]=%{{x:.3e}} µM<br>"
                              f"Signal=%{{y:.4f}}<extra></extra>",
            ))

            if show_hill:
                hf = fit_hill(concentrations, fluor)
                if hf:
                    all_hill_fits.append((label, hf, color))
                    hf_y = (normalize_curve(hf["y_fit"], "percent_max")
                            if y_mode.startswith("Norm")
                            else normalize_curve(hf["y_fit"], "fold_change")
                            if "Fold" in y_mode else hf["y_fit"])
                    fig.add_trace(go.Scatter(
                        x=hf["x_fit"]*1e6, y=hf_y, mode="lines",
                        name=f"Hill ({label})",
                        line=dict(color=color, width=1.5, dash="dash"),
                        showlegend=True,
                        hovertemplate=(
                            f"Hill fit | {label}<br>"
                            f"EC50={hf['ec50']:.2e} M | n={hf['n_hill']:.2f}<br>"
                            f"R²={hf['r_squared']:.4f}<extra></extra>"
                        ),
                    ))
                    # EC50 marker
                    ec50_um = hf["ec50"] * 1e6
                    mid_y = (hf["fmin"]+hf["fmax"])/2
                    if y_mode.startswith("Norm"):
                        mid_y = mid_y / max(hf["fmax"], 1e-10) * 100
                    elif "Fold" in y_mode:
                        mid_y = mid_y / max(hf["fmin"], 1e-10)
                    tag = "IC50" if hf["fit_type"] == "repression" else "EC50"
                    fig.add_trace(go.Scatter(
                        x=[ec50_um], y=[mid_y], mode="markers+text",
                        marker=dict(size=13, symbol="x", color=color,
                                    line=dict(width=2.5)),
                        text=[f" {hf['ec50']:.1e} M"],
                        textposition="middle right",
                        textfont=dict(size=9, color=color),
                        name=f"{tag} {label}: {hf['ec50']:.2e} M",
                        showlegend=True,
                        hovertemplate=(
                            f"<b>{tag}</b> = {hf['ec50']:.3e} M<br>"
                            f"n_Hill = {hf['n_hill']:.2f}<br>"
                            f"R² = {hf['r_squared']:.4f}<extra></extra>"
                        ),
                    ))
            else:
                # Simple half-max marker (no fit)
                ec50 = estimate_ec50(concentrations, fluor)
                if ec50 is not None:
                    mid_y = np.mean([np.max(y_vals), np.min(y_vals)])
                    fig.add_trace(go.Scatter(
                        x=[ec50*1e6], y=[mid_y], mode="markers",
                        marker=dict(size=10, symbol="x", color=color,
                                    line=dict(width=2)),
                        name=f"~EC50: {ec50:.2e} M", showlegend=True,
                    ))

        # Experimental data
        if exp_data is not None:
            _add_exp_data(fig, exp_data, len(sweep_curves))

        y_label = ("Normalised signal (% max)" if y_mode.startswith("Norm")
                   else "Fold change" if "Fold" in y_mode
                   else "Endpoint fluorescence (µM)")
        _style_fig(fig, x_label, y_label, height=650, right_margin=260)
        fig.update_xaxes(type="log" if x_scale == "Log" else "linear")
        st.plotly_chart(fig, use_container_width=True)

        # ── PNG export ──
        ann = _build_annotation(system_name, DNA_T, RNAP_T, NTP_T, DFHBI_T,
                                 endpoint_min, tf_overrides, all_hill_fits)
        png_download_button(fig, f"dose_response_{system_name}.png", ann,
                            key="dr_png")

        # ── Tables ──
        if all_hill_fits and show_hill:
            st.markdown("---")
            st.subheader("Hill Equation Fit Parameters")
            rows = [dict(
                Curve=lbl,
                Type=hf["fit_type"].capitalize(),
                **{"EC50/IC50 (M)": f"{hf['ec50']:.3e}",
                   "EC50/IC50 (µM)": f"{hf['ec50']*1e6:.4f}",
                   "n_Hill": f"{hf['n_hill']:.2f}",
                   "F_min (µM)": f"{hf['fmin']:.4f}",
                   "F_max (µM)": f"{hf['fmax']:.3f}",
                   "R²": f"{hf['r_squared']:.4f}"},
            ) for lbl, hf, _ in all_hill_fits]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if all_results:
            st.markdown("---")
            st.subheader("Curve Summary")
            rows = []
            for lbl, concs, fluor, _ in all_results:
                fmax, fmin = np.max(fluor), np.min(fluor)
                ec50_v = next((hf["ec50"] for l, hf, _ in all_hill_fits
                               if l == lbl), estimate_ec50(concs, fluor))
                rows.append({
                    "Curve": lbl,
                    "Max (µM)": f"{fmax:.3f}",
                    "Min (µM)": f"{fmin:.4f}",
                    "Dynamic range": f"{fmax/max(fmin,1e-10):.0f}×",
                    "EC50/IC50": f"{ec50_v:.2e} M" if ec50_v else "N/A",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)

            # CSV export
            df_exp = pd.DataFrame({"Conc_M": concentrations, "Conc_uM": x_um})
            for lbl, _, fluor, _ in all_results:
                df_exp[f"Fluor_uM_{lbl.replace(' ','_')}"] = fluor
            hill_header = "".join(
                f"# {lbl}: {hf['fit_type']} | EC50={hf['ec50']:.3e} M | "
                f"n_Hill={hf['n_hill']:.2f} | R²={hf['r_squared']:.4f}\n"
                for lbl, hf, _ in all_hill_fits
            )
            st.download_button("Export CSV",
                               hill_header + df_exp.to_csv(index=False),
                               f"dose_response_{system_name}.csv",
                               "text/csv", key="dr_csv")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — MULTI-CONDITION KINETICS
# ═══════════════════════════════════════════════════════════════════════════

def tab_multi_kinetics():
    st.header("Multi-Condition Kinetics")
    st.caption("Overlay time-course traces for a sweep of TF or ligand concentrations.")

    col_ctrl, col_plot = st.columns([1, 3], gap="large")

    with col_ctrl:
        system_name, params, DNA_T, RNAP_T, NTP_T, DFHBI_T = \
            sidebar_concentrations("mk_")
        tf_overrides = sidebar_tf_params(params, "mk_")

        _section("Sweep")
        sweep_type = st.radio("Variable", ["TF", "Ligand"], key="mk_sw",
                               horizontal=True)

        if sweep_type == "TF":
            raw = st.text_input("TF values (nM)", "0, 100, 250, 500, 1000",
                                 key="mk_vals")
            lig_um = st.number_input("[Ligand] fixed (µM)", 0.0, 1000.0, 0.0,
                                      step=0.1, key="mk_lig")
            L_T_fixed = lig_um * 1e-6
        else:
            raw = st.text_input("Ligand values (µM)", "0, 0.01, 0.1, 1, 10, 100",
                                 key="mk_vals")
            tf_nm = st.number_input("[TF] fixed (nM)", 0.0, 5000.0,
                                     float(params.TF_T_default*1e9), step=50.0,
                                     key="mk_tf")
            TF_T_fixed = tf_nm * 1e-9

        try:
            vals = [float(v.strip()) for v in raw.split(",")]
        except ValueError:
            vals = [0, 250, 500]

        t_end = st.slider("Duration (min)", 30, 360, 120, step=10, key="mk_t")

    with col_plot:
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Fluorescence", "RNA (µM)"),
                            horizontal_spacing=0.08)

        ep_data = []
        for i, v in enumerate(vals):
            color = PALETTE[i % len(PALETTE)]
            if sweep_type == "TF":
                tf_t, l_t = v*1e-9, L_T_fixed
                label = f"TF = {v:.0f} nM"
            else:
                tf_t, l_t = TF_T_fixed, v*1e-6
                label = f"Lig = {v} µM"

            res = cached_simulate(system_name, DNA_T, tf_t, l_t, RNAP_T,
                                  NTP_T, DFHBI_T, t_end, n_points=300,
                                  **tf_overrides)
            if res.get("error"):
                continue

            ep_data.append((label, res["Fluor_uM"][-1], color))
            for (col, row, y, ytitle) in [
                (1, 1, res["Fluor_uM"], "Fluorescence (µM)"),
                (2, 1, res["RNA"]*1e6, "RNA (µM)"),
            ]:
                fig.add_trace(go.Scatter(
                    x=res["time_min"], y=y, mode="lines", name=label,
                    line=dict(color=color, width=2),
                    legendgroup=label, showlegend=(col == 1),
                ), row=row, col=col)

        fig.update_xaxes(title_text="Time (min)")
        fig.update_yaxes(title_text="Fluorescence (µM)", row=1, col=1)
        fig.update_yaxes(title_text="RNA (µM)", row=1, col=2)
        fig.update_layout(height=520, template="plotly_white",
                          legend=dict(x=1.02, y=1, font=dict(size=10)),
                          margin=dict(l=70, r=200, t=60, b=60))
        st.plotly_chart(fig, use_container_width=True)
        png_download_button(fig, f"kinetics_{system_name}.png", key="mk_png")

        if ep_data:
            st.markdown("---")
            st.subheader("Endpoint fluorescence")
            bar = go.Figure(go.Bar(
                x=[e[0] for e in ep_data], y=[e[1] for e in ep_data],
                marker_color=[e[2] for e in ep_data],
                text=[f"{e[1]:.2f}" for e in ep_data], textposition="outside",
            ))
            bar.update_yaxes(title_text="Fluorescence (µM)")
            bar.update_layout(height=320, template="plotly_white",
                               margin=dict(l=60, r=30, t=20, b=60),
                               xaxis_title="Condition")
            st.plotly_chart(bar, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — SINGLE KINETIC TRACE
# ═══════════════════════════════════════════════════════════════════════════

def tab_kinetics():
    st.header("Single Kinetic Trace")
    st.caption("Full time-course: fluorescence, RNA, RNAP activity, NTP.")

    col_ctrl, col_plot = st.columns([1, 3], gap="large")

    with col_ctrl:
        system_name, params, DNA_T, RNAP_T, NTP_T, DFHBI_T = \
            sidebar_concentrations("kin_")
        tf_overrides = sidebar_tf_params(params, "kin_")

        _section("Condition A")
        tf_nm = st.number_input("[TF] (nM)", 0.0, 5000.0,
                                 float(params.TF_T_default*1e9), step=50.0,
                                 key="kin_tf")
        TF_T = tf_nm * 1e-9
        lig_um = st.number_input("[Ligand] (µM)", 0.0, 1000.0, 0.0,
                                  step=0.1, key="kin_lig")
        L_T = lig_um * 1e-6
        t_end = st.slider("Duration (min)", 30, 360, 120, step=10, key="kin_t")

        _section("Overlay B (optional)")
        add_b = st.checkbox("Add comparison trace", value=False, key="kin_cmp")
        if add_b:
            tf_nm2 = st.number_input("[TF]₂ (nM)", 0.0, 5000.0, 0.0,
                                      step=50.0, key="kin_tf2")
            lig_um2 = st.number_input("[Lig]₂ (µM)", 0.0, 1000.0, 0.0,
                                       step=0.1, key="kin_lig2")
            TF_T2, L_T2 = tf_nm2*1e-9, lig_um2*1e-6
        else:
            TF_T2, L_T2 = None, None

    with col_plot:
        res = cached_simulate(system_name, DNA_T, TF_T, L_T, RNAP_T,
                              NTP_T, DFHBI_T, t_end, **tf_overrides)
        if res.get("error"):
            st.error(res["error"]); return

        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=("Fluorescence (µM)", "RNA (µM)",
                                            "Active RNAP (µM)", "NTP (mM)"),
                            vertical_spacing=0.12, horizontal_spacing=0.1)

        def _add(r, name, col, dash="solid"):
            t = r["time_min"]
            pairs = [(1,1, r["Fluor_uM"]), (1,2, r["RNA"]*1e6),
                     (2,1, r["RNAP"]*1e6), (2,2, r["NTP"]*1e3)]
            for ro, co, y in pairs:
                fig.add_trace(go.Scatter(
                    x=t, y=y, mode="lines", name=name,
                    line=dict(color=col, width=2, dash=dash),
                    legendgroup=name, showlegend=(ro==1 and co==1),
                ), row=ro, col=co)

        _add(res, f"TF={tf_nm:.0f}nM, Lig={lig_um:.1f}µM", PALETTE[0])
        if add_b and TF_T2 is not None:
            res2 = cached_simulate(system_name, DNA_T, TF_T2, L_T2, RNAP_T,
                                   NTP_T, DFHBI_T, t_end, **tf_overrides)
            if not res2.get("error"):
                _add(res2, f"TF={tf_nm2:.0f}nM, Lig={lig_um2:.1f}µM",
                     PALETTE[1], "dash")

        for r in [1,2]:
            for c in [1,2]:
                fig.update_xaxes(title_text="Time (min)", row=r, col=c)
        for (r,c,lbl) in [(1,1,"µM"),(1,2,"µM"),(2,1,"µM"),(2,2,"mM")]:
            fig.update_yaxes(title_text=lbl, row=r, col=c)
        fig.update_layout(height=720, template="plotly_white",
                          legend=dict(orientation="h", y=1.08),
                          margin=dict(l=60,r=30,t=90,b=50))
        st.plotly_chart(fig, use_container_width=True)
        png_download_button(fig, f"kinetics_trace_{system_name}.png", key="kin_png")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fluor endpoint", f"{res['Fluor_uM'][-1]:.3f} µM")
        c2.metric("RNA", f"{res['RNA'][-1]*1e6:.2f} µM")
        c3.metric("NTP remaining", f"{res['NTP'][-1]*1e3:.1f} mM")
        c4.metric("RNAP active", f"{res['RNAP'][-1]*1e6:.2f} µM")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — PARAMETER SENSITIVITY
# ═══════════════════════════════════════════════════════════════════════════

_PARAM_META = {
    "K_D_apo":     ("K_D,apo — TF·DNA (no ligand)",  "M",  1e9, "nM"),
    "K_D_holo":    ("K_D,holo — TF·DNA (with ligand)", "M", 1e6, "µM"),
    "K_D_L":       ("K_D,L — Ligand–TF",             "M",  1e6, "µM"),
    "K_D_RNAP":    ("K_D,RNAP — RNAP–promoter",      "M",  1e9, "nM"),
    "K_dimer":     ("K_dimer — TF dimerization",     "M",  1e9, "nM"),
    "k_tx":        ("k_tx — transcription rate",     "s⁻¹", 1.0, "s⁻¹"),
    "k_rna_deg":   ("k_rna — RNA degradation",       "s⁻¹", 1.0, "s⁻¹"),
    "k_rnap_inact":("k_inact — RNAP inactivation",   "s⁻¹", 1.0, "s⁻¹"),
    "k_fold":      ("k_fold — aptamer folding",      "s⁻¹", 1.0, "s⁻¹"),
}


def tab_sensitivity():
    st.header("Parameter Sensitivity")
    st.caption(
        "Overlay dose–response curves for multiple values of a single parameter. "
        "Useful for visualising how K_D values shape the curve."
    )

    col_ctrl, col_plot = st.columns([1, 3], gap="large")

    with col_ctrl:
        system_name, params, DNA_T, RNAP_T, NTP_T, DFHBI_T = \
            sidebar_concentrations("sens_")
        tf_overrides = sidebar_tf_params(params, "sens_")

        _section("Titration axis")
        titrant = st.selectbox(
            "Titrant (x-axis)",
            ["ligand", "tf", "dna", "rnap"],
            key="sens_titrant",
            format_func=lambda x: {
                "ligand": "Ligand (analyte)", "tf": "TF concentration",
                "dna": "DNA template", "rnap": "T7 RNAP",
            }[x],
        )
        c1, c2 = st.columns(2)
        default_min = {"ligand": -10.0, "tf": -10.0, "dna": -10.0, "rnap": -7.0}
        default_max = {"ligand": -4.0,  "tf": -5.5,  "dna": -6.0,  "rnap": -4.0}
        with c1:
            log_min = st.slider("log10 min (M)", -14.0, -3.0,
                                default_min[titrant], step=0.5, key="sens_xmin")
        with c2:
            log_max = st.slider("log10 max (M)", -11.0, -2.0,
                                default_max[titrant], step=0.5, key="sens_xmax")
        n_pts = st.slider("Points", 15, 60, 30, step=5, key="sens_npts")
        ep = st.slider("Endpoint (min)", 5, 240, 60, step=5, key="sens_ep")

        _section("Fixed background")
        if titrant != "tf":
            tf_nm = st.number_input("[TF] fixed (nM)", 0.0, 5000.0,
                                    float(params.TF_T_default*1e9), step=50.0,
                                    key="sens_tf_fix")
            TF_T_fixed = tf_nm * 1e-9
        else:
            TF_T_fixed = 0.0
        if titrant != "ligand":
            lig_um = st.number_input("[Ligand] fixed (µM)", 0.0, 1000.0, 0.0,
                                     step=0.1, key="sens_lig_fix")
            L_T_fixed = lig_um * 1e-6
        else:
            L_T_fixed = 0.0

        _section("Parameter to vary")
        param_name = st.selectbox(
            "Parameter",
            list(_PARAM_META.keys()),
            key="sens_par",
            format_func=lambda x: _PARAM_META[x][0],
        )
        label, unit, mult, disp_unit = _PARAM_META[param_name]
        curr = getattr(params, param_name)
        for k, v in tf_overrides.items():
            if k == param_name:
                curr = v

        st.caption(
            f"Current value: **{curr*mult:.4g} {disp_unit}**  "
            f"(= {curr:.3e} {unit})"
        )
        default_vals_disp = f"{curr*mult*0.01:.3g}, {curr*mult*0.1:.3g}, " \
                             f"{curr*mult:.3g}, {curr*mult*10:.3g}, " \
                             f"{curr*mult*100:.3g}"
        raw_vals = st.text_input(
            f"Values ({disp_unit}, comma-separated)",
            default_vals_disp, key="sens_vals",
            help=f"Each value becomes one curve. Enter in {disp_unit}; the model "
                 f"converts internally.",
        )

        _section("Display")
        y_mode = st.radio("Y-axis",
                          ["Absolute (µM)", "Normalised (% max)", "Fold change"],
                          key="sens_ymode", horizontal=True)
        x_scale = st.radio("X-axis scale", ["Log", "Linear"],
                           key="sens_xscale", horizontal=True)

    # ── BUILD PLOT ──
    with col_plot:
        try:
            sweep_vals_disp = [float(v.strip()) for v in raw_vals.split(",")
                               if v.strip()]
        except ValueError:
            st.error("Could not parse the value list — use comma-separated numbers.")
            return
        sweep_vals = [v / mult for v in sweep_vals_disp]  # back to SI

        concentrations = np.logspace(log_min, log_max, n_pts)
        conc_tuple = tuple(concentrations.tolist())
        x_um = concentrations * 1e6
        x_labels = {"ligand": "Ligand (µM)", "tf": "TF (µM)",
                    "dna": "DNA (µM)", "rnap": "RNAP (µM)"}

        fig = go.Figure()
        rows = []

        tf_dr = 0.0 if titrant == "tf" else TF_T_fixed
        l_dr  = 0.0 if titrant == "ligand" else L_T_fixed

        for idx, (v_disp, v_si) in enumerate(zip(sweep_vals_disp, sweep_vals)):
            color = PALETTE[idx % len(PALETTE)]
            overrides = dict(tf_overrides)
            overrides[param_name] = v_si

            res = cached_dose_response(
                system_name, titrant, conc_tuple, ep,
                DNA_T, tf_dr, l_dr, RNAP_T, NTP_T, DFHBI_T,
                **overrides,
            )
            if res.get("error"):
                st.warning(f"{param_name}={v_disp}: {res['error']}")
                continue
            fluor = res["Fluor_endpoint_uM"]
            y_vals = (normalize_curve(fluor, "percent_max") if y_mode.startswith("Norm")
                      else normalize_curve(fluor, "fold_change") if "Fold" in y_mode
                      else fluor)
            lbl = f"{param_name} = {v_disp:.3g} {disp_unit}"
            fig.add_trace(go.Scatter(
                x=x_um, y=y_vals, mode="lines+markers", name=lbl,
                line=dict(color=color, width=2.5), marker=dict(size=5),
                hovertemplate=f"<b>{lbl}</b><br>[x]=%{{x:.2e}} µM<br>"
                              f"Signal=%{{y:.4f}}<extra></extra>",
            ))
            ec50_v = estimate_ec50(concentrations, fluor)
            rows.append({
                "Curve": lbl,
                "Max (µM)": f"{np.max(fluor):.3f}",
                "Min (µM)": f"{np.min(fluor):.4f}",
                "Fold range": f"{np.max(fluor)/max(np.min(fluor),1e-10):.1f}×",
                "~EC50 (M)": f"{ec50_v:.2e}" if ec50_v else "N/A",
            })

        y_label = ("Normalised signal (% max)" if y_mode.startswith("Norm")
                   else "Fold change" if "Fold" in y_mode
                   else "Endpoint fluorescence (µM)")
        _style_fig(fig, x_labels[titrant], y_label, height=600, right_margin=260)
        fig.update_xaxes(type="log" if x_scale == "Log" else "linear")
        st.plotly_chart(fig, use_container_width=True)
        png_download_button(fig, f"sensitivity_{param_name}.png",
                            key="sens_png")

        if rows:
            st.markdown("---")
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — SYSTEM COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def tab_system_compare():
    st.header("System Comparison")
    st.caption("Repression and induction curves across all built-in TF systems.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dna_nm = st.select_slider("[DNA]", DNA_PRESETS_NM, value=25.0,
                                   key="cmp_dna",
                                   format_func=lambda x: f"{x} nM")
    with c2:
        rnap_um = st.number_input("[RNAP] (µM)", 0.5, 10.0, 5.0, step=0.5,
                                   key="cmp_rnap")
    with c3:
        ep_min = st.slider("Endpoint (min)", 10, 120, 60, step=10, key="cmp_ep")
    with c4:
        show_ind = st.checkbox("Induction curves", value=True, key="cmp_ind")

    systems = list_systems()
    tf_concs = np.logspace(-9, -5.5, 45)
    tf_tup = tuple(tf_concs.tolist())
    lig_concs = np.logspace(-9, -3, 45)
    lig_tup = tuple(lig_concs.tolist())

    if show_ind:
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Repression (TF titration, no ligand)",
                                            "Induction (ligand titration, max TF)"),
                            horizontal_spacing=0.08)
    else:
        fig = go.Figure()

    rows = []
    for i, sn in enumerate(systems):
        color = PALETTE[i % len(PALETTE)]
        p = get_system_params(sn)
        rnap = rnap_um * 1e-6

        r_rep = cached_dose_response(sn, "tf", tf_tup, ep_min,
                                      dna_nm*1e-9, 0.0, 0.0, rnap,
                                      p.NTP_T_default, p.DFHBI_T_default)
        if r_rep.get("error"):
            continue

        y_rep = r_rep["Fluor_endpoint_uM"]
        kw = dict(x=tf_concs*1e6, y=y_rep, mode="lines", name=sn.replace("_","/"),
                  line=dict(color=color, width=2.5), legendgroup=sn,
                  showlegend=True)
        if show_ind:
            fig.add_trace(go.Scatter(**kw), row=1, col=1)
        else:
            fig.add_trace(go.Scatter(**kw))

        hf_rep = fit_hill(tf_concs, y_rep)
        row = {"System": sn.replace("_","/"),
               "K_D,apo (M)": f"{p.K_D_apo:.2e}",
               "K_D,holo (M)": f"{p.K_D_holo:.2e}",
               "K_D,ligand (M)": f"{p.K_D_L:.2e}",
               "Max (µM)": f"{np.max(y_rep):.3f}",
               "Repression": f"{np.max(y_rep)/max(np.min(y_rep),1e-10):.0f}×",
               "IC50 (M)": f"{hf_rep['ec50']:.2e}" if hf_rep else "N/A",
               "n_Hill (rep)": f"{hf_rep['n_hill']:.2f}" if hf_rep else "N/A"}

        if show_ind:
            r_ind = cached_dose_response(sn, "ligand", lig_tup, ep_min,
                                          dna_nm*1e-9, p.TF_T_default, 0.0, rnap,
                                          p.NTP_T_default, p.DFHBI_T_default)
            if not r_ind.get("error"):
                fig.add_trace(go.Scatter(
                    x=lig_concs*1e6, y=r_ind["Fluor_endpoint_uM"],
                    mode="lines", name=sn.replace("_","/"),
                    line=dict(color=color, width=2.5),
                    legendgroup=sn, showlegend=False,
                ), row=1, col=2)
                hf_ind = fit_hill(lig_concs, r_ind["Fluor_endpoint_uM"])
                row["EC50 ind (M)"] = f"{hf_ind['ec50']:.2e}" if hf_ind else "N/A"
                row["n_Hill (ind)"] = f"{hf_ind['n_hill']:.2f}" if hf_ind else "N/A"

        rows.append(row)

    if show_ind:
        fig.update_xaxes(title_text="[TF] (µM)", type="log",
                         showgrid=True, gridcolor="#E8E8E8", row=1, col=1)
        fig.update_xaxes(title_text="[Ligand] (µM)", type="log",
                         showgrid=True, gridcolor="#E8E8E8", row=1, col=2)
        fig.update_yaxes(title_text="Fluorescence (µM)",
                         showgrid=True, gridcolor="#E8E8E8")
    else:
        fig.update_xaxes(title_text="[TF] (µM)", type="log",
                         showgrid=True, gridcolor="#E8E8E8")
        fig.update_yaxes(title_text="Fluorescence (µM)",
                         showgrid=True, gridcolor="#E8E8E8")

    fig.update_layout(height=560, template="plotly_white",
                      legend=dict(x=1.02, y=1, font=dict(size=11)),
                      margin=dict(l=80, r=200, t=60, b=60))
    st.plotly_chart(fig, use_container_width=True)
    png_download_button(fig, "system_comparison.png", key="cmp_png")

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6 — SOLVER (fit experimental data to the mechanistic model)
# ═══════════════════════════════════════════════════════════════════════════

_FITTABLE_PARAMS = {
    "K_D_apo":     ("K_D,apo (M)",         "M"),
    "K_D_holo":    ("K_D,holo (M)",        "M"),
    "K_D_L":       ("K_D,L (M)",           "M"),
    "K_D_RNAP":    ("K_D,RNAP (M)",        "M"),
    "K_dimer":     ("K_dimer (M)",         "M"),
    "k_tx":        ("k_tx (s⁻¹)",          "s⁻¹"),
    "k_rna_deg":   ("k_rna_deg (s⁻¹)",     "s⁻¹"),
    "k_rnap_inact":("k_rnap_inact (s⁻¹)",  "s⁻¹"),
    "k_fold":      ("k_fold (s⁻¹)",        "s⁻¹"),
    "k_bleach":    ("k_bleach (s⁻¹)",      "s⁻¹"),
    "scale_factor":("scale_factor",        "—"),
}


def _parse_csv_two_columns(df: pd.DataFrame, x_keywords, y_keywords):
    """Find the X and Y columns by keyword; return (x, y) numpy arrays."""
    def _find(keywords):
        for c in df.columns:
            low = c.lower()
            if any(k in low for k in keywords):
                return c
        return None
    xc = _find(x_keywords)
    yc = _find(y_keywords)
    if xc is None or yc is None:
        return None, None, xc, yc
    sub = df[[xc, yc]].dropna().astype(float)
    return sub[xc].to_numpy(), sub[yc].to_numpy(), xc, yc


def tab_solver():
    st.header("Solver — fit data to the mechanistic model")
    st.caption(
        "Upload dose–response or kinetic data, specify the experimental "
        "conditions, choose which parameters to float, and solve. "
        "Wraps `fit_dose_response` / `fit_kinetics` (two-phase global + local "
        "optimisation) from `rosalind_ode.fitting`."
    )

    # Lazy import — fitting has heavy deps (scipy.optimize)
    try:
        from rosalind_ode.fitting import (
            fit_dose_response, fit_kinetics,
            auto_detect_fit_params, _DEFAULT_BOUNDS,
        )
    except Exception as e:
        st.error(f"Could not import fitting module: {e}")
        return

    col_ctrl, col_plot = st.columns([1, 2.1], gap="large")

    with col_ctrl:
        _section("Data type")
        data_kind = st.radio("What are you fitting?",
                             ["Dose–response (endpoint)", "Kinetic trace"],
                             key="solv_kind", horizontal=False)

        _section("Upload CSV")
        if data_kind.startswith("Dose"):
            st.caption("Columns: `concentration_uM`, `fluorescence` (see Theory tab).")
        else:
            st.caption("Columns: `time_min`, `fluorescence` (see Theory tab).")
        upl = st.file_uploader("CSV file", type=["csv"], key="solv_upl")
        use_demo = st.checkbox("Use synthetic demo data instead", value=(upl is None),
                                key="solv_demo")

        _section("System & TF baseline")
        system_name = st.selectbox(
            "Base parameter set", list_systems(), key="solv_sys",
            format_func=lambda x: x.replace("_", " / "),
        )
        base_params = get_system_params(system_name)
        tf_overrides = sidebar_tf_params(base_params, "solv_")
        # apply overrides to a working copy
        working = base_params.copy() if hasattr(base_params, "copy") else base_params
        for k, v in tf_overrides.items():
            if hasattr(working, k) and v is not None:
                setattr(working, k, v)

        _section("Fixed experimental conditions")
        c1, c2 = st.columns(2)
        with c1:
            dna_nm = st.number_input("[DNA] (nM)", 0.1, 500.0,
                                      float(working.DNA_T_default*1e9), step=0.5,
                                      key="solv_dna")
            rnap_um = st.number_input("[RNAP] (µM)", 0.1, 20.0,
                                       float(working.RNAP_T_default*1e6), step=0.5,
                                       key="solv_rnap")
            ntp_mm = st.number_input("[NTP] per base (mM)", 0.5, 20.0, 2.85,
                                      step=0.05, key="solv_ntp")
        with c2:
            dfhbi_um = st.number_input("[DFHBI] (µM)", 1.0, 500.0, 200.0,
                                        step=10.0, key="solv_dfhbi")
            if data_kind.startswith("Dose"):
                titrant = st.selectbox(
                    "Titrant (x-axis)",
                    ["ligand", "tf", "dna", "rnap"],
                    key="solv_titrant",
                    format_func=lambda x: {"ligand":"Ligand","tf":"TF",
                                           "dna":"DNA","rnap":"RNAP"}[x],
                )
                endpoint_min = st.number_input("Endpoint (min)", 5.0, 720.0, 60.0,
                                                step=5.0, key="solv_ep")
            else:
                titrant = None
                endpoint_min = None

        # Fixed non-titrated concentrations
        if data_kind.startswith("Dose"):
            cf1, cf2 = st.columns(2)
            with cf1:
                tf_fix_nm = st.number_input(
                    "[TF] fixed (nM)", 0.0, 5000.0,
                    float(working.TF_T_default*1e9), step=10.0, key="solv_tffix",
                    help="Used when titrant ≠ TF. Ignored for TF titration."
                )
            with cf2:
                lig_fix_um = st.number_input(
                    "[Ligand] fixed (µM)", 0.0, 1000.0, 0.0, step=0.1,
                    key="solv_ligfix",
                    help="Used when titrant ≠ ligand. Ignored for ligand titration."
                )
        else:
            tf_fix_nm = st.number_input(
                "[TF] (nM)", 0.0, 5000.0,
                float(working.TF_T_default*1e9), step=10.0, key="solv_tffix_k",
            )
            lig_fix_um = st.number_input(
                "[Ligand] (µM)", 0.0, 1000.0, 0.0, step=0.1, key="solv_ligfix_k",
            )

        DNA_T_fix = dna_nm * 1e-9
        RNAP_T_fix = rnap_um * 1e-6
        NTP_T_fix = ntp_mm * 4e-3
        DFHBI_T_fix = dfhbi_um * 1e-6
        TF_T_fix = tf_fix_nm * 1e-9
        L_T_fix = lig_fix_um * 1e-6

        _section("Parameters to float")
        if data_kind.startswith("Dose") and titrant is not None:
            auto_names, _ = auto_detect_fit_params(titrant)
            st.caption(f"Auto-detected for '{titrant}' titration: "
                       f"{', '.join(auto_names)}")
        else:
            auto_names = ["k_tx", "k_fold", "k_rnap_inact", "scale_factor"]
            st.caption(f"Auto-detected for kinetic fit: "
                       f"{', '.join(auto_names)}")

        param_selected = st.multiselect(
            "Free parameters (log-space fit)",
            options=list(_FITTABLE_PARAMS.keys()),
            default=auto_names,
            format_func=lambda p: _FITTABLE_PARAMS[p][0],
            key="solv_pnames",
        )

        with st.expander("Custom bounds (advanced)"):
            st.caption("Leave blank to use defaults. Values in log10 (base-10).")
            custom_bounds = {}
            for p in param_selected:
                lo_def, hi_def = _DEFAULT_BOUNDS.get(p, (1e-10, 1e3))
                c1_, c2_ = st.columns(2)
                with c1_:
                    lo = st.text_input(
                        f"{p} min", value=f"{np.log10(lo_def):.2f}",
                        key=f"solv_lo_{p}",
                    )
                with c2_:
                    hi = st.text_input(
                        f"{p} max", value=f"{np.log10(hi_def):.2f}",
                        key=f"solv_hi_{p}",
                    )
                try:
                    custom_bounds[p] = (10.0 ** float(lo), 10.0 ** float(hi))
                except ValueError:
                    custom_bounds[p] = (lo_def, hi_def)

        _section("Solver settings")
        c1, c2 = st.columns(2)
        with c1:
            maxiter_global = int(st.number_input(
                "Global maxiter", 50, 5000, 300, step=50, key="solv_mg",
                help="Differential evolution iterations. More = slower but better.",
            ))
        with c2:
            maxiter_local = int(st.number_input(
                "Local maxiter", 50, 5000, 300, step=50, key="solv_ml",
                help="L-BFGS-B refinement iterations.",
            ))
        run_fit = st.button("Run fit", type="primary", use_container_width=True,
                            key="solv_run")

    # ───────────────────── LOAD DATA ────────────────────────
    with col_plot:
        x_data, y_data = None, None
        if use_demo:
            # Synthetic demo generated from the current working params
            try:
                model = ROSALINDModel(working)
                if data_kind.startswith("Dose"):
                    x_demo_um = np.logspace(-3, 2, 12)
                    dr = model.dose_response(
                        titrant=titrant or "ligand",
                        concentrations=x_demo_um*1e-6,
                        endpoint_min=endpoint_min or 60.0,
                        DNA_T=DNA_T_fix, TF_T=TF_T_fix, L_T=L_T_fix,
                        RNAP_T=RNAP_T_fix, NTP_T=NTP_T_fix, DFHBI_T=DFHBI_T_fix,
                    )
                    rng = np.random.default_rng(0)
                    y_clean = dr["Fluor_endpoint_uM"]
                    noise = rng.normal(0, 0.03*np.max(y_clean)+1e-6, y_clean.shape)
                    x_data, y_data = x_demo_um, y_clean + noise
                    st.caption("Synthetic dose–response — 12 points, 3% Gaussian noise.")
                else:
                    t_demo = np.linspace(0, 120, 30)
                    sim = model.simulate(
                        DNA_T=DNA_T_fix, TF_T=TF_T_fix, L_T=L_T_fix,
                        RNAP_T=RNAP_T_fix, NTP_T=NTP_T_fix, DFHBI_T=DFHBI_T_fix,
                        t_end_min=120.0, n_points=30,
                    )
                    rng = np.random.default_rng(0)
                    y_clean = sim["Fluor_uM"]
                    noise = rng.normal(0, 0.03*np.max(y_clean)+1e-6, y_clean.shape)
                    x_data, y_data = sim["time_min"], y_clean + noise
                    st.caption("Synthetic kinetic trace — 30 points, 3% Gaussian noise.")
            except Exception as e:
                st.error(f"Could not build demo data: {e}")
                return
        elif upl is not None:
            try:
                df = pd.read_csv(upl)
                st.caption("Uploaded data (first 5 rows):")
                st.dataframe(df.head(), use_container_width=True)
                if data_kind.startswith("Dose"):
                    x_data, y_data, xc, yc = _parse_csv_two_columns(
                        df, ["conc"], ["fluor", "signal", "mean"],
                    )
                    if x_data is None:
                        st.error("Could not find `concentration_uM` and "
                                 "`fluorescence` columns.")
                        return
                    st.caption(f"Using columns: `{xc}` → x (µM), `{yc}` → y")
                else:
                    x_data, y_data, xc, yc = _parse_csv_two_columns(
                        df, ["time"], ["fluor", "signal", "mean"],
                    )
                    if x_data is None:
                        st.error("Could not find `time_min` and "
                                 "`fluorescence` columns.")
                        return
                    st.caption(f"Using columns: `{xc}` → t (min), `{yc}` → y")
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
                return
        else:
            st.info("Upload a CSV or enable the synthetic demo in the left panel.")
            return

        # ─── Preview ───
        fig_prev = go.Figure(go.Scatter(
            x=x_data, y=y_data, mode="markers",
            marker=dict(size=9, color="#2e6da4"), name="Data",
        ))
        x_lbl = ("Titrant (µM)" if data_kind.startswith("Dose")
                 else "Time (min)")
        _style_fig(fig_prev, x_lbl, "Fluorescence", height=380, right_margin=60)
        if data_kind.startswith("Dose"):
            fig_prev.update_xaxes(type="log")
        st.plotly_chart(fig_prev, use_container_width=True)

        if not run_fit:
            st.info("Configure conditions and press **Run fit**.")
            return

        if not param_selected:
            st.warning("Select at least one parameter to fit.")
            return

        # ─── RUN FIT ───
        with st.spinner("Running two-phase optimisation (global DE → local L-BFGS-B)…"):
            try:
                if data_kind.startswith("Dose"):
                    fixed_conc = dict(
                        DNA_T=DNA_T_fix, TF_T=TF_T_fix, L_T=L_T_fix,
                        RNAP_T=RNAP_T_fix, NTP_T=NTP_T_fix, DFHBI_T=DFHBI_T_fix,
                    )
                    result = fit_dose_response(
                        x_data_um=np.asarray(x_data, dtype=float),
                        y_data=np.asarray(y_data, dtype=float),
                        params=working,
                        titrant=titrant,
                        endpoint_min=endpoint_min,
                        param_names=param_selected,
                        bounds=custom_bounds,
                        fixed_concentrations=fixed_conc,
                        maxiter_global=maxiter_global,
                        maxiter_local=maxiter_local,
                    )
                else:
                    concs = dict(
                        DNA_T=DNA_T_fix, TF_T=TF_T_fix, L_T=L_T_fix,
                        RNAP_T=RNAP_T_fix, NTP_T=NTP_T_fix, DFHBI_T=DFHBI_T_fix,
                    )
                    result = fit_kinetics(
                        time_min=np.asarray(x_data, dtype=float),
                        fluor_data=np.asarray(y_data, dtype=float),
                        params=working,
                        concentrations=concs,
                        param_names=param_selected,
                        bounds=custom_bounds,
                        maxiter_global=maxiter_global,
                        maxiter_local=maxiter_local,
                    )
            except Exception as e:
                st.error(f"Fit failed: {e}")
                return

        # ─── RESULTS ───
        st.success(
            f"Fit complete — R² = **{result.r_squared:.4f}**, "
            f"adj. R² = **{result.adjusted_r_squared:.4f}**, "
            f"nfev = {result.nfev}"
        )

        # Fit plot
        fig = make_subplots(rows=2, cols=1,
                            row_heights=[0.72, 0.28],
                            vertical_spacing=0.08,
                            subplot_titles=("Model ⟷ Data", "Residuals"))
        # Data
        fig.add_trace(go.Scatter(
            x=x_data, y=y_data, mode="markers",
            marker=dict(size=9, symbol="circle-open",
                        color="#1a3a5c", line=dict(width=2)),
            name="Data",
        ), row=1, col=1)
        # Fit
        fig.add_trace(go.Scatter(
            x=result.x_fit, y=result.y_fit, mode="lines",
            line=dict(color="#E15759", width=2.5),
            name="Model fit",
        ), row=1, col=1)
        # Residuals
        fig.add_trace(go.Scatter(
            x=x_data, y=result.residuals, mode="markers",
            marker=dict(size=7, color="#59A14F"),
            name="Residuals", showlegend=False,
        ), row=2, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="#888", row=2, col=1)

        fig.update_xaxes(title_text=x_lbl,
                         type="log" if data_kind.startswith("Dose") else "linear",
                         row=1, col=1,
                         showgrid=True, gridcolor="#E8E8E8")
        fig.update_xaxes(title_text=x_lbl,
                         type="log" if data_kind.startswith("Dose") else "linear",
                         row=2, col=1,
                         showgrid=True, gridcolor="#E8E8E8")
        fig.update_yaxes(title_text="Fluorescence", row=1, col=1,
                         showgrid=True, gridcolor="#E8E8E8")
        fig.update_yaxes(title_text="y − ŷ", row=2, col=1,
                         showgrid=True, gridcolor="#E8E8E8")
        fig.update_layout(height=680, template="plotly_white",
                          legend=dict(x=1.02, y=1),
                          margin=dict(l=80, r=200, t=60, b=60))
        st.plotly_chart(fig, use_container_width=True)

        # Parameter table
        st.markdown("---")
        st.subheader("Fitted parameters")
        rows = []
        for p in param_selected:
            val = result.fitted_params[p]
            ci = result.confidence_intervals.get(p, (np.nan, np.nan))
            rows.append({
                "Parameter": _FITTABLE_PARAMS.get(p, (p,))[0],
                "Fitted": f"{val:.4e}",
                "95% CI (lower)": (f"{ci[0]:.3e}"
                                    if np.isfinite(ci[0]) else "—"),
                "95% CI (upper)": (f"{ci[1]:.3e}"
                                    if np.isfinite(ci[1]) else "—"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("R²", f"{result.r_squared:.4f}")
        c2.metric("Adj. R²", f"{result.adjusted_r_squared:.4f}")
        c3.metric("Residual σ", f"{result.residual_std_error:.3e}")

        # PNG export
        ann_lines = [
            f"Fit: {'dose-response' if data_kind.startswith('Dose') else 'kinetic'}"
            f"  ·  System: {system_name}  ·  R²={result.r_squared:.4f}",
            "  ·  ".join(f"{p}={result.fitted_params[p]:.3e}"
                          for p in param_selected),
        ]
        png_download_button(fig, f"solver_{system_name}.png",
                            "\n".join(ann_lines), key="solv_png")

        # CSV download of fitted curve
        fit_df = pd.DataFrame({"x": result.x_fit, "y_fit": result.y_fit})
        st.download_button(
            "Export fitted curve (CSV)",
            fit_df.to_csv(index=False),
            f"solver_fit_{system_name}.csv", "text/csv",
            key="solv_csv",
        )


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _add_exp_data(fig, df, n_sim_curves):
    """Add experimental scatter traces to a figure."""
    conc_col = next((c for c in df.columns if "conc" in c.lower()), None)
    fluor_col = next((c for c in df.columns
                      if any(k in c.lower() for k in ["fluor","signal","mean"])), None)
    if not (conc_col and fluor_col):
        return
    has_grp = "group" in df.columns
    has_std = "std" in df.columns
    if has_grp:
        for gi, (gn, gdf) in enumerate(df.groupby("group")):
            col = PALETTE[(n_sim_curves + gi) % len(PALETTE)]
            fig.add_trace(go.Scatter(
                x=gdf[conc_col], y=gdf[fluor_col], mode="markers",
                name=f"Data: {gn}",
                marker=dict(size=9, symbol="circle-open",
                            color=col, line=dict(width=2)),
                error_y=dict(type="data", array=gdf["std"].values,
                             visible=True) if has_std else None,
            ))
    else:
        fig.add_trace(go.Scatter(
            x=df[conc_col], y=df[fluor_col], mode="markers",
            name="Experimental",
            marker=dict(size=9, symbol="circle-open",
                        color="black", line=dict(width=2)),
            error_y=dict(type="data", array=df["std"].values,
                         visible=True) if has_std else None,
        ))


def _style_fig(fig, x_label, y_label, height=600, right_margin=200):
    fig.update_xaxes(title_text=x_label,
                     showgrid=True, gridwidth=1, gridcolor="#E8E8E8",
                     minor=dict(showgrid=True, gridcolor="#F5F5F5"))
    fig.update_yaxes(title_text=y_label,
                     showgrid=True, gridwidth=1, gridcolor="#E8E8E8")
    fig.update_layout(
        height=height, template="plotly_white", font=dict(size=12),
        legend=dict(orientation="v", x=1.02, y=1, font=dict(size=10),
                    bgcolor="rgba(255,255,255,0.9)", bordercolor="#ccc",
                    borderwidth=1),
        margin=dict(l=80, r=right_margin, t=40, b=70),
    )


def _build_annotation(system_name, DNA_T, RNAP_T, NTP_T, DFHBI_T,
                       endpoint_min, tf_overrides, hill_fits):
    """Build a parameter annotation string for PNG export."""
    parts = [
        f"System: {system_name}  |  DNA: {DNA_T*1e9:.1f} nM  |  "
        f"RNAP: {RNAP_T*1e6:.1f} µM  |  NTP: {NTP_T/4e-3:.2f} mM each  |  "
        f"DFHBI: {DFHBI_T*1e6:.0f} µM  |  Endpoint: {endpoint_min} min",
        f"K_D,apo: {tf_overrides.get('K_D_apo', '—'):.2e} M  |  "
        f"K_D,holo: {tf_overrides.get('K_D_holo', '—'):.2e} M  |  "
        f"K_D,L: {tf_overrides.get('K_D_L', '—'):.2e} M  |  "
        f"K_dimer: {tf_overrides.get('K_dimer', '—'):.2e} M",
    ]
    for lbl, hf, _ in hill_fits:
        parts.append(
            f"Hill [{lbl}]: {hf['fit_type']} | "
            f"EC50={hf['ec50']:.3e} M | n={hf['n_hill']:.2f} | R²={hf['r_squared']:.4f}"
        )
    return "  ·  ".join(parts[:1]) + ("\n" + "  ·  ".join(parts[1:]) if len(parts) > 1 else "")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    st.markdown("""
    <div class="app-header">
      <h1>🧬 ROSALIND ODE Simulator</h1>
      <p>Hybrid equilibrium–kinetic model for cell-free transcription factor biosensors
         &nbsp;·&nbsp; T7 IVT &nbsp;·&nbsp; 3WJdB / DFHBI-1T aptamer readout</p>
    </div>
    """, unsafe_allow_html=True)

    tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📖 Model & Theory",
        "📉 Dose–Response",
        "⏱ Multi-Condition Kinetics",
        "🔬 Single Kinetic Trace",
        "🎚 Parameter Sensitivity",
        "⚖️ System Comparison",
        "🧪 Solver",
    ])

    with tab0:
        tab_theory()
    with tab1:
        tab_dose_response()
    with tab2:
        tab_multi_kinetics()
    with tab3:
        tab_kinetics()
    with tab4:
        tab_sensitivity()
    with tab5:
        tab_system_compare()
    with tab6:
        tab_solver()


if __name__ == "__main__":
    main()

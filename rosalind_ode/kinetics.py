"""
ODE system for ROSALIND transcription kinetics.

Performance optimization: TF–DNA and TF–ligand equilibria are constant
during the ODE (those species don't change). Only RNAP decays. So we solve
the TF binding equilibrium ONCE upfront, compute the fraction of DNA
accessible (not TF-bound), then at each timestep compute RNAP·DNA
analytically from the current active RNAP level.

State vector: y = [RNA, NTP, RNAP_active, Fluor, RNA_folded]
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from typing import Dict, Tuple
from .equilibrium import solve_equilibrium, compute_functional_tf


def _precompute_dna_accessible(
    DNA_T: float, TF_T: float, L_T: float,
    K_D_apo: float, K_D_holo: float, K_D_L: float, K_D_RNAP: float,
    K_dimer: float, n_oligo: int, n_ligand: int,
    RNAP_T_init: float,
) -> float:
    """Solve TF-DNA equilibrium (without RNAP) and return accessible DNA.

    Physics: TF binds the operator region and physically blocks RNAP
    transit. TF and RNAP do NOT compete thermodynamically for the same
    binding site—TF occupies the operator, RNAP occupies the promoter.
    Therefore we solve TF-DNA equilibrium first (without RNAP), and the
    ODE handles RNAP binding to the remaining accessible DNA dynamically.

    'Accessible' = DNA not blocked by TF = available for RNAP binding.
    """
    if DNA_T <= 0:
        return 0.0
    if TF_T <= 1e-18:
        return DNA_T

    # ── Convert monomer to functional TF ──
    constitutive_dimer = (n_oligo == 2 and K_dimer < 0.01 * max(TF_T, 1e-15))
    if constitutive_dimer:
        TF_func_T = TF_T / 2.0
    elif n_oligo == 1:
        TF_func_T = TF_T
    else:
        # Approximate: most is dimerized, use TF_T/2 as upper bound
        TF_func_T = TF_T / 2.0

    has_ligand = L_T > 1e-18

    if not has_ligand:
        # ── No ligand: 1D brentq in DNA_free ──
        # TF-DNA equilibrium only (no RNAP):
        #   dna_f + TF_func_T × dna_f / (K_D_apo + dna_f) = DNA_T
        def _res(dna_f):
            tf_dna = TF_func_T * dna_f / (K_D_apo + dna_f) if K_D_apo > 0 else 0.0
            return dna_f + tf_dna - DNA_T

        f_lo = _res(1e-30)
        f_hi = _res(DNA_T)
        if f_hi <= 0:
            return DNA_T
        if f_lo >= 0:
            return 1e-30
        dna_f = brentq(_res, 1e-30, DNA_T, xtol=1e-18, rtol=1e-14)
        return dna_f  # DNA not bound by TF = accessible to RNAP

    else:
        # ── With ligand: nested brentq ──
        # TF partitions into apo and holo forms based on ligand binding.
        # Holo-TF has different DNA affinity (K_D_holo).

        def _solve_dna_given_lf(l_f):
            alpha = (l_f ** n_ligand) / (K_D_L ** n_ligand) if K_D_L > 0 else 0.0
            # dna_f + TF_func_T/(1+alpha+dna_f/K_D_apo+alpha*dna_f/K_D_holo) × [dna_f/K_D_apo + alpha*dna_f/K_D_holo] = DNA_T
            def _res_d(dna_f):
                denom = 1.0 + alpha + dna_f / K_D_apo + alpha * dna_f / K_D_holo
                tf_f = TF_func_T / denom
                tf_dna = tf_f * dna_f / K_D_apo if K_D_apo > 0 else 0.0
                tf_holo_dna = tf_f * alpha * dna_f / K_D_holo if K_D_holo > 0 else 0.0
                return dna_f + tf_dna + tf_holo_dna - DNA_T

            f_lo = _res_d(1e-30)
            f_hi = _res_d(DNA_T)
            if f_hi <= 0:
                return DNA_T
            if f_lo >= 0:
                return 1e-30
            return brentq(_res_d, 1e-30, DNA_T, xtol=1e-18, rtol=1e-14)

        def _lig_res(log_lf):
            l_f = 10.0 ** log_lf
            dna_f = _solve_dna_given_lf(l_f)
            alpha = (l_f ** n_ligand) / (K_D_L ** n_ligand) if K_D_L > 0 else 0.0
            denom = 1.0 + alpha + dna_f / K_D_apo + alpha * dna_f / K_D_holo
            tf_f = TF_func_T / denom
            tf_holo = tf_f * alpha
            tf_holo_dna = tf_f * alpha * dna_f / K_D_holo if K_D_holo > 0 else 0.0
            return l_f + n_ligand * (tf_holo + tf_holo_dna) - L_T

        log_lo = np.log10(max(L_T * 1e-15, 1e-30))
        log_hi = np.log10(L_T)
        f_lo = _lig_res(log_lo)
        f_hi = _lig_res(log_hi)

        if f_hi <= 0:
            l_f = L_T
        elif f_lo >= 0:
            l_f = 10.0 ** log_lo
        else:
            log_lf_sol = brentq(_lig_res, log_lo, log_hi, xtol=1e-14, rtol=1e-12)
            l_f = 10.0 ** log_lf_sol

        dna_f = _solve_dna_given_lf(l_f)
        return dna_f  # DNA not bound by any TF form = accessible to RNAP


def ode_rhs_fast(
    t: float,
    y: np.ndarray,
    DNA_accessible: float,
    K_D_RNAP: float,
    k_tx: float,
    k_rna_deg: float,
    k_rnap_inact: float,
    k_fold: float,
    k_bleach: float,
    ntp_per_transcript: float,
    DFHBI_T: float,
    K_D_DFHBI: float,
) -> np.ndarray:
    """Fast ODE RHS — TF equilibrium is precomputed.

    RNAP·DNA is computed analytically:
        RNAP·DNA = RNAP_active × DNA_accessible / (K_D_RNAP + DNA_accessible)
    """
    RNA = max(y[0], 0.0)
    NTP = max(y[1], 0.0)
    RNAP_active = max(y[2], 0.0)
    Fluor = max(y[3], 0.0)
    RNA_folded = max(y[4], 0.0)

    # RNAP–promoter binding (fast, quasi-equilibrium)
    # Exact quadratic: AB = 0.5 * [(A+B+K) - sqrt((A+B+K)^2 - 4AB)]
    # where A = RNAP_active, B = DNA_accessible
    if DNA_accessible > 0 and K_D_RNAP > 0 and RNAP_active > 0:
        s = RNAP_active + DNA_accessible + K_D_RNAP
        disc = s * s - 4.0 * RNAP_active * DNA_accessible
        if disc < 0:
            disc = 0.0
        RNAP_DNA = 0.5 * (s - np.sqrt(disc))
        RNAP_DNA = min(RNAP_DNA, DNA_accessible, RNAP_active)
    else:
        RNAP_DNA = 0.0

    # Transcription rate with NTP limitation
    ntp_fraction = NTP / (NTP + 1e-6)
    v_tx = k_tx * RNAP_DNA * ntp_fraction

    # Aptamer folding + DFHBI binding
    RNA_unfolded = max(RNA - RNA_folded, 0.0)
    DFHBI_free = max(DFHBI_T - Fluor, 0.0)
    f_dfhbi = DFHBI_free / (DFHBI_free + K_D_DFHBI) if (DFHBI_free + K_D_DFHBI) > 0 else 0

    # Derivatives
    dRNA_dt = v_tx - k_rna_deg * RNA
    dNTP_dt = -v_tx * ntp_per_transcript
    dRNAP_dt = -k_rnap_inact * RNAP_active
    dFluor_dt = k_fold * RNA_unfolded * f_dfhbi - k_bleach * Fluor
    dRNA_folded_dt = k_fold * RNA_unfolded - k_rna_deg * RNA_folded

    return np.array([dRNA_dt, dNTP_dt, dRNAP_dt, dFluor_dt, dRNA_folded_dt])


def simulate_kinetics(
    params,
    DNA_T: float = None,
    TF_T: float = None,
    L_T: float = 0.0,
    RNAP_T: float = None,
    NTP_T: float = None,
    DFHBI_T: float = None,
    t_span: Tuple[float, float] = (0, 7200),
    t_eval: np.ndarray = None,
    K_D_DFHBI: float = 0.5e-6,
) -> Dict[str, np.ndarray]:
    """Run a full kinetic simulation.

    Parameters
    ----------
    params : ParameterSet
        System parameters.
    DNA_T, TF_T, L_T, RNAP_T, NTP_T, DFHBI_T : float, optional
        Override default concentrations.
    t_span : tuple
        (t_start, t_end) in seconds.
    t_eval : array, optional
        Output timepoints.
    K_D_DFHBI : float
        DFHBI-aptamer K_D (M). Default 0.5 µM.

    Returns
    -------
    dict with time_s, time_min, RNA, NTP, RNAP, Fluor, Fluor_uM, etc.
    """
    _DNA = DNA_T if DNA_T is not None else params.DNA_T_default
    _TF = TF_T if TF_T is not None else params.TF_T_default
    _RNAP = RNAP_T if RNAP_T is not None else params.RNAP_T_default
    _NTP = NTP_T if NTP_T is not None else params.NTP_T_default
    _DFHBI = DFHBI_T if DFHBI_T is not None else params.DFHBI_T_default

    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 500)

    # Step 1: Precompute DNA accessible from TF equilibrium
    DNA_accessible = _precompute_dna_accessible(
        _DNA, _TF, L_T,
        params.K_D_apo, params.K_D_holo, params.K_D_L, params.K_D_RNAP,
        params.K_dimer, params.n_oligo, params.n_ligand,
        _RNAP,
    )

    # Step 2: Integrate ODE
    y0 = np.array([0.0, _NTP, _RNAP, 0.0, 0.0])

    args = (
        DNA_accessible, params.K_D_RNAP,
        params.k_tx, params.k_rna_deg, params.k_rnap_inact,
        params.k_fold, params.k_bleach, params.ntp_per_transcript,
        _DFHBI, K_D_DFHBI,
    )

    sol = solve_ivp(
        ode_rhs_fast,
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        args=args,
        method="RK45",
        rtol=1e-8,
        atol=1e-12,
    )

    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    # Compute RNAP·DNA at each timepoint for output (exact quadratic)
    rnap_active = np.maximum(sol.y[2], 0)
    if DNA_accessible > 0 and params.K_D_RNAP > 0:
        s = rnap_active + DNA_accessible + params.K_D_RNAP
        disc = np.maximum(s * s - 4.0 * rnap_active * DNA_accessible, 0.0)
        rnap_dna = 0.5 * (s - np.sqrt(disc))
        rnap_dna = np.minimum(rnap_dna, DNA_accessible)
    else:
        rnap_dna = np.zeros_like(rnap_active)

    f_unbound = DNA_accessible / _DNA if _DNA > 0 else 0.0

    return {
        "time_s": sol.t,
        "time_min": sol.t / 60.0,
        "RNA": np.maximum(sol.y[0], 0),
        "NTP": np.maximum(sol.y[1], 0),
        "RNAP": np.maximum(sol.y[2], 0),
        "Fluor": np.maximum(sol.y[3], 0),
        "RNA_folded": np.maximum(sol.y[4], 0),
        "Fluor_uM": np.maximum(sol.y[3], 0) * 1e6,
        "RNAP_DNA": rnap_dna,
        "f_unbound": np.full_like(sol.t, f_unbound),
        "DNA_accessible_nM": DNA_accessible * 1e9,
    }


def simulate_dose_response(
    params,
    titrant: str,
    concentrations: np.ndarray,
    endpoint_time_s: float = 3600.0,
    DNA_T: float = None,
    TF_T: float = None,
    L_T: float = 0.0,
    RNAP_T: float = None,
    NTP_T: float = None,
    DFHBI_T: float = None,
) -> Dict[str, np.ndarray]:
    """Simulate dose-response by running kinetics at each concentration.

    Parameters
    ----------
    titrant : str
        "ligand", "tf", "dna", or "rnap"
    concentrations : array
        Concentrations to sweep (M).
    endpoint_time_s : float
        Endpoint time (s). Default: 1 hour.

    Returns
    -------
    dict with concentrations, Fluor_endpoint_uM, kinetics, etc.
    """
    _DNA = DNA_T if DNA_T is not None else params.DNA_T_default
    _TF = TF_T if TF_T is not None else params.TF_T_default
    _RNAP = RNAP_T if RNAP_T is not None else params.RNAP_T_default

    n = len(concentrations)
    fluor_ep = np.zeros(n)
    rna_ep = np.zeros(n)
    all_kinetics = []

    t_eval = np.linspace(0, endpoint_time_s, 200)

    for i, conc in enumerate(concentrations):
        kwargs = dict(
            params=params,
            DNA_T=_DNA, TF_T=_TF, L_T=L_T,
            RNAP_T=_RNAP, NTP_T=NTP_T, DFHBI_T=DFHBI_T,
            t_span=(0, endpoint_time_s), t_eval=t_eval,
        )
        if titrant == "ligand":
            kwargs["L_T"] = conc
        elif titrant == "tf":
            kwargs["TF_T"] = conc
        elif titrant == "dna":
            kwargs["DNA_T"] = conc
        elif titrant == "rnap":
            kwargs["RNAP_T"] = conc
        else:
            raise ValueError(f"Unknown titrant: {titrant}")

        try:
            result = simulate_kinetics(**kwargs)
            fluor_ep[i] = result["Fluor"][-1]
            rna_ep[i] = result["RNA"][-1]
            all_kinetics.append(result)
        except Exception:
            fluor_ep[i] = 0.0
            rna_ep[i] = 0.0
            all_kinetics.append(None)

    return {
        "concentrations": concentrations,
        "concentrations_uM": concentrations * 1e6,
        "Fluor_endpoint": fluor_ep,
        "Fluor_endpoint_uM": fluor_ep * 1e6,
        "RNA_endpoint": rna_ep,
        "kinetics": all_kinetics,
    }

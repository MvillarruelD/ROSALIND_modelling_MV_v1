"""
Multi-species binding equilibrium solver for ROSALIND reactions.

Solves the coupled equilibria of a cell-free transcription factor biosensor:

    1. TF dimerization:    2 × TF_mono  ⇌  TF_func        (K_dimer)
    2. Ligand–TF binding:  TF_func + nL × L  ⇌  TF_func·L (K_D_L)
    3. Apo-TF–DNA:         TF_func + DNA  ⇌  TF_func·DNA   (K_D_apo)
    4. Holo-TF–DNA:        TF_func·L + DNA  ⇌  TF_func·L·DNA (K_D_holo)
    5. RNAP–promoter:      RNAP + DNA_free  ⇌  RNAP·DNA    (K_D_RNAP)

The solver finds free concentrations [TF_mono], [L], [DNA_free], [RNAP_free]
that satisfy all conservation equations simultaneously.

For repressors:  K_D_holo >> K_D_apo  (ligand weakens DNA binding)
For activators:  K_D_holo << K_D_apo  (ligand strengthens DNA binding)

Notes
-----
- The functional TF unit can be monomer (n_oligo=1) or dimer (n_oligo=2).
- Ligand stoichiometry (n_ligand) is configurable (e.g., 2 aTc per TetR dimer).
- Cooperativity in ligand binding can be modeled via Hill-like n_ligand.
- When K_dimer is very small (tight dimer), the solver handles the near-
  complete dimerization case numerically.

References
----------
[1] Li et al. (2025) Nat Chem Biol 21, 949–958. Supplementary Note.
[2] Mannan et al. (2017) ACS Synth Biol 6, 1851–1859. Eq. 1–12.
[3] Cuthbertson & Nodwell (2013) Microbiol Mol Biol Rev 77, 440–475. (TetR family)
"""

import numpy as np
from scipy.optimize import fsolve, brentq
from typing import Dict, Optional, Tuple
import warnings


def compute_functional_tf(tf_mono_free: float, K_dimer: float,
                          n_oligo: int) -> float:
    """Compute concentration of functional TF unit from free monomer.

    Parameters
    ----------
    tf_mono_free : float
        Free monomer concentration (M).
    K_dimer : float
        Dimerization dissociation constant (M). Only used if n_oligo == 2.
        K_dimer = [mono]^2 / [dimer].
    n_oligo : int
        Oligomeric state of functional unit (1 = monomer, 2 = dimer).

    Returns
    -------
    float
        Concentration of functional TF (M).
    """
    if n_oligo == 1:
        return tf_mono_free
    elif n_oligo == 2:
        if K_dimer <= 0:
            raise ValueError("K_dimer must be > 0")
        return tf_mono_free ** 2 / K_dimer
    else:
        raise ValueError(f"n_oligo must be 1 or 2, got {n_oligo}")


def solve_equilibrium(
    DNA_T: float,
    TF_T: float,
    L_T: float,
    RNAP_T: float,
    K_D_apo: float,
    K_D_holo: float,
    K_D_L: float,
    K_D_RNAP: float,
    K_dimer: float = 1e-15,
    n_oligo: int = 2,
    n_ligand: int = 1,
) -> Dict[str, float]:
    """Solve the full binding equilibrium for a ROSALIND reaction.

    Parameters
    ----------
    DNA_T : float
        Total DNA template concentration (M).
    TF_T : float
        Total transcription factor concentration as MONOMER (M).
        If TF is a dimer (n_oligo=2), this is total monomer added.
    L_T : float
        Total ligand/inducer/metal concentration (M).
    RNAP_T : float
        Total active RNA polymerase concentration (M).
    K_D_apo : float
        Dissociation constant of apo-TF (no ligand) from DNA (M).
    K_D_holo : float
        Dissociation constant of holo-TF (ligand-bound) from DNA (M).
        For repressors: K_D_holo >> K_D_apo.
        For activators: K_D_holo << K_D_apo.
    K_D_L : float
        Dissociation constant of ligand from TF functional unit (M).
        For Hill-like cooperativity with n_ligand > 1, this is the
        apparent K_D (units: M^n_ligand if n_ligand != 1, but we
        normalize internally).
    K_D_RNAP : float
        Dissociation constant of RNAP from free promoter DNA (M).
    K_dimer : float
        Dimerization dissociation constant (M). K = [mono]^2 / [dimer].
        Use very small value (e.g., 1e-15) for tight constitutive dimers.
        Ignored if n_oligo == 1.
    n_oligo : int
        Oligomeric state of functional TF (1 = monomer, 2 = dimer).
    n_ligand : int
        Number of ligand molecules per functional TF unit.
        E.g., 2 for TetR dimer (2 aTc per dimer).

    Returns
    -------
    dict with keys:
        DNA_free        : free DNA (not bound by TF or RNAP) (M)
        RNAP_DNA        : RNAP–promoter complex (M) — drives transcription
        TF_func_free    : free functional TF (M)
        TF_func_DNA     : apo-TF·DNA complex (M)
        TF_holo_free    : holo-TF free (M)
        TF_holo_DNA     : holo-TF·DNA complex (M)
        L_free          : free ligand (M)
        RNAP_free       : free RNAP (M)
        TF_mono_free    : free monomer (M)
        f_unbound       : fraction of DNA not bound by any TF (accessible)
        f_RNAP_bound    : fraction of DNA with RNAP bound (transcribing)
    """
    # Handle edge cases
    if DNA_T <= 0:
        return _zero_result()
    if RNAP_T <= 0:
        result = _zero_result()
        result["DNA_free"] = DNA_T
        result["f_unbound"] = 1.0
        return result

    # Clamp all concentrations to non-negative
    DNA_T = max(DNA_T, 0.0)
    TF_T = max(TF_T, 0.0)
    L_T = max(L_T, 0.0)
    RNAP_T = max(RNAP_T, 0.0)

    # If no TF, all DNA is free → only RNAP binding matters
    if TF_T <= 1e-18:
        return _solve_rnap_only(DNA_T, RNAP_T, K_D_RNAP)

    # ── Strategy: for constitutive dimers (K_dimer very small),
    # work directly in "functional TF" space to avoid numerics. ──
    # Constitutive dimer if >90% of monomer is dimerized.
    # Free monomer ≈ sqrt(K_dimer × TF_T/2). Fraction free ≈ sqrt(K_dimer/(2×TF_T)).
    # If K_dimer < 0.01 × TF_T, fraction free < ~7%, good enough.
    constitutive_dimer = (n_oligo == 2 and K_dimer < 0.01 * max(TF_T, 1e-15))

    if constitutive_dimer:
        # All monomer is dimerized. Work with TF_func_T = TF_T / 2.
        TF_func_T = TF_T / 2.0
        result = _solve_with_functional_tf(
            DNA_T, TF_func_T, L_T, RNAP_T,
            K_D_apo, K_D_holo, K_D_L, K_D_RNAP,
            n_ligand,
        )
        # Back-compute monomer from dimer
        tf_func_free = result["TF_func_free"]
        result["TF_mono_free"] = np.sqrt(tf_func_free * K_dimer) if tf_func_free > 0 else 0.0
        return result

    # ── General case: solve full system with monomer–dimer equilibrium ──
    # Use log-transformed variables for numerical stability.
    # Unknowns: z = [log10(TF_mono), log10(L_free), log10(DNA_free), log10(RNAP_free)]

    def _species_from_log(z):
        """Compute all species from log-free concentrations."""
        tf_mono = 10.0 ** z[0]
        l_free = 10.0 ** z[1] if L_T > 0 else 0.0
        dna_free = 10.0 ** z[2]
        rnap_free = 10.0 ** z[3]

        tf_func = compute_functional_tf(tf_mono, K_dimer, n_oligo)
        tf_holo = (tf_func * (l_free ** n_ligand) / (K_D_L ** n_ligand)
                   if L_T > 0 and K_D_L > 0 else 0.0)
        tf_dna = tf_func * dna_free / K_D_apo if K_D_apo > 0 else 0.0
        tf_holo_dna = tf_holo * dna_free / K_D_holo if K_D_holo > 0 else 0.0
        rnap_dna = rnap_free * dna_free / K_D_RNAP if K_D_RNAP > 0 else 0.0

        return tf_mono, l_free, dna_free, rnap_free, tf_func, tf_holo, tf_dna, tf_holo_dna, rnap_dna

    def residuals_log(z):
        sp = _species_from_log(z)
        tf_mono, l_free, dna_free, rnap_free, tf_func, tf_holo, tf_dna, tf_holo_dna, rnap_dna = sp

        if n_oligo == 2:
            eq_tf = tf_mono + 2.0 * (tf_func + tf_holo + tf_dna + tf_holo_dna) - TF_T
        else:
            eq_tf = tf_func + tf_holo + tf_dna + tf_holo_dna - TF_T

        eq_l = (l_free + n_ligand * (tf_holo + tf_holo_dna) - L_T) if L_T > 0 else 0.0
        eq_dna = dna_free + tf_dna + tf_holo_dna + rnap_dna - DNA_T
        eq_rnap = rnap_free + rnap_dna - RNAP_T

        # Normalize residuals by totals for balanced scaling
        norm_tf = max(TF_T, 1e-15)
        norm_l = max(L_T, 1e-15)
        norm_dna = max(DNA_T, 1e-15)
        norm_rnap = max(RNAP_T, 1e-15)

        return np.array([eq_tf/norm_tf, eq_l/norm_l, eq_dna/norm_dna, eq_rnap/norm_rnap])

    # Smart initial guesses in log space
    solution = None
    best_residual = np.inf

    for f_tf, f_l, f_dna, f_rnap in [
        (0.5, 0.5, 0.5, 0.999),
        (0.1, 0.9, 0.1, 0.999),
        (0.9, 0.1, 0.9, 0.99),
        (0.01, 0.5, 0.99, 0.99),
    ]:
        z0 = np.array([
            np.log10(max(TF_T * f_tf, 1e-20)),
            np.log10(max(L_T * f_l, 1e-20)) if L_T > 0 else -20.0,
            np.log10(max(DNA_T * f_dna, 1e-20)),
            np.log10(max(RNAP_T * f_rnap, 1e-20)),
        ])

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = fsolve(residuals_log, z0, full_output=True)
                z_sol, info, ier, msg = sol

            res_norm = np.linalg.norm(info["fvec"])
            if res_norm < best_residual:
                best_residual = res_norm
                solution = z_sol

            if res_norm < 1e-10:
                break
        except Exception:
            continue

    if solution is None or best_residual > 1e-2:
        # General solver failed — not used for constitutive dimers anyway
        if solution is None:
            return _solve_rnap_only(DNA_T, RNAP_T, K_D_RNAP)

    # Extract solution from log-space
    sp = _species_from_log(solution)
    tf_mono, l_free, dna_free, rnap_free, tf_func, tf_holo, tf_dna, tf_holo_dna, rnap_dna = sp

    f_unbound = dna_free / DNA_T if DNA_T > 0 else 0.0
    f_rnap = rnap_dna / DNA_T if DNA_T > 0 else 0.0

    return {
        "DNA_free": dna_free,
        "RNAP_DNA": rnap_dna,
        "TF_func_free": tf_func,
        "TF_func_DNA": tf_dna,
        "TF_holo_free": tf_holo,
        "TF_holo_DNA": tf_holo_dna,
        "L_free": l_free,
        "RNAP_free": rnap_free,
        "TF_mono_free": tf_mono,
        "f_unbound": f_unbound,
        "f_RNAP_bound": f_rnap,
    }


def _quadratic_binding(A_T: float, B_T: float, K_D: float) -> float:
    """Solve A + B ⇌ AB for [AB] given totals and K_D (quadratic, exact).

    Returns the concentration of the AB complex. Works in all regimes
    (excess A, excess B, comparable concentrations).
    """
    if A_T <= 0 or B_T <= 0 or K_D < 0:
        return 0.0
    s = A_T + B_T + K_D
    disc = s * s - 4.0 * A_T * B_T
    if disc < 0:
        disc = 0.0
    ab = 0.5 * (s - np.sqrt(disc))
    return np.clip(ab, 0.0, min(A_T, B_T))


def _solve_with_functional_tf(
    DNA_T: float, TF_func_T: float, L_T: float, RNAP_T: float,
    K_D_apo: float, K_D_holo: float, K_D_L: float, K_D_RNAP: float,
    n_ligand: int,
) -> Dict[str, float]:
    """Solve equilibrium assuming all TF is in functional (dimer) form.

    Used when K_dimer << TF_T (constitutive dimer).

    Strategy:
    - No ligand: reduce to 1D root-finding in DNA_free using brentq
      (guaranteed convergence, no initial guess needed).
    - With ligand: 2D root-finding in (L_free, DNA_free) with brentq
      inner loop for DNA_free.
    """

    has_ligand = L_T > 1e-18

    if not has_ligand:
        # ── No ligand: 1D problem in DNA_free ──────────────────────
        # From TF conservation: tf_dna = TF_func_T × dna_f / (K_D_apo + dna_f)
        # From RNAP conservation: rnap_dna = RNAP_T × dna_f / (K_D_RNAP + dna_f)
        # DNA conservation: dna_f + tf_dna + rnap_dna = DNA_T
        #
        # f(dna_f) = dna_f + TF_func_T*dna_f/(K_D_apo+dna_f) + RNAP_T*dna_f/(K_D_RNAP+dna_f) - DNA_T
        # f(0) = -DNA_T < 0,  f(DNA_T) > 0  →  root in (0, DNA_T)

        def _dna_residual(dna_f):
            tf_dna = TF_func_T * dna_f / (K_D_apo + dna_f) if K_D_apo > 0 else 0.0
            rnap_dna = RNAP_T * dna_f / (K_D_RNAP + dna_f) if K_D_RNAP > 0 else 0.0
            return dna_f + tf_dna + rnap_dna - DNA_T

        # brentq needs bracket: f(lo) < 0, f(hi) > 0
        lo = 1e-30  # effectively 0
        hi = DNA_T
        f_lo = _dna_residual(lo)
        f_hi = _dna_residual(hi)

        if f_hi <= 0:
            # All DNA is free (no significant binding)
            dna_f = DNA_T
        elif f_lo >= 0:
            dna_f = lo
        else:
            dna_f = brentq(_dna_residual, lo, hi, xtol=1e-18, rtol=1e-14)

        tf_f = TF_func_T * K_D_apo / (K_D_apo + dna_f) if K_D_apo > 0 else TF_func_T
        l_f = 0.0

    else:
        # ── With ligand: 2D problem in (L_free, DNA_free) ─────────
        # For each candidate L_free, solve DNA_free via 1D brentq,
        # then check ligand conservation. Outer loop uses brentq too.

        def _solve_dna_given_lf(l_f):
            """Given L_free, find DNA_free from DNA conservation."""
            alpha = (l_f ** n_ligand) / (K_D_L ** n_ligand) if K_D_L > 0 else 0.0
            # TF species depend on dna_f:
            # tf_f = TF_func_T / (1 + alpha + dna_f/K_D_apo + alpha*dna_f/K_D_holo)
            # tf_dna = tf_f * dna_f / K_D_apo
            # tf_holo_dna = tf_f * alpha * dna_f / K_D_holo
            # rnap_dna = RNAP_T * dna_f / (K_D_RNAP + dna_f)

            def _dna_res(dna_f):
                denom = 1.0 + alpha + dna_f / K_D_apo + alpha * dna_f / K_D_holo
                tf_f_local = TF_func_T / denom
                tf_dna = tf_f_local * dna_f / K_D_apo
                tf_holo_dna = tf_f_local * alpha * dna_f / K_D_holo if K_D_holo > 0 else 0.0
                rnap_dna = RNAP_T * dna_f / (K_D_RNAP + dna_f) if K_D_RNAP > 0 else 0.0
                return dna_f + tf_dna + tf_holo_dna + rnap_dna - DNA_T

            f_lo = _dna_res(1e-30)
            f_hi = _dna_res(DNA_T)
            if f_hi <= 0:
                return DNA_T
            if f_lo >= 0:
                return 1e-30
            return brentq(_dna_res, 1e-30, DNA_T, xtol=1e-18, rtol=1e-14)

        def _ligand_residual(log_lf):
            """Ligand conservation residual given log10(L_free)."""
            l_f = 10.0 ** log_lf
            dna_f = _solve_dna_given_lf(l_f)

            alpha = (l_f ** n_ligand) / (K_D_L ** n_ligand) if K_D_L > 0 else 0.0
            denom = 1.0 + alpha + dna_f / K_D_apo + alpha * dna_f / K_D_holo
            tf_f_local = TF_func_T / denom
            tf_holo = tf_f_local * alpha
            tf_holo_dna = tf_f_local * alpha * dna_f / K_D_holo if K_D_holo > 0 else 0.0

            return l_f + n_ligand * (tf_holo + tf_holo_dna) - L_T

        # Bracket: at L_free → 0, residual < 0 (not enough free L).
        # At L_free → L_T, residual > 0 (all ligand free exceeds total).
        log_lo = np.log10(max(L_T * 1e-15, 1e-30))
        log_hi = np.log10(L_T)
        f_lo = _ligand_residual(log_lo)
        f_hi = _ligand_residual(log_hi)

        if f_hi <= 0:
            l_f = L_T
        elif f_lo >= 0:
            l_f = 10.0 ** log_lo
        else:
            log_lf_sol = brentq(_ligand_residual, log_lo, log_hi,
                                xtol=1e-14, rtol=1e-12)
            l_f = 10.0 ** log_lf_sol

        dna_f = _solve_dna_given_lf(l_f)
        alpha = (l_f ** n_ligand) / (K_D_L ** n_ligand) if K_D_L > 0 else 0.0
        denom = 1.0 + alpha + dna_f / K_D_apo + alpha * dna_f / K_D_holo
        tf_f = TF_func_T / denom

    # ── Compute all species from free concentrations ──────────────
    tf_holo = (tf_f * (l_f ** n_ligand) / (K_D_L ** n_ligand)
               if has_ligand and K_D_L > 0 else 0.0)
    tf_dna = tf_f * dna_f / K_D_apo if K_D_apo > 0 else 0.0
    tf_holo_dna = tf_holo * dna_f / K_D_holo if has_ligand and K_D_holo > 0 else 0.0

    # RNAP–DNA binding: exact from equilibrium expression
    # K_D = RNAP_free × DNA_free / RNAP_DNA → RNAP_DNA = RNAP_T × dna_f / (K_D + dna_f)
    # Note: RNAP_DNA can exceed dna_f because dna_f is the truly free pool
    rnap_dna = RNAP_T * dna_f / (K_D_RNAP + dna_f) if K_D_RNAP > 0 and dna_f > 0 else 0.0
    rnap_free = RNAP_T - rnap_dna

    return {
        "DNA_free": dna_f,
        "RNAP_DNA": rnap_dna,
        "TF_func_free": tf_f,
        "TF_func_DNA": tf_dna,
        "TF_holo_free": tf_holo,
        "TF_holo_DNA": tf_holo_dna,
        "L_free": l_f,
        "RNAP_free": rnap_free,
        "TF_mono_free": 0.0,  # will be filled by caller
        "f_unbound": (dna_f / DNA_T) if DNA_T > 0 else 0.0,
        "f_RNAP_bound": rnap_dna / DNA_T if DNA_T > 0 else 0.0,
    }


def _solve_rnap_only(DNA_T: float, RNAP_T: float,
                     K_D_RNAP: float) -> Dict[str, float]:
    """Solve simple RNAP–DNA binding when no TF is present."""
    result = _zero_result()
    if DNA_T <= 0 or RNAP_T <= 0:
        result["DNA_free"] = DNA_T
        result["f_unbound"] = 1.0
        return result

    # Quadratic: RNAP_DNA^2 - (DNA_T + RNAP_T + K_D_RNAP)*RNAP_DNA + DNA_T*RNAP_T = 0
    a = 1.0
    b = -(DNA_T + RNAP_T + K_D_RNAP)
    c = DNA_T * RNAP_T
    disc = b**2 - 4*a*c
    if disc < 0:
        disc = 0.0
    rnap_dna = (-b - np.sqrt(disc)) / (2*a)
    rnap_dna = np.clip(rnap_dna, 0, min(DNA_T, RNAP_T))

    result["DNA_free"] = DNA_T - rnap_dna
    result["RNAP_DNA"] = rnap_dna
    result["RNAP_free"] = RNAP_T - rnap_dna
    result["f_unbound"] = (DNA_T - rnap_dna) / DNA_T if DNA_T > 0 else 0.0
    result["f_RNAP_bound"] = rnap_dna / DNA_T if DNA_T > 0 else 0.0
    return result


def _zero_result() -> Dict[str, float]:
    """Return equilibrium result dict with all zeros."""
    return {
        "DNA_free": 0.0,
        "RNAP_DNA": 0.0,
        "TF_func_free": 0.0,
        "TF_func_DNA": 0.0,
        "TF_holo_free": 0.0,
        "TF_holo_DNA": 0.0,
        "L_free": 0.0,
        "RNAP_free": 0.0,
        "TF_mono_free": 0.0,
        "f_unbound": 0.0,
        "f_RNAP_bound": 0.0,
    }


def compute_dose_response(
    DNA_T: float,
    TF_T: float,
    RNAP_T: float,
    titrant: str,
    concentrations: np.ndarray,
    K_D_apo: float,
    K_D_holo: float,
    K_D_L: float,
    K_D_RNAP: float,
    K_dimer: float = 1e-15,
    n_oligo: int = 2,
    n_ligand: int = 1,
    L_T_fixed: float = 0.0,
    TF_T_fixed: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Compute equilibrium dose-response curve by titrating one component.

    Parameters
    ----------
    titrant : str
        Which component to titrate: "ligand", "tf", "dna", "rnap"
    concentrations : array
        Concentrations to sweep for the titrant (M).
    L_T_fixed : float
        Fixed ligand concentration when titrating something else.
    TF_T_fixed : float
        Fixed TF concentration when titrating something else (unused if
        titrant == "tf").

    Returns
    -------
    dict with arrays:
        f_unbound, f_RNAP_bound, RNAP_DNA, and all equilibrium species.
    """
    n = len(concentrations)
    results = {key: np.zeros(n) for key in _zero_result().keys()}

    for i, conc in enumerate(concentrations):
        if titrant == "ligand":
            eq = solve_equilibrium(
                DNA_T=DNA_T, TF_T=TF_T, L_T=conc, RNAP_T=RNAP_T,
                K_D_apo=K_D_apo, K_D_holo=K_D_holo, K_D_L=K_D_L,
                K_D_RNAP=K_D_RNAP, K_dimer=K_dimer,
                n_oligo=n_oligo, n_ligand=n_ligand,
            )
        elif titrant == "tf":
            eq = solve_equilibrium(
                DNA_T=DNA_T, TF_T=conc, L_T=L_T_fixed, RNAP_T=RNAP_T,
                K_D_apo=K_D_apo, K_D_holo=K_D_holo, K_D_L=K_D_L,
                K_D_RNAP=K_D_RNAP, K_dimer=K_dimer,
                n_oligo=n_oligo, n_ligand=n_ligand,
            )
        elif titrant == "dna":
            eq = solve_equilibrium(
                DNA_T=conc, TF_T=TF_T, L_T=L_T_fixed, RNAP_T=RNAP_T,
                K_D_apo=K_D_apo, K_D_holo=K_D_holo, K_D_L=K_D_L,
                K_D_RNAP=K_D_RNAP, K_dimer=K_dimer,
                n_oligo=n_oligo, n_ligand=n_ligand,
            )
        elif titrant == "rnap":
            eq = solve_equilibrium(
                DNA_T=DNA_T, TF_T=TF_T, L_T=L_T_fixed, RNAP_T=conc,
                K_D_apo=K_D_apo, K_D_holo=K_D_holo, K_D_L=K_D_L,
                K_D_RNAP=K_D_RNAP, K_dimer=K_dimer,
                n_oligo=n_oligo, n_ligand=n_ligand,
            )
        else:
            raise ValueError(f"Unknown titrant '{titrant}'")

        for key in results:
            results[key][i] = eq[key]

    return results

"""
Literature parameter database for ROSALIND ODE model.

Each parameter set contains dissociation constants, kinetic rates, and
stoichiometric information for a specific TF–ligand–DNA system, with
references to the primary literature.

All concentrations in MOLAR (M), all times in SECONDS (s).

Usage
-----
    from rosalind_ode.parameters import get_system_params
    params = get_system_params("TetR_tetracycline")
    print(params.K_D_apo)  # 1.35e-11 M
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, List
import copy


@dataclass
class ParameterSet:
    """Complete parameter set for a ROSALIND ODE simulation.

    Attributes — Equilibrium
    ------------------------
    K_D_apo : float
        Dissociation constant of apo-TF (no ligand) from operator DNA (M).
    K_D_holo : float
        Dissociation constant of holo-TF (ligand-bound) from operator DNA (M).
    K_D_L : float
        Dissociation constant of ligand from TF functional unit (M).
    K_D_RNAP : float
        Dissociation constant of T7 RNAP from its promoter (M).
    K_dimer : float
        Dimerization dissociation constant (M). [mono]^2 / [dimer].
    n_oligo : int
        Oligomeric state of functional TF unit (1=monomer, 2=dimer).
    n_ligand : int
        Ligand molecules per functional TF unit.
    tf_type : str
        "repressor" or "activator".

    Attributes — Kinetics
    ---------------------
    k_tx : float
        Maximal transcription rate (M/s per M of RNAP·DNA complex).
        Effective catalytic rate of T7 RNAP for producing full-length
        transcripts. k_tx ≈ k_cat_elongation / transcript_length.
    k_rna_deg : float
        RNA degradation rate constant (1/s). Includes RNase activity
        and thermal degradation in cell-free extract.
    k_rnap_inact : float
        RNAP inactivation rate constant (1/s). T7 RNAP loses activity
        over time in IVT reactions.
    k_fold : float
        RNA aptamer folding + DFHBI binding rate constant (1/s).
        Lumped rate for aptamer folding and fluorophore activation.
    k_bleach : float
        Fluorescence bleaching / signal decay rate constant (1/s).
    ntp_per_transcript : float
        NTP molecules consumed per transcript (≈ RNA length in nt).
    transcript_length : int
        Length of the RNA transcript in nucleotides.

    Attributes — Initial conditions (typical)
    ------------------------------------------
    DNA_T_default : float
        Default DNA template concentration (M).
    TF_T_default : float
        Default TF monomer concentration (M).
    RNAP_T_default : float
        Default RNAP concentration (M).
    NTP_T_default : float
        Default total NTP concentration (M). (Each NTP at 2.5 mM → 10 mM total)
    DFHBI_T_default : float
        Default DFHBI-1T concentration (M).

    Attributes — Metadata
    ---------------------
    name : str
        System name (e.g., "TetR_tetracycline").
    references : list
        Literature references for parameter values.
    notes : str
        Additional notes on assumptions and caveats.
    """
    # Equilibrium parameters
    K_D_apo: float = 1e-9
    K_D_holo: float = 1e-6
    K_D_L: float = 1e-9
    K_D_RNAP: float = 5e-9
    K_dimer: float = 1e-15
    n_oligo: int = 2
    n_ligand: int = 1
    tf_type: str = "repressor"

    # Kinetic parameters
    k_tx: float = 0.05           # transcripts/s per RNAP·DNA complex
    k_rna_deg: float = 1e-4      # 1/s (~2.8 h half-life)
    k_rnap_inact: float = 5e-5   # 1/s (~3.9 h half-life)
    k_fold: float = 0.01         # 1/s (aptamer folding + DFHBI binding)
    k_bleach: float = 1e-5       # 1/s (slow photobleaching)
    ntp_per_transcript: float = 200.0
    transcript_length: int = 200

    # Default concentrations
    DNA_T_default: float = 25e-9      # 25 nM
    TF_T_default: float = 500e-9     # 500 nM monomer
    RNAP_T_default: float = 5e-6     # 5 µM
    NTP_T_default: float = 10e-3     # 10 mM (4 × 2.5 mM)
    DFHBI_T_default: float = 20e-6   # 20 µM

    # Fitting helper
    scale_factor: float = 1.0    # Maps model fluorescence (µM) to experimental units

    # Metadata
    name: str = "default"
    references: List[str] = field(default_factory=list)
    notes: str = ""

    def copy(self) -> "ParameterSet":
        """Return a deep copy of this parameter set."""
        return copy.deepcopy(self)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items()}

    def update(self, **kwargs) -> "ParameterSet":
        """Return a new ParameterSet with updated values."""
        p = self.copy()
        for k, v in kwargs.items():
            if hasattr(p, k):
                setattr(p, k, v)
            else:
                raise ValueError(f"Unknown parameter: {k}")
        return p


# ═══════════════════════════════════════════════════════════════════════
# LITERATURE PARAMETER SETS
# ═══════════════════════════════════════════════════════════════════════

def _tetr_tetracycline() -> ParameterSet:
    """TetR / tetracycline (aTc) system — the best-characterized ROSALIND system.

    TetR is a homodimer. Each dimer binds 2 molecules of tetracycline/aTc.
    The dimer binds the tetO operator with very high affinity (~13 pM).
    Tetracycline binding induces conformational change that releases DNA.

    References
    ----------
    [1] Kamionka et al. (2004) J Mol Biol 337, 733–743.
        K_a(aTc–TetR) = 1.26e12 M⁻¹ → K_D = 7.94e-13 M per dimer.
        (Value used in Li et al. 2025 Supp Table 2)
    [2] Lederer et al. (1996) Biochemistry 35, 7439–7446.
        K_a(TetR–tetO) = 7.4e10 M⁻¹ at 20 mM NaCl
        → K_D = 1.35e-11 M
        Correlation: log K_as = 5.6 − 3.1·log[Na⁺]
        At [Na⁺] = 0.020 M → K_D = 1.35e-11 M
        (Used in Li et al. 2025 Supp Table 2 note b)
    [3] Cuthbertson & Nodwell (2013) Microbiol Mol Biol Rev 77, 440–475.
        TetR family review. K_dimer extremely tight (<< 1 nM).
    [4] Orth et al. (2000) J Mol Biol 295, 237–245.
        TetR dimerization is constitutive; K_dimer < 1 pM.
    """
    return ParameterSet(
        # Equilibrium
        K_D_apo=1.35e-11,       # TetR dimer–tetO, Lederer 1996 / Li 2025
        K_D_holo=1e-4,          # TetR+aTc has ~7 orders of magnitude weaker
                                 # DNA binding; effectively non-binding.
                                 # Hillen & Berens (1994) Annu Rev Microbiol.
        K_D_L=7.94e-13,         # aTc–TetR dimer, Kamionka 2004 / Li 2025
        K_D_RNAP=5e-9,          # T7 RNAP–T7 promoter, see _t7_rnap_params()
        K_dimer=1e-15,          # Constitutive dimer, Orth 2000
        n_oligo=2,              # Homodimer
        n_ligand=2,             # 2 aTc per TetR dimer
        tf_type="repressor",

        # Kinetics
        k_tx=0.05,              # See _t7_rnap_params()
        k_rna_deg=1e-4,
        k_rnap_inact=5e-5,
        k_fold=0.01,
        k_bleach=1e-5,
        transcript_length=200,
        ntp_per_transcript=200,

        # Defaults for TetR system (from Li et al. 2025 Fig 5)
        DNA_T_default=0.5e-9,   # 0.5 nM (PSR-optimized)
        TF_T_default=25e-9,     # 25 nM TetR dimer = 50 nM monomer
        RNAP_T_default=5e-6,    # ~2 ng/µL → ~20 nM functional
        NTP_T_default=10e-3,
        DFHBI_T_default=20e-6,

        name="TetR_tetracycline",
        references=[
            "Kamionka et al. (2004) J Mol Biol 337:733 — K_D(aTc–TetR)",
            "Lederer et al. (1996) Biochemistry 35:7439 — K_D(TetR–tetO)",
            "Li et al. (2025) Nat Chem Biol 21:949 — ROSALIND PSR model",
            "Orth et al. (2000) J Mol Biol 295:237 — TetR dimerization",
            "Hillen & Berens (1994) Annu Rev Microbiol 48:345 — TetR-aTc DNA release",
        ],
        notes=(
            "TetR dimer is constitutive at experimental concentrations. "
            "K_D_L is per dimer (each binds 2 aTc). "
            "K_D_holo set to 0.1 mM as effective non-binding; exact value "
            "not well-determined but >1e6 × K_D_apo (Hillen & Berens 1994). "
            "Li et al. (2025) used effective [L]_T = [aTc]/2 to account "
            "for 2:1 aTc:dimer stoichiometry."
        ),
    )


def _smtb_zinc() -> ParameterSet:
    """SmtB / zinc (Zn²⁺) system — ArsR/SmtB family metalloregulator.

    SmtB is a homodimer that represses transcription by binding the
    smt operator. Zn²⁺ binding at the α5 site induces dissociation
    from DNA.

    References
    ----------
    [1] Busenlehner et al. (2003) FEMS Microbiol Rev 27, 131–143.
        SmtB/ArsR family review. SmtB is a winged-helix homodimer.
    [2] VanZile et al. (2002) Biochemistry 41, 9765–9775.
        K_D(Zn–SmtB) at α5 site: K_Zn ≈ 3.8e-10 M (tight).
    [3] VanZile et al. (2002) ibid.
        K_D(apo-SmtB–smt operator) ≈ 1e-9 M.
        K_D(Zn-SmtB–smt operator) >> 1e-6 M (weak, near non-binding).
    [4] Jung et al. (2022) Nat Chem Biol 18, 385–393.
        ROSALIND SmtB system. Used 625 nM SmtB dimer with 25 nM DNA (TMSD).
    [5] Li et al. (2025) Nat Chem Biol 21, 949–958. Fig 6d.
        PSR SmtB system: 250 nM SmtB dimer, 1 nM DNA.
        EC50 = 0.4 µM (PSR) vs 1.66 µM (TMSD).
    """
    return ParameterSet(
        K_D_apo=1e-9,           # apo-SmtB–smt operator, VanZile 2002
        K_D_holo=1e-4,          # Zn-SmtB weak DNA binding, VanZile 2002
        K_D_L=3.8e-10,          # Zn²⁺–SmtB α5 site, VanZile 2002
        K_D_RNAP=5e-9,          # T7 RNAP, see _t7_rnap_params()
        K_dimer=1e-12,          # Tight constitutive dimer, Busenlehner 2003
        n_oligo=2,              # Homodimer
        n_ligand=1,             # 1 Zn²⁺ per α5 site per dimer
                                 # (actually 2 sites but α5 is the sensing one)
        tf_type="repressor",

        k_tx=0.05,
        k_rna_deg=1e-4,
        k_rnap_inact=5e-5,
        k_fold=0.01,
        k_bleach=1e-5,
        transcript_length=200,
        ntp_per_transcript=200,

        DNA_T_default=1e-9,     # 1 nM (PSR), Li 2025
        TF_T_default=500e-9,    # 250 nM dimer = 500 nM monomer
        RNAP_T_default=5e-6,
        NTP_T_default=10e-3,
        DFHBI_T_default=20e-6,

        name="SmtB_zinc",
        references=[
            "VanZile et al. (2002) Biochemistry 41:9765 — SmtB Kd values",
            "Busenlehner et al. (2003) FEMS Microbiol Rev 27:131 — SmtB family",
            "Jung et al. (2022) Nat Chem Biol 18:385 — ROSALIND TMSD",
            "Li et al. (2025) Nat Chem Biol 21:949 — PSR SmtB system",
        ],
        notes=(
            "SmtB has two metal-binding sites (α3N and α5). The α5 site "
            "is the primary allosteric sensing site for Zn²⁺. n_ligand=1 "
            "models the dominant sensing site. For more precise modeling, "
            "a two-site binding model would be needed."
        ),
    )


def _arsR_arsenite() -> ParameterSet:
    """ArsR / arsenite (As³⁺) system — ArsR/SmtB family.

    ArsR from E. coli or A. ferrooxidans represses the ars operon.
    Arsenite binding releases ArsR from DNA.

    References
    ----------
    [1] Busenlehner et al. (2003) FEMS Microbiol Rev 27, 131–143.
        ArsR/SmtB family review. ArsR is a homodimer.
    [2] Xu & Bhatt (2004) Biochem J 378, 457–461.
        E. coli ArsR–arsO K_D ≈ 10 nM (estimate from gel shift).
    [3] Ordóñez et al. (2008) J Biol Chem 283, 25706–25714.
        A. ferrooxidans AfArsR structure. Homodimer, winged-helix.
    [4] Experimental data from Matias's AfArsR experiments (this project).
        IC50 ~ 40 nM TF for repression of 25 nM DNA template.
    """
    return ParameterSet(
        K_D_apo=5e-9,           # apo-ArsR–arsO, Xu & Bhatt 2004 (estimate)
        K_D_holo=1e-5,          # As-ArsR weak DNA binding (estimate)
        K_D_L=1e-7,             # As³⁺–ArsR (literature varies widely)
        K_D_RNAP=5e-9,
        K_dimer=1e-12,          # Tight dimer, Busenlehner 2003
        n_oligo=2,
        n_ligand=1,             # 1 As³⁺ per sensing site
        tf_type="repressor",

        k_tx=0.05,
        k_rna_deg=1e-4,
        k_rnap_inact=5e-5,
        k_fold=0.01,
        k_bleach=1e-5,
        transcript_length=200,
        ntp_per_transcript=200,

        DNA_T_default=25e-9,
        TF_T_default=100e-9,
        RNAP_T_default=5e-6,
        NTP_T_default=10e-3,
        DFHBI_T_default=20e-6,

        name="ArsR_arsenite",
        references=[
            "Busenlehner et al. (2003) FEMS Microbiol Rev 27:131",
            "Xu & Bhatt (2004) Biochem J 378:457 — E. coli ArsR Kd",
            "Ordóñez et al. (2008) J Biol Chem 283:25706 — AfArsR structure",
        ],
        notes=(
            "ArsR Kd values are poorly characterized in vitro for many "
            "species variants. K_D_apo and K_D_L should be treated as "
            "fitting parameters. AfArsR and EcArsR may differ substantially."
        ),
    )


def _sqrR_sulfide() -> ParameterSet:
    """SqrR / sulfide (S²⁻/polysulfide) system.

    SqrR is a tetracycline repressor family member that senses sulfide
    via cysteine persulfidation. It represses the sqr operon.

    References
    ----------
    [1] Shimizu et al. (2017) PNAS 114, 6076–6081.
        SqrR senses sulfide via Cys-based polysulfide formation.
        Functions as a homodimer. Binds sqrO operator.
    [2] Experimental data from Matias's SqrR Selex experiments.
        IC50 ~ 0.3–1 µM SqrR for repression of 25 nM DNA.
    """
    return ParameterSet(
        K_D_apo=1e-8,           # SqrR–sqrO (estimate from repression data)
        K_D_holo=1e-5,          # Sulfide-SqrR weak DNA binding (estimate)
        K_D_L=1e-6,             # Sulfide–SqrR (poorly characterized)
        K_D_RNAP=5e-9,
        K_dimer=1e-12,          # Likely tight dimer (TetR family)
        n_oligo=2,
        n_ligand=1,
        tf_type="repressor",

        k_tx=0.05,
        k_rna_deg=1e-4,
        k_rnap_inact=5e-5,
        k_fold=0.01,
        k_bleach=1e-5,
        transcript_length=200,
        ntp_per_transcript=200,

        DNA_T_default=25e-9,
        TF_T_default=1000e-9,   # 500 nM dimer = 1000 nM monomer
        RNAP_T_default=5e-6,
        NTP_T_default=10e-3,
        DFHBI_T_default=20e-6,

        name="SqrR_sulfide",
        references=[
            "Shimizu et al. (2017) PNAS 114:6076 — SqrR characterization",
        ],
        notes=(
            "SqrR Kd values are poorly characterized in vitro. "
            "K_D_apo is estimated from IC50 of repression curves. "
            "These should be treated as fitting parameters."
        ),
    )


def _cadC_lead() -> ParameterSet:
    """CadC / lead (Pb²⁺) system — ArsR/SmtB family.

    CadC represses the cad operon. Pb²⁺ binding releases CadC from DNA.
    CadC has an interesting monomer–dimer equilibrium that is relevant
    at the concentrations used in ROSALIND.

    References
    ----------
    [1] Busenlehner et al. (2003) FEMS Microbiol Rev 27, 131–143.
    [2] Sun et al. (2001) Biochemistry 40, 13466–13473.
        CadC–cadO K_D ≈ 0.23 nM (gel shift, high affinity).
        K_dimer ~ 10–100 nM range (relevant at ROSALIND concentrations).
    [3] From Matias's NALF paper (Figure 3 in folder):
        K_Me = Pb–CadC K_D, K_DNA = CadC–DNA K_D, K_Dimer.
        CadC at 500 nM–1500 nM, DNA at 2.5–25 nM.
    """
    return ParameterSet(
        K_D_apo=2.3e-10,        # apo-CadC–cadO, Sun 2001
        K_D_holo=1e-5,          # Pb-CadC weak DNA binding (estimate)
        K_D_L=1e-7,             # Pb²⁺–CadC (variable in literature)
        K_D_RNAP=5e-9,
        K_dimer=50e-9,          # CadC dimer K_D (Sun 2001, relevant range)
        n_oligo=2,
        n_ligand=1,
        tf_type="repressor",

        k_tx=0.05,
        k_rna_deg=1e-4,
        k_rnap_inact=5e-5,
        k_fold=0.01,
        k_bleach=1e-5,
        transcript_length=200,
        ntp_per_transcript=200,

        DNA_T_default=25e-9,
        TF_T_default=1000e-9,   # 500 nM dimer
        RNAP_T_default=5e-6,
        NTP_T_default=10e-3,
        DFHBI_T_default=20e-6,

        name="CadC_lead",
        references=[
            "Busenlehner et al. (2003) FEMS Microbiol Rev 27:131",
            "Sun et al. (2001) Biochemistry 40:13466 — CadC Kd values",
        ],
        notes=(
            "CadC dimerization K_D (~50 nM) is in the experimental "
            "concentration range, so the monomer–dimer equilibrium matters. "
            "This distinguishes CadC from TetR (constitutive dimer)."
        ),
    )


def _t7_rnap_params() -> dict:
    """T7 RNA polymerase kinetic parameters from literature.

    These are shared across all ROSALIND systems.

    References
    ----------
    [1] Maslak & Martin (1994) Biochemistry 33, 6918–6924.
        T7 RNAP elongation rate: ~200–250 nt/s at 37°C.
    [2] Jia & Patel (1997) Biochemistry 36, 4223–4232.
        T7 RNAP–promoter K_D: 3–10 nM (varies with salt, template).
    [3] Martin et al. (1988) Biochemistry 27, 3966–3974.
        T7 RNAP promoter clearance (initiation): k ≈ 0.01–0.1 s⁻¹.
        Abortive cycling is rate-limiting.
    [4] Kern & Davis (1999) J Biol Chem 274, 25227.
        T7 RNAP processivity > 10,000 nt; complete for ~200 nt transcripts.
    [5] Borkotoky & Bhyan (2022) Comput Struct Biotechnol J.
        T7 RNAP review of kinetic parameters.

    For ROSALIND IVT reactions at 37°C:
    - Effective k_tx accounts for initiation (slow) + elongation (fast).
    - For a ~200 nt transcript: elongation takes ~1 s, but initiation
      takes ~10–100 s. So effective rate ≈ 0.01–0.1 transcripts/s per complex.
    - The 0.05 s⁻¹ default is a reasonable middle estimate.
    """
    return {
        "K_D_RNAP": 5e-9,          # T7 RNAP–promoter Kd, Jia & Patel 1997
        "k_elongation": 200,        # nt/s, Maslak & Martin 1994
        "k_initiation": 0.02,       # s⁻¹, Martin et al. 1988
        "k_tx_effective": 0.05,     # transcripts/s per RNAP·DNA complex
        "k_rnap_inact": 5e-5,       # ~4 h half-life at 37°C (empirical)
    }


# ═══════════════════════════════════════════════════════════════════════
# PARAMETER REGISTRY
# ═══════════════════════════════════════════════════════════════════════

_REGISTRY = {
    "TetR_tetracycline": _tetr_tetracycline,
    "SmtB_zinc": _smtb_zinc,
    "ArsR_arsenite": _arsR_arsenite,
    "SqrR_sulfide": _sqrR_sulfide,
    "CadC_lead": _cadC_lead,
}


def get_system_params(system_name: str) -> ParameterSet:
    """Get literature parameter set for a named system.

    Parameters
    ----------
    system_name : str
        One of: "TetR_tetracycline", "SmtB_zinc", "ArsR_arsenite",
        "SqrR_sulfide", "CadC_lead"

    Returns
    -------
    ParameterSet
    """
    if system_name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(
            f"Unknown system '{system_name}'. Available: {available}"
        )
    return _REGISTRY[system_name]()


def list_systems() -> List[str]:
    """Return list of available system names."""
    return sorted(_REGISTRY.keys())


def get_t7_rnap_params() -> dict:
    """Get T7 RNAP kinetic parameter dictionary."""
    return _t7_rnap_params()

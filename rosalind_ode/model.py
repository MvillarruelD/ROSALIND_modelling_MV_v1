"""
ROSALINDModel — High-level interface combining equilibrium + kinetics.

This is the main class users interact with. It wraps the equilibrium solver
and ODE integrator into a clean API for simulation, dose-response, and
parameter exploration.

Usage
-----
    from rosalind_ode import ROSALINDModel, get_system_params

    params = get_system_params("TetR_tetracycline")
    model = ROSALINDModel(params)

    # Single kinetic trace
    result = model.simulate(L_T=1e-6)

    # Dose-response: titrate ligand
    dr = model.dose_response(
        titrant="ligand",
        concentrations=np.logspace(-9, -3, 50),
    )
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from .parameters import ParameterSet, get_system_params
from .equilibrium import solve_equilibrium, compute_dose_response as eq_dose_response
from .kinetics import simulate_kinetics, simulate_dose_response as kin_dose_response


class ROSALINDModel:
    """Hybrid equilibrium + kinetic model for ROSALIND biosensors.

    Parameters
    ----------
    params : ParameterSet or str
        Either a ParameterSet object or a system name string
        (e.g., "TetR_tetracycline").
    """

    def __init__(self, params):
        if isinstance(params, str):
            self.params = get_system_params(params)
        elif isinstance(params, ParameterSet):
            self.params = params.copy()
        else:
            raise TypeError(f"Expected ParameterSet or str, got {type(params)}")

    @property
    def name(self) -> str:
        return self.params.name

    # ── Equilibrium-only calculations ──────────────────────────────

    def equilibrium(
        self,
        DNA_T: float = None,
        TF_T: float = None,
        L_T: float = 0.0,
        RNAP_T: float = None,
    ) -> Dict[str, float]:
        """Compute binding equilibrium at given concentrations.

        Returns dict with all species concentrations and fractions.
        """
        p = self.params
        return solve_equilibrium(
            DNA_T=DNA_T if DNA_T is not None else p.DNA_T_default,
            TF_T=TF_T if TF_T is not None else p.TF_T_default,
            L_T=L_T,
            RNAP_T=RNAP_T if RNAP_T is not None else p.RNAP_T_default,
            K_D_apo=p.K_D_apo,
            K_D_holo=p.K_D_holo,
            K_D_L=p.K_D_L,
            K_D_RNAP=p.K_D_RNAP,
            K_dimer=p.K_dimer,
            n_oligo=p.n_oligo,
            n_ligand=p.n_ligand,
        )

    def equilibrium_dose_response(
        self,
        titrant: str,
        concentrations: np.ndarray,
        DNA_T: float = None,
        TF_T: float = None,
        L_T_fixed: float = 0.0,
        RNAP_T: float = None,
    ) -> Dict[str, np.ndarray]:
        """Compute equilibrium dose-response (no kinetics).

        Fast — useful for exploring parameter space before committing
        to full kinetic simulations.
        """
        p = self.params
        return eq_dose_response(
            DNA_T=DNA_T if DNA_T is not None else p.DNA_T_default,
            TF_T=TF_T if TF_T is not None else p.TF_T_default,
            RNAP_T=RNAP_T if RNAP_T is not None else p.RNAP_T_default,
            titrant=titrant,
            concentrations=concentrations,
            K_D_apo=p.K_D_apo,
            K_D_holo=p.K_D_holo,
            K_D_L=p.K_D_L,
            K_D_RNAP=p.K_D_RNAP,
            K_dimer=p.K_dimer,
            n_oligo=p.n_oligo,
            n_ligand=p.n_ligand,
            L_T_fixed=L_T_fixed,
        )

    # ── Full kinetic simulations ───────────────────────────────────

    def simulate(
        self,
        DNA_T: float = None,
        TF_T: float = None,
        L_T: float = 0.0,
        RNAP_T: float = None,
        NTP_T: float = None,
        DFHBI_T: float = None,
        t_end_min: float = 120.0,
        n_points: int = 500,
    ) -> Dict[str, np.ndarray]:
        """Run a single kinetic simulation.

        Parameters
        ----------
        t_end_min : float
            Simulation end time in minutes (default: 120 = 2 hours).
        n_points : int
            Number of output timepoints.

        Returns
        -------
        dict with time_s, time_min, RNA, NTP, RNAP, Fluor, Fluor_uM, etc.
        """
        t_end_s = t_end_min * 60.0
        t_eval = np.linspace(0, t_end_s, n_points)

        return simulate_kinetics(
            params=self.params,
            DNA_T=DNA_T,
            TF_T=TF_T,
            L_T=L_T,
            RNAP_T=RNAP_T,
            NTP_T=NTP_T,
            DFHBI_T=DFHBI_T,
            t_span=(0, t_end_s),
            t_eval=t_eval,
        )

    def dose_response(
        self,
        titrant: str,
        concentrations: np.ndarray,
        endpoint_min: float = 60.0,
        DNA_T: float = None,
        TF_T: float = None,
        L_T: float = 0.0,
        RNAP_T: float = None,
        NTP_T: float = None,
        DFHBI_T: float = None,
    ) -> Dict[str, np.ndarray]:
        """Simulate dose-response curve with full kinetics.

        Parameters
        ----------
        titrant : str
            "ligand", "tf", "dna", or "rnap"
        concentrations : array
            Concentrations in MOLAR.
        endpoint_min : float
            Endpoint time in minutes (default: 60).

        Returns
        -------
        dict with concentrations, Fluor_endpoint_uM, etc.
        """
        return kin_dose_response(
            params=self.params,
            titrant=titrant,
            concentrations=concentrations,
            endpoint_time_s=endpoint_min * 60.0,
            DNA_T=DNA_T,
            TF_T=TF_T,
            L_T=L_T,
            RNAP_T=RNAP_T,
            NTP_T=NTP_T,
            DFHBI_T=DFHBI_T,
        )

    # ── Multi-condition comparison ─────────────────────────────────

    def compare_conditions(
        self,
        conditions: List[Dict],
        t_end_min: float = 120.0,
        n_points: int = 500,
    ) -> List[Dict[str, np.ndarray]]:
        """Run kinetic simulations for multiple conditions.

        Parameters
        ----------
        conditions : list of dicts
            Each dict can contain: DNA_T, TF_T, L_T, RNAP_T, NTP_T,
            DFHBI_T, and a "label" key for identification.

        Returns
        -------
        list of result dicts (same as simulate()), with "label" added.
        """
        results = []
        for cond in conditions:
            label = cond.pop("label", f"condition_{len(results)}")
            result = self.simulate(t_end_min=t_end_min, n_points=n_points,
                                   **cond)
            result["label"] = label
            results.append(result)
        return results

    # ── Parameter sensitivity ──────────────────────────────────────

    def sensitivity_analysis(
        self,
        param_name: str,
        values: np.ndarray,
        L_T: float = 0.0,
        endpoint_min: float = 60.0,
        DNA_T: float = None,
        TF_T: float = None,
        RNAP_T: float = None,
    ) -> Dict[str, np.ndarray]:
        """Sweep a model parameter and compute endpoint fluorescence.

        Parameters
        ----------
        param_name : str
            Name of parameter in ParameterSet to vary.
        values : array
            Values to sweep.

        Returns
        -------
        dict with parameter values and endpoint fluorescence.
        """
        fluor_ep = np.zeros(len(values))
        original = getattr(self.params, param_name)

        for i, val in enumerate(values):
            setattr(self.params, param_name, val)
            result = self.simulate(
                DNA_T=DNA_T, TF_T=TF_T, L_T=L_T, RNAP_T=RNAP_T,
                t_end_min=endpoint_min,
            )
            # Find index closest to endpoint
            fluor_ep[i] = result["Fluor_uM"][-1]

        # Restore original value
        setattr(self.params, param_name, original)

        return {
            "param_name": param_name,
            "values": values,
            "Fluor_endpoint_uM": fluor_ep,
        }

    # ── Utility ────────────────────────────────────────────────────

    def summary(self) -> str:
        """Print a summary of the model configuration."""
        p = self.params
        lines = [
            f"ROSALIND ODE Model: {p.name}",
            f"  TF type: {p.tf_type} ({'dimer' if p.n_oligo == 2 else 'monomer'})",
            f"  Equilibrium:",
            f"    K_D,apo  = {p.K_D_apo:.2e} M",
            f"    K_D,holo = {p.K_D_holo:.2e} M",
            f"    K_D,L    = {p.K_D_L:.2e} M",
            f"    K_D,RNAP = {p.K_D_RNAP:.2e} M",
            f"    K_dimer  = {p.K_dimer:.2e} M",
            f"    n_ligand = {p.n_ligand}",
            f"  Kinetics:",
            f"    k_tx       = {p.k_tx:.4f} s⁻¹",
            f"    k_rna_deg  = {p.k_rna_deg:.2e} s⁻¹",
            f"    k_RNAP_off = {p.k_rnap_inact:.2e} s⁻¹",
            f"    k_fold     = {p.k_fold:.4f} s⁻¹",
            f"  Defaults:",
            f"    [DNA]  = {p.DNA_T_default*1e9:.1f} nM",
            f"    [TF]   = {p.TF_T_default*1e9:.0f} nM monomer",
            f"    [RNAP] = {p.RNAP_T_default*1e6:.1f} µM",
            f"    [NTP]  = {p.NTP_T_default*1e3:.1f} mM",
        ]
        if p.references:
            lines.append(f"  References:")
            for ref in p.references:
                lines.append(f"    • {ref}")
        return "\n".join(lines)

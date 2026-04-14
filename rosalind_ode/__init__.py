"""
ROSALIND ODE — Mechanistic kinetic model for cell-free transcription factor biosensors.

A hybrid equilibrium + kinetic framework for modeling IVT reactions in the
ROSALIND platform. Fast binding events (TF–DNA, TF–ligand, TF dimerization,
RNAP–promoter) are solved algebraically at each timestep. Slow processes
(transcription, NTP consumption, RNAP inactivation, aptamer folding) are
integrated as ODEs.

Modules
-------
equilibrium : Multi-species binding equilibrium solver
kinetics    : ODE system for transcription and signal generation
model       : Combined hybrid model orchestrating equilibrium + kinetics
parameters  : Literature parameter database with references
fitting     : Data fitting tools (global + local optimization)
pipeline_hook : Integration with ivt_pipeline_v2

References
----------
Li, Lucci, Villarruel Dujovne et al. (2025) Nat Chem Biol 21, 949–958.
Jung et al. (2022) Nat Chem Biol 18, 385–393.
Mannan et al. (2017) ACS Synth Biol 6, 1851–1859.
"""

__version__ = "0.1.0"

from .model import ROSALINDModel
from .parameters import ParameterSet, get_system_params

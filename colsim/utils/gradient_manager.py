# gradient_manager.py
"""
gradient_manager.py
-------------------
High-level inlet boundary condition manager for 1D chromatography simulations.

This module defines GradientManager, which bridges the simulation configuration
(ChromatographySimulation) and the Numba-compiled scalar inlet kernel
(get_inlet_scalar_jit). It unpacks and pads the mobile-phase ion vectors once
at initialization so both the DAE/ODE solver (scalar time calls) and
post-processing/plotting routines (vectorized time-array calls) can query
column inlet concentrations c_inlet(t) cleanly and consistently.

Unit Conventions
----------------
- t                         : s
- flow_rate                 : mL/min
- CV_per_min                : CV/min
- gradient_vols, load_vol   : CV (Column Volumes)
- gradient_steps            : dimensionless Buffer B fraction (0.0 to 1.0)
- inlet_A, inlet_B          : ions in mol/L (M), proteins in mg/mL (padded 0.0)
- protein_load              : mg/mL
- protein_counter_ion_load  : mol/L (M)
- Returned inlet vectors    : ions in mol/L (M), proteins in mg/mL
"""

import numpy as np
from utils.get_inlet_scalar_jit import get_inlet_scalar_jit


class GradientManager:
    """
    Manages time-dependent column inlet concentrations for load, wash, and
    linear or step elution gradients.

    Extracts inlet chemistry, gradient schedules, and protein feed parameters
    from a prepared ChromatographySimulation instance once during setup, then
    delegates per-time evaluation to get_inlet_scalar_jit().

    Attributes
    ----------
    flow_rate : float
        Volumetric flow rate in mL/min.
    CV_per_min : float
        Volumetric flow rate in Column Volumes per minute (CV/min).
    gradient_vols : np.ndarray, shape (n_transitions,)
        Cumulative phase transition volumes in CV from t = 0.
    load_vol : float
        Duration of the protein load phase in CV.
    gradient_type : str
        Elution profile mode: "linear" or "step".
    protein_counter_ion_load : np.ndarray, shape (n_ions,)
        Counter-ion concentrations (M) added synchronously with the protein
        load pulse to preserve feed electroneutrality.
    gradient_steps : np.ndarray
        Target Buffer B fractions (0.0 to 1.0) for each elution step when
        gradient_type == "step"; otherwise a zero placeholder array matching
        gradient_vols for Numba signature compatibility.
    n_ions : int
        Number of ionic/buffer species at the start of the species vector.
    n_species : int
        Total number of tracked mobile-phase species (ions + proteins).
    protein_load : np.ndarray, shape (n_proteins,)
        Feed concentration of each protein species during loading (mg/mL).
    inlet_A : np.ndarray, shape (n_species,)
        Zero-padded species concentration vector for 100% Buffer A
        (equilibration / load / wash buffer). Ion slots [0:n_ions] are in M;
        protein slots [n_ions:] remain 0.0.
    inlet_B : np.ndarray, shape (n_species,)
        Zero-padded species concentration vector for 100% Buffer B
        (elution buffer). Ion slots [0:n_ions] are in M; protein slots
        [n_ions:] remain 0.0.
    """

    def __init__(self, sim):
        """
        Initialize the gradient manager from a prepared simulation object.

        Unpacks all timing, gradient, protein feed, and Buffer A/B ion vectors
        once so repeated calls during DAE integration avoid dictionary lookups
        and repeated array padding.

        Parameters
        ----------
        sim : ChromatographySimulation
            Simulation instance after prepare_simulation() has populated
            derived attributes, specifically: flow_rate, CV_per_min,
            gradient_vols, load_volume, gradient_type,
            protein_counter_ion_load, n_ions, n_species, Cf, inlet_vectors,
            and (for step gradients) gradient_steps.
        """
        # --- 1. Store Timing/Flow Parameters ---
        self.flow_rate = sim.flow_rate
        self.CV_per_min = sim.CV_per_min
        self.gradient_vols = sim.gradient_vols
        self.load_vol = sim.load_volume
        self.gradient_type = sim.gradient_type
        self.protein_counter_ion_load = sim.protein_counter_ion_load

        # Initialize gradient_steps as a dummy array so get_inlet_scalar_jit always
        # receives a valid NumPy array in linear mode (required by Numba typing)
        self.gradient_steps = np.zeros_like(self.gradient_vols)

        if self.gradient_type == "step":
            self.gradient_steps = sim.gradient_steps

        # --- 2. Store Species Info ---
        self.n_ions = sim.n_ions
        self.n_species = sim.n_species
        self.protein_load = sim.Cf

        # --- 3. Pad Inlets to Match n_species ---
        # Protein slots [n_ions:] stay 0.0 here; protein load is added dynamically in get_inlet_scalar_jit
        self.inlet_A = np.zeros(self.n_species)
        self.inlet_B = np.zeros(self.n_species)

        # Safely extract the two main pumps from our dynamic dictionary
        inlet_keys = list(sim.inlet_vectors.keys())

        # If explicitly named A and B, use those. Otherwise, default to the first two defined phases.
        if "A" in sim.inlet_vectors and "B" in sim.inlet_vectors:
            self.inlet_A[:self.n_ions] = sim.inlet_vectors["A"]
            self.inlet_B[:self.n_ions] = sim.inlet_vectors["B"]
        else:
            self.inlet_A[:self.n_ions] = sim.inlet_vectors[inlet_keys[0]]
            if len(inlet_keys) > 1:
                self.inlet_B[:self.n_ions] = sim.inlet_vectors[inlet_keys[1]]

    def get_inlet_at_time(self, t):
        """
        Evaluate column inlet concentrations at a single time or array of times.

        Wrapper around get_inlet_scalar_jit() that supports both scalar calls
        from the DAE/ODE solver and 1D array calls during post-processing
        (e.g., mass balance checks and inlet profile plotting).

        Parameters
        ----------
        t : float or array-like of float, shape (n_times,)
            Simulation time(s) in seconds (s).

        Returns
        -------
        inlet : np.ndarray
            Inlet species concentration vector(s) at z = 0, ordered as
            [ions (mol/L), proteins (mg/mL)]:
            - If t is a scalar: 1D array of shape (n_species,).
            - If t is 1D array-like: 2D array of shape (len(t), n_species).
        """
        is_step = (self.gradient_type == "step")

        # If the ODE solver passes a scalar
        if np.ndim(t) == 0:
            return get_inlet_scalar_jit(
                float(t), self.CV_per_min, self.gradient_vols, self.gradient_steps,
                self.inlet_A, self.inlet_B, self.n_ions, self.protein_load, self.protein_counter_ion_load, is_step
            )

        # If post-processing passes an array
        t_array = np.asarray(t)
        mixed_inlet = np.zeros((len(t_array), self.n_species))
        for i in range(len(t_array)):
            mixed_inlet[i] = get_inlet_scalar_jit(
                t_array[i], self.CV_per_min, self.gradient_vols, self.gradient_steps,
                self.inlet_A, self.inlet_B, self.n_ions, self.protein_load, self.protein_counter_ion_load, is_step
            )
        return mixed_inlet
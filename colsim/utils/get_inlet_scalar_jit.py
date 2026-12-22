# get_inlet_scalar_jit.py
"""
get_inlet_scalar_jit.py
-----------------------
Numba-accelerated column inlet boundary condition calculator for 1D
chromatography DAE/ODE integration.

This module provides get_inlet_scalar_jit(), which evaluates the full inlet
concentration vector (buffer/salt ions + protein feed + neutralizing protein
counter-ions) at a single scalar simulation time t.

Smoothing & Gradient Strategy
-----------------------------
Discontinuous valve switches (load start/stop and step-gradient jumps) create
stiff corners that slow down or stall implicit BDF/DAE solvers such as IDA.
To keep inlet transitions smooth and differentiable, step changes are modeled
with logistic sigmoid functions:

    S(V - V_switch) = 1 / (1 + exp(-k * (V - V_switch)))

where V is cumulative elapsed volume in Column Volumes (CV) and k = 100 (1/CV)
controls transition steepness (10% to 90% transition occurs over ~0.044 CV).

- Protein feed pulse : S(V - V_load_start) - S(V - V_wash_start)
- Linear gradient    : Piecewise-linear Buffer B ramp from 0.0 to 1.0 between
                       gradient_vols[2] and gradient_vols[3], clamped to [0, 1].
- Step gradient      : Cumulative sum of sigmoid jumps matching gradient_steps
                       at transition volumes gradient_vols[2 + i].

Unit Conventions
----------------
- t                         : s
- CV_per_min                : CV/min
- gradient_vols             : CV (cumulative volume from t = 0)
- gradient_steps            : dimensionless fraction (0.0 to 1.0 of Buffer B)
- inlet_A, inlet_B          : ions in mol/L (M), proteins in mg/mL
- protein_load              : mg/mL
- protein_counter_ion_load  : mol/L (M)
- Return value (load)       : ions in mol/L (M), proteins in mg/mL
"""

import numpy as np
from numba import njit


@njit(cache=True)
def get_inlet_scalar_jit(
    t, CV_per_min, gradient_vols, gradient_steps,
    inlet_A, inlet_B, n_ions, protein_load, protein_counter_ion_load, step_gradient
):
    """
    Calculate the column inlet species concentration vector at scalar time t.

    Numba-compiled inlet calculator optimized for scalar t, designed to run
    with minimal overhead inside an ODE/DAE solver residual loop.

    Parameters
    ----------
    t : float
        Current simulation time in seconds (s).
    CV_per_min : float
        Volumetric flow rate expressed in Column Volumes per minute (CV/min).
    gradient_vols : np.ndarray, shape (n_transitions,)
        Cumulative phase transition volumes in CV from t = 0:
        - gradient_vols[0] : Load start (end of equilibration)
        - gradient_vols[1] : Wash start (end of load)
        - gradient_vols[2] : Elution start (end of wash)
        - For linear gradients (step_gradient=False):
            gradient_vols[3] is the elution end / hold start volume.
        - For step gradients (step_gradient=True):
            gradient_vols[2 + i] is the start volume of step i for
            i = 0 .. len(gradient_steps) - 1.
    gradient_steps : np.ndarray, shape (n_steps,)
        Target Buffer B volume fractions (0.0 to 1.0) for each elution step
        when step_gradient is True. Ignored when step_gradient is False.
    inlet_A : np.ndarray, shape (n_species,)
        Full species concentration vector for 100% Buffer A (equilibration,
        load, and wash buffer). Indices [0:n_ions] are ion concentrations (M);
        indices [n_ions:] are protein slots (typically 0.0 mg/mL).
    inlet_B : np.ndarray, shape (n_species,)
        Full species concentration vector for 100% Buffer B (elution buffer),
        with the same species ordering and units as inlet_A.
    n_ions : int
        Number of ionic/buffer species at the start of the species vector
        (indices 0 .. n_ions - 1). Protein species occupy indices n_ions:.
    protein_load : np.ndarray, shape (n_proteins,)
        Feed concentration of each protein species during loading (mg/mL).
    protein_counter_ion_load : np.ndarray, shape (n_ions,)
        Additional counter-ion concentrations (M) required to preserve feed
        electroneutrality with charged proteins at their load concentrations.
        Applied synchronously with the protein load pulse.
    step_gradient : bool
        If False, applies a linear ramp from 0.0 to 1.0 Buffer B fraction
        between gradient_vols[2] and gradient_vols[3].
        If True, applies smoothed step transitions defined by gradient_steps.

    Returns
    -------
    load : np.ndarray, shape (n_species,)
        Total inlet concentration vector c_inlet(t) at z = 0, combining the
        A/B buffer blend, protein feed pulse, and protein counter-ions.
        Units: mol/L (M) for ions, mg/mL for proteins.

    Notes
    -----
    - Because the load pulse uses a logistic sigmoid centered at
      gradient_vols[0] with k = 100, equilibration volume should be >= 0.15 CV
      so that the protein load term starts near zero at t = 0 (at 0.0 CV,
      the sigmoid evaluates to 0.5).
    - @njit(cache=True) caches the compiled machine code on disk to avoid
      recompilation overhead on subsequent runs.
    """

    current_vol = CV_per_min * (t / 60.0)

    # Define constant for smoothing sigmoid (logistic) function
    # k = 60 seems to work well with proteins
    k = 100  # The steepness factor (1/CV). A higher k approaches a step function; a lower k provides a smoother transition (less stiff). Suggested values: 20 (gentle) - 200 (sharp).

    # 1. Calculate Protein Loading Component (Single, continuous function)
    # This turns on at gradient_vols[0] (load start) and off at gradient_vols[1] (wash start)
    protein_term = (
        1.0 / (1.0 + np.exp(-k * (current_vol - gradient_vols[0])))
        - 1.0 / (1.0 + np.exp(-k * (current_vol - gradient_vols[1])))
    )

    # 2. Determine Buffer B fraction (percent_B in [0.0, 1.0])
    # Using a continuous transition for Step Gradient if needed
    if not step_gradient:
        # Linear ramp between vols[2] (gradient start) and vols[3] (hold start)
        raw_val = (current_vol - gradient_vols[2]) / (gradient_vols[3] - gradient_vols[2])

        # Manual min/max clamping to [0.0, 1.0]
        if raw_val < 0.0:
            fraction_B = 0.0
        elif raw_val > 1.0:
            fraction_B = 1.0
        else:
            fraction_B = raw_val
    else:
        # Start with the baseline concentration (100% Buffer A)
        fraction_B = 0.0

        # Calculate smooth transition for every step
        for i in range(len(gradient_steps)):
            # Calculate the magnitude of the jump at this step
            step_val = gradient_steps[i]
            prev_val = gradient_steps[i - 1] if i > 0 else 0.0
            jump = step_val - prev_val

            # Add the contribution of this sigmoid jump
            fraction_B += jump * (1.0 / (1.0 + np.exp(-k * (current_vol - gradient_vols[i + 2]))))  # i + 2 because the step gradients start after the wash

    # 3. Combine everything into one single vector return
    # This removes the need for multiple if-else blocks that can break at boundaries
    load = ((1.0 - fraction_B) * inlet_A) + (fraction_B * inlet_B)
    load[n_ions:] += protein_load * protein_term
    # Add the exact neutralizing counter-ions to the ion slots, perfectly synchronized with the protein's arrival and departure!
    # protein_counter_ion_load holds the counter-ion concentrations (M) required to neutralize the protein at its load concentration.
    load[:n_ions] += protein_counter_ion_load * protein_term

    return load
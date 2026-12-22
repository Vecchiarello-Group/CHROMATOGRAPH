# dcdz_BFD.py
"""
dcdz_BFD.py
-----------
Numba-accelerated first-order Backward Finite Difference (BFD / upwind)
spatial discretization for axial convection in a 1D chromatography column.

This module provides dcdz(), which approximates the axial concentration
gradient d(cm)/dz for forward flow (v > 0):

    Inlet (i = 0):          (cm[0] - c_inlet) / delta_z
    Interior (i = 1..nax-1): (cm[i] - cm[i - 1]) / delta_z

Discretization Notes
--------------------
- Equivalent to a conservative first-order upwind Finite Volume flux balance
  across uniform axial cells of width delta_z with inlet concentration
  c_inlet entering cell i = 0.
- Monotone (non-oscillatory) and robust for sharp fronts, but first-order
  accurate, O(delta_z), with numerical dispersion D_num ~ 0.5 * v * delta_z.
  For sharper fronts on coarse axial grids, select "WENO5" in SOLVER_PARAMS.

Unit Conventions
----------------
- cm, c_inlet : ions in mol/L (M), proteins in mg/mL
- delta_z     : cm
- Return value: mol/(L*cm) for ions, mg/(mL*cm) for proteins
"""

import numpy as np
from numba import njit


@njit(cache=True)
def dcdz(cm, c_inlet, nax, delta_z, n_species):
    """
    Calculate the axial derivative of mobile-phase concentration (d(cm)/dz)
    using a first-order backward finite difference (upwind) scheme.

    Parameters
    ----------
    cm : np.ndarray, shape (nax, n_species)
        Bulk mobile-phase concentrations at each axial node for all tracked
        species. Units: mol/L (ions) or mg/mL (proteins).
    c_inlet : np.ndarray, shape (n_species,)
        Column inlet boundary concentrations at z = 0 for the current
        simulation time, ordered identically to the columns of cm.
        Units match cm.
    nax : int
        Number of axial discretization nodes along the column.
    delta_z : float
        Uniform axial grid spacing (delta_z = L / nax) in cm.
    n_species : int
        Total number of mobile-phase species (ions and proteins combined).

    Returns
    -------
    dcdz : np.ndarray, shape (nax, n_species)
        First-order backward finite difference approximation of d(cm)/dz at
        each axial node and species.
        Units: mol/(L*cm) for ions, mg/(mL*cm) for proteins.

    Notes
    -----
    - Assumes positive axial flow from node 0 (column inlet) toward
      node nax - 1 (column outlet).
    - @njit(cache=True) caches the compiled machine code on disk to avoid
      recompilation overhead on subsequent runs.
    """
    # Finite difference calculation
    dcdz = np.empty_like(cm)

    # Inlet boundary condition (upwind difference against feed concentration c_inlet)
    for j in range(n_species):
        dcdz[0, j] = (cm[0, j] - c_inlet[j]) / delta_z

    # Interior points (first-order backward difference along axial axis)
    for i in range(1, nax):
        for j in range(n_species):
            dcdz[i, j] = (cm[i, j] - cm[i - 1, j]) / delta_z

    return dcdz
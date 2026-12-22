# dcdz_WENO5.py
"""
dcdz_WENO5.py
-------------
Numba-accelerated 5th-order Weighted Essentially Non-Oscillatory (WENO5)
finite-volume discretization for axial convection in a 1D chromatography column.

This module provides dcdz_WENO5(), which computes the flux-conservative axial
concentration gradient d(cm)/dz for forward flow (v > 0) by reconstructing
upwind-biased cell interface concentrations c_int[0..nax]:

    dcdz[i] = (c_int[i + 1] - c_int[i]) / delta_z    for i = 0..nax - 1

Interface Reconstruction Strategy (No Ghost Cells Required)
-----------------------------------------------------------
For nax >= 3, interfaces i = 0..nax (where c_int[i] sits between cell i - 1
and cell i) are reconstructed as follows:

- i = 0 (inlet face)           : Exact inlet boundary condition, c_inlet.
- i = 1 (cell 0 / 1 face)      : 1st-order upwind (cm[0]).
- i = 2 and i = nax - 1        : 3rd-order WENO3 boundary fallback.
- i = 3 .. nax - 2 (interior)  : 5th-order WENO5 (Jiang & Shu, 1996) using
                                 3 upwind nodes and 2 downwind nodes.
- i = nax (outlet face)        : 1st-order upwind (cm[nax - 1]).

For extremely coarse grids (nax < 3), the entire column falls back directly
to 1st-order backward finite difference (upwind).

Unit Conventions
----------------
- cm, c_inlet : ions in mol/L (M), proteins in mg/mL
- delta_z     : cm
- Return value: mol/(L*cm) for ions, mg/(mL*cm) for proteins

References
----------
Jiang, G.-S., & Shu, C.-W. (1996). Efficient implementation of weighted ENO
schemes. Journal of Computational Physics, 126(1), 202-228.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def dcdz_WENO5(cm, c_inlet, nax, delta_z):
    """
    Calculate the axial concentration derivative (d(cm)/dz) using a
    flux-conservative WENO5 scheme with automatic boundary fallbacks.

    Dynamically falls back to WENO3 near column boundaries, 1st-order upwind
    at the extreme inlet/outlet interfaces, and full 1st-order upwind for
    extremely coarse grids (nax < 3).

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
        Note: full interior WENO5 stencils activate when nax >= 5.
    delta_z : float
        Uniform axial grid spacing (delta_z = L / nax) in cm.

    Returns
    -------
    dcdz : np.ndarray, shape (nax, n_species)
        Flux-conservative approximation of d(cm)/dz at each axial node and
        species. Units: mol/(L*cm) for ions, mg/(mL*cm) for proteins.

    Notes
    -----
    - Assumes positive axial flow from node 0 (column inlet) toward
      node nax - 1 (column outlet).
    - Because every interior interface value c_int[i] is shared between
      adjacent cells i - 1 and i, spatial fluxes telescope exactly and
      preserve global mass conservation.
    - The smoothness floor epsilon = 1e-20 is intentionally much smaller than
      the textbook 1e-6 so that trace ion concentrations (e.g., H+ and OH-
      at ~1e-7 M) still receive proper nonlinear WENO weighting instead of
      being washed out by epsilon.
    - @njit(cache=True) caches the compiled machine code on disk to avoid
      recompilation overhead on subsequent runs.
    """
    n_species = cm.shape[1]
    dcdz = np.empty((nax, n_species))

    # =========================================================
    # FALLBACK: 1st-Order Upwind (Grid too small for WENO)
    # =========================================================
    if nax < 3:
        for j in range(n_species):
            for i in range(nax):
                if i == 0:
                    dcdz[i, j] = (cm[i, j] - c_inlet[j]) / delta_z  # Boundary Condition (Inlet)
                else:
                    dcdz[i, j] = (cm[i, j] - cm[i - 1, j]) / delta_z  # Interior Points
        return dcdz

    # =========================================================
    # PRIMARY SCHEME: WENO5 with WENO3 and BFD at Boundaries
    # =========================================================
    c_int = np.zeros((nax + 1, n_species))
    epsilon = 1e-20  # Small floor preserves WENO sensitivity for trace ions (e.g., H+/OH-)

    for j in range(n_species):
        # Note that the node indices in cm are [0:nax-1].

        # 1. Absolute inlet boundary
        c_int[0, j] = c_inlet[j]  # Left interface of the first node (inlet boundary condition)

        # 2. Calculate interface concentrations (C_{i-1/2}, between node i-1 and node i)
        for i in range(1, nax + 1):  # i is the interface index (nax+1 interfaces for nax nodes: [0:nax])

            # --- 1st-order upwind for first and last nodes (Extreme boundaries) ---
            if i == 1:
                c_int[i, j] = cm[0, j]  # Inlet boundary interface matches concentration of the first node
            elif i == nax:
                c_int[i, j] = cm[nax - 1, j]  # Outlet boundary interface matches concentration of the last node

            # --- WENO3 Boundary Fallback (For nodes too close to edges) ---
            elif i == 2 or i == nax - 1:
                v_m1 = cm[i - 2, j]  # Upstream
                v_0 = cm[i - 1, j]   # Current (immediately upstream of interface i)
                v_p1 = cm[i, j]      # Downstream

                # --- Candidate Polynomials ---
                p0 = 0.5 * v_0 + 0.5 * v_p1   # r = 0
                p1 = -0.5 * v_m1 + 1.5 * v_0  # r = 1

                # --- Smoothness Indicators (Beta) ---
                beta0 = (v_p1 - v_0) ** 2
                beta1 = (v_0 - v_m1) ** 2

                # --- Weights ---
                alpha0 = (2.0 / 3.0) / ((beta0 + epsilon) ** 2)
                alpha1 = (1.0 / 3.0) / ((beta1 + epsilon) ** 2)

                alpha_sum = alpha0 + alpha1 + 1e-30  # Add a tiny constant to avoid division by zero

                c_int[i, j] = (alpha0 * p0 + alpha1 * p1) / alpha_sum  # Final WENO3 interface concentration

            # --- Primary WENO5 (For interior nodes) ---
            else:
                # We have enough nodes to safely use WENO5 without ghosting.
                # We need 3 upwind nodes and 2 downwind nodes.

                # --- WENO5 Stencil Nodes ---
                v_m2 = cm[i - 3, j]  # Two nodes upstream
                v_m1 = cm[i - 2, j]  # One node upstream
                v_0 = cm[i - 1, j]   # Current node (immediately upstream of interface i)
                v_p1 = cm[i, j]      # One node downstream
                v_p2 = cm[i + 1, j]  # Two nodes downstream

                # --- Candidate Polynomials (Jiang & Shu, 1996; Matrix A, k=3) ---
                p0 = (1.0 / 3.0) * v_0 + (5.0 / 6.0) * v_p1 - (1.0 / 6.0) * v_p2    # Right-most stencil (r = 0)
                p1 = -(1.0 / 6.0) * v_m1 + (5.0 / 6.0) * v_0 + (1.0 / 3.0) * v_p1   # Center stencil (r = 1)
                p2 = (1.0 / 3.0) * v_m2 - (7.0 / 6.0) * v_m1 + (11.0 / 6.0) * v_0   # Left-most stencil (r = 2)

                # --- Smoothness Indicators (Beta) ---
                beta0 = (13.0 / 12.0) * (v_0 - 2.0 * v_p1 + v_p2) ** 2 + 0.25 * (3.0 * v_0 - 4.0 * v_p1 + v_p2) ** 2    # Right-most smoothness indicator
                beta1 = (13.0 / 12.0) * (v_m1 - 2.0 * v_0 + v_p1) ** 2 + 0.25 * (v_m1 - v_p1) ** 2                        # Center smoothness indicator
                beta2 = (13.0 / 12.0) * (v_m2 - 2.0 * v_m1 + v_0) ** 2 + 0.25 * (v_m2 - 4.0 * v_m1 + 3.0 * v_0) ** 2      # Left-most smoothness indicator

                # --- Weights ---
                alpha0 = 0.3 / ((beta0 + epsilon) ** 2)  # Right-most smoothness estimate
                alpha1 = 0.6 / ((beta1 + epsilon) ** 2)  # Center smoothness estimate
                alpha2 = 0.1 / ((beta2 + epsilon) ** 2)  # Left-most smoothness estimate

                alpha_sum = alpha0 + alpha1 + alpha2 + 1e-30  # Add a tiny constant to avoid division by zero

                c_int[i, j] = (alpha0 * p0 + alpha1 * p1 + alpha2 * p2) / alpha_sum  # Final WENO5 interface concentration

        # 3. Final Derivative calculation (conservative flux difference across each cell)
        for i in range(nax):
            dcdz[i, j] = (c_int[i + 1, j] - c_int[i, j]) / delta_z

    return dcdz
# d2cdr2.py
"""
d2cdr2.py
---------
Numba-accelerated Finite Volume Method (FVM) discretization of spherical
intraparticle pore diffusion for chromatography column simulations.

This module provides d2cdr2(), which evaluates the radial diffusive flux
divergence inside spherical porous resin beads at every axial grid point and
for every diffusing species:

    (dcp/dt)_diff = (De / r^2) * d/dr [ r^2 * (dcp/dr) ]

Discretization & Boundary Conditions
------------------------------------
The bead radius Rp is partitioned into nrad uniform concentric shells of
thickness delta_r = Rp / nrad, indexed from the bead center (i = 0) to the
outer surface (i = nrad - 1):

- Cell inner face      : r_in     = i * delta_r
- Cell center          : r_center = (i + 0.5) * delta_r
- Cell outer face      : r_out    = (i + 1) * delta_r
- Center BC (r = 0)    : Zero-flux spherical symmetry, dcp/dr = 0.
- Surface BC (r = Rp)  : Dirichlet boundary with zero external film
                         mass-transfer resistance, cp(Rp) = cm, evaluated
                         across the half-cell distance delta_r / 2 from
                         the outermost cell center.

Unit Conventions
----------------
- cp, cm       : ions in mol/L (M), proteins in mg/mL
- delta_r      : cm
- De_array     : cm^2/s
- Return value : mol/(L*s) for ions, mg/(mL*s) for proteins
"""

import numpy as np
from numba import njit

@njit(cache=True)
def d2cdr2(cp, cm, nax, nrad, n_species, delta_r, De_array):
    """
    Calculate radial pore diffusion using a flux-conservative Finite Volume
    Method, JIT-compiled with Numba for minimal overhead.

    Eliminates intermediate array allocations by computing local shell radii
    and face fluxes on-the-fly inside nested loops. Adjacent interior shells
    share identical face fluxes (r^2 * dcp/dr), ensuring telescoping flux
    conservation across the bead.

    Parameters
    ----------
    cp : np.ndarray, shape (nax, nrad, n_species)
        Intraparticle pore-phase concentrations ordered by
        (axial_node, radial_shell, species), where radial index 0 is the
        bead center and nrad - 1 is the outermost shell.
        Units: mol/L (ions) or mg/mL (proteins).
    cm : np.ndarray, shape (nax, n_species)
        Bulk mobile-phase concentrations at each axial node, applied directly
        as the bead surface boundary condition (zero film resistance).
        Units match cp.
    nax : int
        Number of axial discretization nodes along the column.
    nrad : int
        Number of uniform radial shells inside each spherical bead.
    n_species : int
        Number of diffusing species (ions and proteins combined).
    delta_r : float
        Radial shell width (delta_r = Rp / nrad) in cm.
    De_array : np.ndarray, shape (n_species,)
        Effective intraparticle pore diffusivity De for each species in cm^2/s.

    Returns
    -------
    dcp_dt_diffusion : np.ndarray, shape (nax, nrad, n_species)
        Radial diffusive rate of change (dcp/dt)_diff at every axial node,
        radial shell, and species.
        Units: mol/(L*s) for ions, mg/(mL*s) for proteins.

    Notes
    -----
    - Cell-volume weighting uses the midpoint approximation
      (r_center^2 * delta_r), which is exact in the limit delta_r -> 0,
      rather than the exact spherical shell volume
      (1/3) * (r_out^3 - r_in^3).
    - @njit(cache=True) caches the compiled machine code on disk so
      subsequent runs avoid Numba JIT compilation latency.
    """
    # 1. Allocate output array (all entries overwritten below)
    dcp_dt_diffusion = np.empty((nax, nrad, n_species))

    # Pre-compute reciprocal step widths to replace divisions with multiplications
    inv_dr = 1.0 / delta_r
    inv_half_dr = 2.0 / delta_r  # 1 / (delta_r / 2) for outermost half-cell to bead surface

    # 2. Triple Loop (Axial -> Species -> Radial)
    # Hoisting De_array[k] outside the radial loop avoids redundant lookups
    for j in range(nax):
        for k in range(n_species):
            De = De_array[k]

            for i in range(nrad):
                # Calculate local physical radii on-the-fly (zero allocation)
                r_in = i * delta_r
                r_out = (i + 1) * delta_r
                r_center = (i + 0.5) * delta_r

                # --- INNER FACE FLUX (r^2 * dC/dr at r_in) ---
                if i == 0:
                    flux_in = 0.0  # Spherical symmetry condition at the center (r=0)
                else:
                    dC_dr_in = (cp[j, i, k] - cp[j, i - 1, k]) * inv_dr
                    flux_in = (r_in ** 2) * dC_dr_in

                # --- OUTER FACE FLUX (r^2 * dC/dr at r_out) ---
                if i == nrad - 1:
                    # Boundary condition at bead surface (r=Rp), zero film resistance
                    dC_dr_out = (cm[j, k] - cp[j, i, k]) * inv_half_dr
                    flux_out = (r_out ** 2) * dC_dr_out
                else:
                    dC_dr_out = (cp[j, i + 1, k] - cp[j, i, k]) * inv_dr
                    flux_out = (r_out ** 2) * dC_dr_out

                # --- CONSERVATIVE MASS BALANCE ---
                flux_diff = flux_out - flux_in
                dcp_dt_diffusion[j, i, k] = De * flux_diff / ((r_center ** 2) * delta_r)

    return dcp_dt_diffusion
# hahn_pH.py
"""
hahn_pH.py
----------
Numba JIT-compiled pH-dependent Hahn (2025) competitive protein adsorption
isotherm for DAE chromatography simulations.

This module provides hahn_isotherm(), which computes the equilibrium
pore-liquid protein concentrations c* (in mg/mL) corresponding to a given
adsorbed-phase state q and local pore pH at a single spatial node.

Governing Equations
-------------------
1. Molar Phase Conversion:
       q_M,i = q_prot,i / MW_i

2. Multi-Component Competitive Site Balance:
       theta_occ   = sum_j (q_M,j / q_m,j)
       theta_avail = 1.0 - theta_occ
       avail_i     = max(q_m,i * theta_avail, 1e-10)

3. Explicit Liquid-Phase Equilibrium Target (Hahn et al., 2025, Eq. 26):
       c*_M,i = [ q_M,i * (1 + exp(-gamma_i * (pH - beta_i))) ]
                / [ K_m,i * (avail_i ** b_i) ]
   where the pH-modulated apparent affinity is
       K_app,i(pH) = K_m,i / (1 + exp(-gamma_i * (pH - beta_i))).

4. Mass-Basis Back-Conversion:
       c*_prot,i = c*_M,i * MW_i

Unit Conventions
----------------
- q_node_prot, c_star_prot : mg/mL (= g/L)
- MW_gmol                  : g/mol (Da)
- q_M, qm, avail_sites_i   : mol/L (M)
- pH, beta, b              : dimensionless
- gamma                    : 1 / pH unit
- Km                       : (L/mol)^b (consistent with molar q_M and c*_M)
"""

import numpy as np
from numba import njit


@njit(cache=True)
def hahn_isotherm(q_node_prot, pH, MW_gmol, qm, b, Km, gamma, beta):
    """
    Calculate the equilibrium pore-liquid protein concentrations (c*) at a
    single spatial node using the pH-dependent competitive Hahn isotherm.

    All protein species at the node are evaluated simultaneously with shared
    fractional binding-site competition.

    Parameters
    ----------
    q_node_prot : np.ndarray, shape (n_proteins,)
        Current adsorbed protein concentrations at the node in mg/mL particle
        volume.
    pH : float
        Local pore-liquid pH (activity-corrected pH when Davies is enabled,
        or concentration-based pH otherwise).
    MW_gmol : np.ndarray, shape (n_proteins,)
        Molecular weights of the protein species in g/mol (Da).
    qm : np.ndarray, shape (n_proteins,) or (1,)
        Maximum molar adsorption capacities of the resin for each protein in
        mol/L particle volume.
    b : np.ndarray, shape (n_proteins,) or (1,)
        Binding cooperativity / steric exponent parameter(s) for each protein
        (dimensionless).
    Km : np.ndarray, shape (n_proteins,) or (1,)
        Reference equilibrium affinity constant(s) in (L/mol)^b.
    gamma : np.ndarray, shape (n_proteins,) or (1,)
        pH-transition steepness parameter(s) in 1/pH units.
    beta : np.ndarray, shape (n_proteins,) or (1,)
        Midpoint transition pH parameter(s) for each protein (dimensionless).

    Returns
    -------
    c_star_prot : np.ndarray, shape (n_proteins,)
        Equilibrium liquid-phase protein concentrations (c*) in mg/mL pore
        volume.

    Notes
    -----
    - Compiled with `@njit(cache=True)` for direct invocation inside the
      parallel `prange` node loop in `ph_residuals.py`.
    - Exponent arguments are capped at `700.0` to avoid IEEE-754 `float64`
      overflow, and available binding sites are floored at `1e-10` mol/L to
      prevent zero/negative bases during fractional power evaluation (`** b`).
    """
    # --- 1. Molar Conversion ---
    # Physics MUST be done in Molar units (mol/L)
    q_M = q_node_prot / MW_gmol  # q_node_prot has shape (n_proteins,)
    n_prot = len(q_M)

    # --- 2. Total Site Capacity Balance ---
    # Broadcasts automatically whether qm has shape (n_proteins,) or (1,)
    site_occupancy = np.sum(q_M / qm)
    available_site_frac = 1.0 - site_occupancy

    # --- 3. Thermodynamic Expectation (Liquid-Phase Target) ---
    # Hahn 2025 Eq. 26: c* = q / [K * (qm - q)^b]
    # OR
    # c* = q * (1 + exp(-gamma * (pH - beta))) / [Km * (avail_sites)^b]
    c_star_prot_M = np.zeros_like(q_M)

    for i in range(n_prot):
        gamma_i = gamma[i if gamma.size > 1 else 0]
        beta_i = beta[i if beta.size > 1 else 0]
        qm_i = qm[i if qm.size > 1 else 0]
        Km_i = Km[i if Km.size > 1 else 0]
        b_i = b[i if b.size > 1 else 0]

        # Bound exp argument at 700.0 to prevent double-precision float64 overflow (e^700 < 1.7e308)
        exp_arg = min(-gamma_i * (pH - beta_i), 700.0)

        # Scalar available sites for protein i
        avail_sites_i = qm_i * available_site_frac

        # Scalar threshold check (valid in Python/Numba for multi-protein systems)
        if avail_sites_i < 1e-10:
            avail_sites_i = 1e-10

        # Denominator Km * (avail_sites)^b is strictly positive and non-zero
        denom = Km_i * (avail_sites_i ** b_i) + 1e-15
        c_star_prot_M[i] = (q_M[i] * (1.0 + np.exp(exp_arg))) / denom

    # Convert back to mass units (mg/mL) to match Cp units
    c_star_prot = c_star_prot_M * MW_gmol

    return c_star_prot
# colloidal_pH.py
"""
colloidal_pH.py
---------------
Numba JIT-compiled pH-dependent colloidal protein adsorption isotherm
(Bhoyar et al., 2024, J. Chromatogr. A) for DAE chromatography simulations.

This module provides colloidal_isotherm(), which computes the equilibrium
pore-liquid protein concentrations c* (in mg/mL) corresponding to a given
adsorbed-phase state q and hydronium ion concentration C_H at a single spatial
node using a 2D hexagonal-lattice colloidal interaction model.

Governing Equations
-------------------
1. Molar Phase Conversion:
       q_M,i     = q_prot,i / MW_i
       q_tot,m^3 = sum_j(max(q_M,j, 0.0)) * 1000.0

2. Empirical pH Dependence (Bhoyar et al., 2024, Eq. 8):
   Both the Henry's law affinity parameter K_i (dimensionless partition ratio)
   and the protein-protein electrostatic repulsion parameter B_pp,i
   (dimensionless) vary with hydronium concentration C_H = [H+] via:
       y(C_H) = c_1 * exp(c_2 * C_H) + c_3 * (C_H ** c_4)

3. Hexagonal Adsorbate Spacing & Interaction Potential (Bhoyar et al., 2024, Eq. 5):
   Center-to-center distance R (m) between neighboring adsorbed molecules on
   a 2D hexagonal lattice:
       R = sqrt( 2 * phi / (sqrt(3) * q_tot,m^3 * N_A) )
   Pairwise screened-electrostatic interaction factor beta:
       beta = -1.5 * (B_pp,i * a_i / R) * exp(-kappa_i * (R - 2 * a_i))
              * (3 + kappa_i * R)

4. Equilibrium Liquid-Phase Target & Back-Conversion:
       c*_M,i    = q_M,i / (K_i * exp(beta))
       c*_prot,i = c*_M,i * MW_i

Unit Conventions
----------------
- q_node_prot, c_star_prot : mg/mL (= g/L)
- MW_gmol                  : g/mol (Da)
- q_M                      : mol/L particle (M)
- q_tot_m3                 : mol/m^3 particle
- C_H                      : mol/L pore (M)
- a                        : m (protein hydrodynamic/effective radius)
- phi                      : m^2 / m^3 particle (= m^-1, specific surface area)
- kappa                    : m^-1 (inverse Debye screening length)
- K_i, B_pp,i              : dimensionless
"""

import numpy as np
from numba import njit


@njit(cache=True)
def colloidal_isotherm(q_node_prot, C_H, MW_gmol, a, phi, kappa, K_vec, B_vec):
    """
    Calculate the equilibrium pore-liquid protein concentrations (c*) at a
    single spatial node using the pH-dependent colloidal isotherm.

    Parameters
    ----------
    q_node_prot : np.ndarray, shape (n_proteins,)
        Current adsorbed protein concentrations at the node in mg/mL particle
        volume (= g/L particle).
    C_H : float
        Hydronium ion concentration [H+] in mol/L pore volume (M), passed as
        10**(log_comp[0]).
    MW_gmol : np.ndarray, shape (n_proteins,)
        Molecular weights of the protein species in g/mol (Da).
    a : np.ndarray, shape (n_proteins,) or (1,)
        Effective protein radius in meters (e.g., 4.5e-9 m).
    phi : float
        Specific resin surface area per unit particle volume in m^2/m^3
        (= m^-1, e.g., 1.6e8 m^-1).
    kappa : np.ndarray, shape (n_proteins,) or (1,)
        Inverse Debye screening length in m^-1 (e.g., 1.0 / 4.5e-9 m^-1).
    K_vec : np.ndarray, shape (4,), (1, 4), or (n_proteins, 4)
        Empirical fitting coefficients (c1, c2, c3, c4) governing the C_H
        dependence of the Henry's law affinity parameter K_i (Eq. 8).
    B_vec : np.ndarray, shape (4,), (1, 4), or (n_proteins, 4)
        Empirical fitting coefficients (c1, c2, c3, c4) governing the C_H
        dependence of the protein-protein interaction parameter B_pp,i (Eq. 8).

    Returns
    -------
    c_star_prot : np.ndarray, shape (n_proteins,)
        Equilibrium liquid-phase protein concentrations (c*) in mg/mL pore
        volume.

    Notes
    -----
    - Compiled with `@njit(cache=True)` for direct invocation inside the
      parallel `prange` node loop in `ph_residuals.py`.
    - Reverts analytically to the linear Henry's law limit (`c*_M = q_i / K_i`)
      when `q_i <= 1e-15` or `q_M_total <= 1e-15` to avoid dividing by zero
      in the hexagonal spacing calculation `R`.
    """
    # --- 1. Molar Conversion ---
    # Physics MUST be done in Molar units (mol/L)
    q_M = q_node_prot / MW_gmol                     # q_node_prot has shape (n_proteins,)
    N_A = 6.02214076e23                             # Avogadro's number (molecules/mol)

    # --- 2. Calculate K & B (function of pH) ---
    # Bhoyar 2024 J Chrom A Eqn 8
    # Assume pH dependence is of the form:
    # y(x) = c1 * exp(c2 * x) + c3 * x**c4

    # --- 3. Thermodynamic expectation (Liquid-Phase Target) ---
    # Bhoyar 2024 J Chrom A Eq. 5 c* = q / [K * exp(beta)] where beta = -3/2 * B_pp*a/R exp[(-kappa(R-2a)](3+kappa*R)

    # Total bound molarity for multi-protein surface crowding
    q_M_total = np.sum(np.maximum(q_M, 0.0))

    c_star_prot_M = np.zeros_like(q_M)

    # Calculate c* with domain protections
    for i in range(len(q_M)):
        q_i = q_M[i]

        # pH dependence of K and B (supports (4,), (1, 4), and (n_proteins, 4))
        if K_vec.ndim == 2:
            row_K = i if K_vec.shape[0] > 1 else 0
            K_i = K_vec[row_K, 0] * np.exp(K_vec[row_K, 1] * C_H) + K_vec[row_K, 2] * (C_H**K_vec[row_K, 3])
        else:
            K_i = K_vec[0] * np.exp(K_vec[1] * C_H) + K_vec[2] * (C_H**K_vec[3])

        if B_vec.ndim == 2:
            row_B = i if B_vec.shape[0] > 1 else 0
            B_pp_i = B_vec[row_B, 0] * np.exp(B_vec[row_B, 1] * C_H) + B_vec[row_B, 2] * (C_H**B_vec[row_B, 3])
        else:
            B_pp_i = B_vec[0] * np.exp(B_vec[1] * C_H) + B_vec[2] * (C_H**B_vec[3])

        a_i = a[i] if a.shape[0] > 1 else a[0]
        kappa_i = kappa[i] if kappa.shape[0] > 1 else kappa[0]

        # Henry's Law limit as q -> 0 or negative solver steps
        if q_i <= 1e-15 or q_M_total <= 1e-15:
            c_star_prot_M[i] = max(q_i, 0.0) / K_i
        else:
            # Convert mol/L to mol/m^3 (x1000) for SI unit consistency in R [m]
            q_tot_m3 = q_M_total * 1000.0

            # --- Calculate R (center-to-center distance between adjacent adsorbate molecules) ---
            R = np.sqrt(2.0 * phi / (np.sqrt(3.0) * q_tot_m3 * N_A))

            # Interaction energy factor beta (Eq. 5)
            beta = -1.5 * (B_pp_i * a_i / R) * np.exp(-kappa_i * (R - 2.0 * a_i)) * (3.0 + kappa_i * R)

            c_star_prot_M[i] = q_i / (K_i * np.exp(beta))

    # Convert back to mass units (mg/mL) to match Cp units
    c_star_prot = c_star_prot_M * MW_gmol

    return c_star_prot
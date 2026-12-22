# Langmuir_pH.py
import numpy as np
from numba import njit

@njit(cache=True)
def Langmuir_isotherm(q_node_prot, C_H, MW_gmol, K_vec, q_vec):
    """
    Calculates the liquid-phase equilibrium target concentration (c*) for a single spatial 
    node across one or more protein species using a pH-dependent multi-component Langmuir isotherm.

    Physics & Mathematical Formulation:
    -----------------------------------
    1. pH Dependence (Bhoyar et al., 2024, Eq. 8):
       Isotherm parameters K_L [L/mmol] and q_max [mmol/L resin] vary continuous with hydronium 
       ion concentration C_H = [H+] = 10^-pH via the empirical fitting form:
           y(C_H) = c1 * exp(c2 * C_H) + c3 * C_H^(c4)

    2. Multi-Component Competitive Binding (Eq. 4 extended):
       Site competition across N protein species is governed by total fractional site occupancy:
           site_occupancy = sum_{j=1}^N (q_M,j / q_max,j)
           available_site_frac = 1.0 - site_occupancy
       
       The equilibrium liquid-phase concentration c* for species i is calculated as:
           c*_M,i = q_M,i / (K_L,i * q_max,i * available_site_frac)

    3. Numerical Domain Safeguards (Implicit Solver Compatibility):
       To prevent NaN/inf errors during Newton-Raphson trial steps where solver predictors 
       may propose unphysical bound states (q_i <= 0 or site_occupancy >= 1.0):
       - If q_i <= 1e-15, c* analytically reverts to the linear Henry's Law limit: 
         c*_M,i = max(q_i, 0.0) / (K_L,i * q_max,i)
       - available_site_frac is clamped to a minimum floor of 1e-10.

    Parameters:
    -----------
    q_node_prot : 1D np.ndarray
        Bound protein concentration(s) at the current grid node [mg/mL resin or g/L resin].
        Shape: (n_proteins,)

    C_H : float
        Hydronium ion concentration [M or mol/L], calculated directly as 10^(-pH).

    MW_gmol : 1D np.ndarray or float
        Molecular weight of each protein species [g/mol or mg/mmol].
        Shape: (n_proteins,) or scalar if uniform.

    K_vec : 1D or 2D np.ndarray
        Fitting parameters (c1, c2, c3, c4) governing the pH-dependence of the Langmuir 
        affinity constant K_L.
        Shape: (4,) for single-component/shared params, or (n_proteins, 4) for per-species params.

    q_vec : 1D or 2D np.ndarray
        Fitting parameters (c1, c2, c3, c4) governing the pH-dependence of the maximum 
        binding capacity q_max.
        Shape: (4,) for single-component/shared params, or (n_proteins, 4) for per-species params.

    Returns:
    --------
    c_star_prot : 1D np.ndarray
        Equilibrium liquid-phase concentration for each protein species [mg/mL mobile phase].
        Shape: (n_proteins,)
    """

    # --- 1. Molar Conversion ---
    # Physics MUST be done in Molar units (mol/L)
    q_M = q_node_prot / MW_gmol                     # shape (n_proteins,)

    n_prot = len(q_M)
    K_L = np.zeros(n_prot)
    q_max = np.zeros(n_prot)

    # --- 2. Calculate K & q_max (function of pH) ---
    # Bhoyar 2024 J Chrom A Eqn 8
    # y(x) = c1 * exp(c2 * x) + c3 * x**c4
    C_H_safe = max(C_H, 1e-14)

    for i in range(n_prot):
        if K_vec.ndim == 2:
            row_K = i if K_vec.shape[0] > 1 else 0
            c1_K, c2_K, c3_K, c4_K = K_vec[row_K, 0], K_vec[row_K, 1], K_vec[row_K, 2], K_vec[row_K, 3]
        else:
            c1_K, c2_K, c3_K, c4_K = K_vec[0], K_vec[1], K_vec[2], K_vec[3]

        if q_vec.ndim == 2:
            row_q = i if q_vec.shape[0] > 1 else 0
            c1_q, c2_q, c3_q, c4_q = q_vec[row_q, 0], q_vec[row_q, 1], q_vec[row_q, 2], q_vec[row_q, 3]
        else:
            c1_q, c2_q, c3_q, c4_q = q_vec[0], q_vec[1], q_vec[2], q_vec[3]
            
        exp_K = np.exp(min(max(c2_K * C_H_safe, -100.0), 100.0))
        exp_q = np.exp(min(max(c2_q * C_H_safe, -100.0), 100.0))

        pow_K = C_H_safe**c4_K if abs(c3_K) > 1e-15 else 0.0
        pow_q = C_H_safe**c4_q if abs(c3_q) > 1e-15 else 0.0

        pow_K = min(pow_K, 1e12)
        pow_q = min(pow_q, 1e12)

        K_L[i] = max(c1_K * exp_K + c3_K * pow_K, 1e-12)
        q_max[i] = max(c1_q * exp_q + c3_q * pow_q, 1e-12) # pH dependence of q_max

    # --- 3. Total site capacity site balance ---
    # Sum fractional site occupancies across all protein species
    site_occupancy = np.sum(np.maximum(q_M, 0.0) / q_max)
    available_site_frac = 1.0 - site_occupancy
    
    # Prevent divide-by-zero or negative roots
    if available_site_frac < 1e-10:
        available_site_frac = 1e-10

    # --- 4. Thermodynamic expectation (Liquid-Phase Target) ---
    # Bhoyar 2024 Eq. 4: c* = q / [K_L * (qm - q)]
    c_star_prot_M = np.zeros_like(q_M)

    for i in range(n_prot):
        q_i = q_M[i]

        # Henry's Law limit as q -> 0 or negative solver steps
        c_star_prot_M[i] = max(q_i, 0.0) / (K_L[i] * q_max[i] * available_site_frac)
    
    # Convert back to mass units (mg/mL) to match Cp units
    c_star_prot = c_star_prot_M * MW_gmol

    return c_star_prot
# sma_pH.py
"""
sma_pH.py
---------
Numba JIT-compiled pH-dependent Steric Mass Action (SMA) protein adsorption
isotherm (Seelinger et al., 2022, J. Chromatogr. A) for DAE chromatography
simulations.

This module provides sma_ph_isotherm(), which computes the equilibrium
pore-liquid protein concentrations c* (in mg/mL) corresponding to a given
adsorbed-phase state q, salt counter-ion concentration, local pH, and ionic
strength activity correction at a single spatial node.

Governing Equations
-------------------
1. Molar Phase Conversion, Activity Correction & Resin Sign Convention:
       q_M,i = q_prot,i / MW_i
       gamma = 10 ** (-davies_term)
   For CEX, bound proteins are cationic (nu_eff = +nu, nu0_eff = +nu0) and
   Na+ (index 0) is the counter-ion. For AEX, bound proteins are anionic
   (nu_eff = -nu, nu0_eff = -nu0) and Cl- (index 1) is the counter-ion, so
   nu_eff > 0 represents the positive stoichiometric number of displaced
   counter-ions in both modes.

2. pH-Dependent Steric Shielding Factor (Seelinger et al., 2022, Eq. 15):
       sigma_i(pH) = Delta_G0s * pH * (nu0_eff,i - nu_eff,i) / ln(10)

3. Steric Mass Action Resin Site Balance:
       Lambda_avail = Lambda_current - sum_j ( (nu_eff,j + sigma_j) * q_M,j )

4. Equilibrium Liquid-Phase Target & Back-Conversion (Seelinger et al., 2022, Eq. 5):
       K_eq,i    = exp(nu_eff,i * Delta_G0s - Delta_G0i)
       c*_M,i    = q_M,i / [ K_eq,i * (Lambda_avail / (gamma * c_counterion)) ** nu_eff,i ]
       c*_prot,i = c*_M,i * MW_i

Unit Conventions
----------------
- q_node_prot, c_star_prot : mg/mL (= g/L)
- MW_gmol                  : g/mol (Da)
- q_M                      : mol/L particle (M)
- c_node_salt, c_counterion: mol/L pore (M)
- Lambda_current           : mol/L particle (= eq/L = meq/mL particle)
- nu, nu0, sigma           : dimensionless (characteristic charge / steric factor)
- Delta_G0i, Delta_G0s     : dimensionless (dimensionless free energy / RT)
- pH, davies_term, gamma   : dimensionless
"""

import numpy as np
from numba import njit


@njit(cache=True)
def sma_ph_isotherm(q_node_prot, c_node_salt, pH, davies_term, MW_gmol, nu, nu0, resin_type, Lambda_current, Delta_G0i, Delta_G0s):
    """
    Calculate the equilibrium pore-liquid protein concentrations (c*) at a
    single spatial node using the pH-dependent Steric Mass Action (SMA)
    isotherm (Seelinger et al., 2022).

    Parameters
    ----------
    q_node_prot : np.ndarray, shape (n_proteins,)
        Current adsorbed protein concentrations at the node in mg/mL particle
        volume (= g/L particle).
    c_node_salt : np.ndarray, shape (n_ions,)
        Pore-liquid salt and buffer total concentrations in mol/L (M), ordered
        with Na+ at index 0 and Cl- at index 1.
    pH : float
        Local pore-liquid pH.
    davies_term : float
        Monovalent (|z| = 1) log10 Davies activity shift term
        A * (sqrt(I) / (1 + sqrt(I)) - b * I), or 0.0 when activity
        corrections are disabled.
    MW_gmol : np.ndarray, shape (n_proteins,)
        Molecular weights of the protein species in g/mol (Da).
    nu : np.ndarray, shape (n_proteins,) or (1,)
        Signed protein net/characteristic charges at the current local pH
        (positive for CEX binding, negative for AEX binding; dimensionless).
    nu0 : np.ndarray, shape (n_proteins,) or (1,)
        Signed reference characteristic charges of each protein at the fully
        charged reference state (positive at pH = 0 for CEX; negative at
        pH = 14 for AEX; dimensionless).
    resin_type : str
        Ion-exchange resin mode: "CEX" (uses c_node_salt[0] as Na+ counter-ion
        and +nu/+nu0) or "AEX" (uses c_node_salt[1] as Cl- counter-ion and
        -nu/-nu0).
    Lambda_current : float
        Effective ionized resin ligand capacity in mol/L particle volume
        (= eq/L = meq/mL).
    Delta_G0i : np.ndarray, shape (n_proteins,) or (1,)
        Fitted dimensionless protein-resin interaction free-energy parameter(s)
        (Delta G0_i / RT).
    Delta_G0s : float
        Fitted dimensionless salt-resin interaction free-energy parameter
        (Delta G0_s / RT).

    Returns
    -------
    c_star_prot : np.ndarray, shape (n_proteins,)
        Equilibrium liquid-phase protein concentrations (c*) in mg/mL pore
        volume.

    Notes
    -----
    - Compiled with `@njit(cache=True)` for direct invocation inside the
      parallel `prange` node loop in `ph_residuals.py`.
    - Buffer co-ion/counter-ion displacement is currently neglected; only
      Na+ (index 0) or Cl- (index 1) is used as `c_counterion`.
    """
    # --- 0. Constants ---
    n_proteins = len(q_node_prot)
    gamma = 10**(-davies_term)  # Activity coefficient for z = 1 (Pabst 2007 J Chrom A) for ionic strength correction

    # --- 1. Molar Conversion ---
    # Physics MUST be done in Molar units (mol/L)
    q_M = q_node_prot / MW_gmol                     # q_node_prot has shape (n_proteins,)

    # Extract salt counter-ion and convert signed protein charges to positive
    # displaced counter-ion stoichiometries. Ignore buffer species adsorption for now.
    # TODO: Add buffer adsorption to SMA isotherm.
    if resin_type == "CEX":
        c_counterion = c_node_salt[0]
        nu_eff = nu
        nu0_eff = nu0
    elif resin_type == "AEX":
        c_counterion = c_node_salt[1]
        nu_eff = -nu
        nu0_eff = -nu0

    # --- 2. Calculate steric shielding parameter sigma (function of pH) ---
    # Seelinger eqn 15 (broadcasts automatically for (1,) or (n_proteins,))
    sigma = Delta_G0s * pH * (nu0_eff - nu_eff) / np.log(10)  # Steric shielding parameter as a function of pH

    # --- 3. Total site capacity site balance ---
    # Sum site occupancies across all protein species
    available_sites = float(Lambda_current - np.sum((nu_eff + sigma) * q_M))  # Available site capacity [meq/mL resin]

    # --- 4. Calculate equilibrium target concentration c* for each protein species ---
    c_star_prot_M = np.zeros(n_proteins, dtype=np.float64)

    for prot in range(n_proteins):
        if q_M[prot] <= 0.0:
            c_star_prot_M[prot] = 0.0
            continue

        nu_i = nu_eff[prot if nu_eff.size > 1 else 0]
        Delta_G0i_i = Delta_G0i[prot if Delta_G0i.size > 1 else 0]

        Keq = np.exp(nu_i * Delta_G0s - Delta_G0i_i)  # Equilibrium constant for protein-resin interactions

        # Seelinger et al. 2022 Equation 5
        denominator = float(Keq * ((available_sites / (gamma * c_counterion))**nu_i))

        c_star_prot_M[prot] = q_M[prot] / denominator

    # Convert back to mass units (mg/mL) to match Cp units
    c_star_prot = c_star_prot_M * MW_gmol

    return c_star_prot
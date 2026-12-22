# pH_residuals.py
"""
pH_residuals.py
---------------------
Numba-parallelized local chemical equilibrium and adsorption isotherm residual
kernel for 1D/pseudo-2D chromatography DAE simulations.

This module defines get_all_column_residuals_jit(), which evaluates the
algebraic chemical speciation residuals (log_comp_res), equilibrium adsorbed
ion concentrations (q_star), and equilibrium liquid-side protein concentrations
(cp_star) independently at every spatial node n = 0 .. (nax * nrad - 1).

Local Physics & Chemistry Solved at Each Node
---------------------------------------------
1. Optional Davies Activity Correction (Safeguarded Newton-Bisection):
   Calls solve_davies_newton() to solve for the local Davies activity term D
   with smooth ionic-strength saturation I_eff = I_max * tanh(I / I_max),
   applying consistent shifts to liquid species, water autoionization, buffer
   pKa values, and protein residue pKa values.
2. Stoichiometric Mass-Action Speciation:
   Reconstructs all liquid-phase species (H+, OH-, Na+, Cl-, buffer states)
   and resin-phase species (adsorbed counter-ions, protonated/deprotonated
   resin sites) from log_comp via log_species_base = log_k_base + log_comp @ S_T,
   with Davies shifts applied in place to liquid-phase entries.
3. Algebraic Residual Equations (log_comp_res, length n_components):
- Index 0                       : Liquid-phase electroneutrality
                                     (ions + titratable proteins = 0).
- Indices 1 .. n_ions           : Total node mole balance for Na+, Cl-,
                                     and each buffer species:
                                     Ep * c_liq_tot + q_res_tot - (Ep * cp + q) = 0.
- Indices n_ions+1 .. n_comp-2  : Total capacity balance for each resin
                                     binding site type (accounting for protein
                                     site displacement when using SMA-pH).
- Index n_components - 1        : Resin-phase electroneutrality (determines
                                     the Donnan partitioning ratio).
4. Equilibrium Ion & Protein Interfaces:
- q_star  : Equilibrium adsorbed ion/buffer totals (mol/L particle).
  - cp_star : Equilibrium pore-phase protein concentrations (mg/mL) from the
               selected isotherm model (Langmuir-pH, Hahn-pH, Colloidal-pH,
               Briskot-pH, SMA-pH, or SMA).

Unit Conventions
----------------
- cp_matrix, cp_star : ions in mol/L pore, proteins in mg/mL pore
- q_matrix, q_star   : ions in mol/L particle, proteins in mg/mL particle
- Lambda             : mol/L particle volume
- MW_gmol            : g/mol (Da)
- T_temp             : K
- a_radius           : m
- Gamma_res          : mol/m^2
- A_si               : m^2/mol
"""

import numpy as np
from numba import njit, prange
from utils.ph_res_solve_davies import solve_davies_newton
from utils.Isotherms.hahn_pH import hahn_isotherm
from utils.Isotherms.Langmuir_pH import Langmuir_isotherm
from utils.Isotherms.colloidal_pH import colloidal_isotherm
from utils.Isotherms.colloidal_Briskot import Briskot_colloidal_isotherm
from utils.Isotherms.sma_pH import sma_ph_isotherm
from utils.Isotherms.sma import sma_isotherm

@njit(cache=True, parallel=True)
def get_all_column_residuals_jit(
    log_comp_matrix,        # Shape: (num_nodes, n_components) -> Current guesses from IDA
    Ep,
    q_matrix,               # Shape: (num_nodes, n_ions + num_proteins) -> Na, Cl, Buffers, Proteins
    cp_matrix,              # Shape: (num_nodes, n_ions + num_proteins) -> Na, Cl, Buffers, Proteins
    log_k_base,             # Shape: (num_species,) -> Uncorrected baseline logK
    S_liq, S_res, S_T, z_liq, z_res,
    acidic_pkas_base, basic_pkas_base,  # 2D Arrays: (num_proteins, max_pkas)
    idx_liq_end, idx_res_start,
    n_components, n_ions, resin_type, n_resin_sites,
    davies, A_davies, b_davies, davies_multiplier,
    MW_gmol, Lambda,
    # --- Configurable Isotherm Arguments from isotherm_manager ---
    isotherm_type_id,
    K_vec, q_vec, B_vec,
    a_radius, phi_phase, kappa_screening,
    qm_hahn, b_hahn, Km_hahn, gamma_hahn, beta_hahn,
    A_si, T_temp, Z_ref,
    log10_Delta_i, Delta_i,
    Gamma_res, zeta_res, pKL_res,
    Delta_G0i, Delta_G0s, nu0,
    N_carb, N_amine, N_his, N_nterm, N_tyr,
    K_sma, nu, sigma  # pH-independent SMA parameters
):
    """
    Evaluate local chemical equilibrium residuals and equilibrium ion/protein
    concentrations across all spatial nodes in parallel using Numba.

    Parameters
    ----------
    log_comp_matrix : np.ndarray, shape (num_nodes, n_components)
        Current IDA guesses for the base-10 log chemical components at every
        (axial, radial) node: [log10(H+), log10(Na+), log10(Cl-),
        log10(Buffer_bases...), log10(Resin_sites...), log10(Donnan_ratio)].
    Ep : float
        Intraparticle pore porosity (void fraction inside resin beads).
    q_matrix : np.ndarray, shape (num_nodes, n_ions + n_proteins)
        Current adsorbed concentrations at every node (mol/L particle for
        ions [0:n_ions]; mg/mL particle for proteins [n_ions:]).
    cp_matrix : np.ndarray, shape (num_nodes, n_ions + n_proteins)
        Current intraparticle pore liquid concentrations at every node
        (mol/L pore for ions [0:n_ions]; mg/mL pore for proteins [n_ions:]).
    log_k_base : np.ndarray, shape (num_chem_species,)
        Uncorrected thermodynamic log10 formation constants for all
        stoichiometric liquid and resin species.
    S_liq : np.ndarray, shape (idx_liq_end, n_components)
        Stoichiometric matrix mapping liquid-phase species to component totals.
    S_res : np.ndarray, shape (n_res_species, n_components)
        Stoichiometric matrix mapping resin-phase species to component totals.
    S_T : np.ndarray, shape (n_components, num_chem_species)
        Transpose stoichiometric matrix mapping log10 components to log10
        species concentrations.
    z_liq : np.ndarray, shape (idx_liq_end,)
        Formal ionic charges of all liquid-phase species.
    z_res : np.ndarray, shape (n_res_species,)
        Formal charges of all resin-phase species.
    acidic_pkas_base : np.ndarray, shape (n_proteins, max_acidic)
        NaN-padded 2D array of thermodynamic acidic residue pKa values.
    basic_pkas_base : np.ndarray, shape (n_proteins, max_basic)
        NaN-padded 2D array of thermodynamic basic residue pKa values.
    idx_liq_end : int
        End slice index for liquid-phase species in concs/log_k_base.
    idx_res_start : int
        Start slice index for resin-phase species in concs/log_k_base.
    n_components : int
        Number of algebraic equilibrium components per node.
    n_ions : int
        Number of tracked total ion/buffer species (Na+, Cl-, and buffers).
    resin_type : str
        Resin exchange mode ("CEX" or "AEX").
    n_resin_sites : int
        Number of ionizable resin ligand site types.
    davies : bool
        Whether to enable Davies ionic-strength activity corrections.
    A_davies : float
        Davies equation parameter A (e.g., 0.5114 at 25 deg C).
    b_davies : float
        Davies equation parameter b (e.g., 0.1).
    davies_multiplier : np.ndarray, shape (num_chem_species,)
        Charge-squared activity correction multiplier for each species.
    MW_gmol : np.ndarray, shape (n_proteins,)
        Molecular weight of each protein in g/mol (Da).
    Lambda : np.ndarray, shape (n_resin_sites,)
        Total ligand capacity of each resin site type in mol/L particle volume.
    isotherm_type_id : int
        Active isotherm model code:
        1 = Langmuir-pH, 2 = Hahn-pH, 3 = Colloidal-pH, 4 = Briskot-pH,
        5 = SMA-pH, 7 = SMA.
    K_vec, q_vec, B_vec : np.ndarray
        2D coefficient matrices for polynomial Langmuir-pH and Colloidal-pH
        isotherms.
    a_radius : np.ndarray, shape (n_proteins,)
        Protein effective radii in meters (m) for colloidal isotherms.
    phi_phase : float
        Phase ratio parameter for Colloidal-pH isotherm.
    kappa_screening : np.ndarray, shape (1,)
        Inverse Debye screening length (1/m) for Colloidal-pH isotherm.
    qm_hahn, b_hahn, Km_hahn, gamma_hahn, beta_hahn : np.ndarray, shape (n_proteins,)
        Per-protein parameters for the Hahn pH-dependent isotherm.
    A_si : np.ndarray, shape (n_proteins,)
        Protein surface area (m^2/mol) for the Briskot colloidal isotherm.
    T_temp : float
        Temperature in Kelvin (K) for the Briskot colloidal isotherm.
    Z_ref : np.ndarray, shape (n_proteins,)
        Reference protein net charge for the Briskot colloidal isotherm.
    log10_Delta_i, Delta_i : np.ndarray, shape (n_proteins,)
        Briskot Eq. 39 fitting parameters.
    Gamma_res : float
        Resin ligand surface density (mol/m^2) for the Briskot isotherm.
    zeta_res : float
        Resin charge sign flag (0.0 for CEX, 1.0 for AEX) for Briskot isotherm.
    pKL_res : float
        Resin functional group pKa for the Briskot isotherm.
    Delta_G0i : np.ndarray, shape (n_proteins,)
        Protein-resin interaction free energy parameter (Seelinger SMA-pH).
    Delta_G0s : float
        Salt-resin interaction free energy parameter (Seelinger SMA-pH).
    nu0 : np.ndarray, shape (n_proteins,)
        Reference characteristic protein charge at pH = 0 (Seelinger SMA-pH).
    N_carb, N_amine, N_his, N_nterm, N_tyr : np.ndarray, shape (n_proteins,)
        Effective interacting residue counts (carboxylic, amine, histidine,
        N-terminus, tyrosine) for Seelinger SMA-pH.
    K_sma, nu, sigma : np.ndarray, shape (n_proteins,)
        Equilibrium constant, characteristic charge, and steric factor for
        the pH-independent SMA isotherm.

    Returns
    -------
    log_comp_res : np.ndarray, shape (num_nodes, n_components)
        Algebraic residuals for liquid electroneutrality, total ion/buffer
        mole conservation, resin site capacity balances, and resin-phase
        electroneutrality.
    q_star : np.ndarray, shape (num_nodes, n_ions)
        Equilibrium adsorbed concentrations (mol/L particle) for Na+, Cl-,
        and each buffer species.
    cp_star : np.ndarray, shape (num_nodes, n_proteins)
        Equilibrium pore-phase concentrations (mg/mL) for each protein species
        evaluated from the active adsorption isotherm.
    """
    n_nodes = log_comp_matrix.shape[0]
    n_proteins = cp_matrix.shape[1] - n_ions
    log_comp_matrix = np.ascontiguousarray(log_comp_matrix)

    # Pre-allocate residual matrices
    log_comp_res = np.empty((n_nodes, n_components), dtype=np.float64)  # np.empty is faster than np.zeros
    q_star = np.empty((n_nodes, n_ions), dtype=np.float64)
    cp_star = np.empty((n_nodes, cp_matrix.shape[1] - n_ions), dtype=np.float64)

    # High-speed C-level loop across the spatial profile
    for n in prange(n_nodes):
        log_comp = log_comp_matrix[n]  # These are the log[c] values guessed by IDA
        cp_node = cp_matrix[n]
        q_node = q_matrix[n]

        # 1. Baseline uncorrected log10 species (computed ONCE per node)
        log_species_base = log_k_base + log_comp @ S_T

        # 2. Local Davies Activity Solve (only when davies=True)
        davies_term = 0.0
        I = 0.0
        converged = True
        pH_conc = -log_comp[0]
        pH_activity = pH_conc

        if davies:
            davies_term, I, converged = solve_davies_newton(
                log_species_base, z_liq, davies_multiplier,
                idx_liq_end, A_davies, b_davies
            )
            if converged:
                for idx in range(idx_liq_end):
                    log_species_base[idx] += davies_multiplier[idx] * davies_term
                pH_activity = pH_conc + davies_term
        else:
            I = 0.5 * np.sum((10.0**log_species_base[:idx_liq_end]) * (z_liq**2))

        if not converged:
            # Structured branch instead of `continue` inside prange
            log_comp_res[n, :] = np.nan
            q_star[n, :] = np.nan
            cp_star[n, :] = np.nan
        else:

            # 3. Fast Protein Charge Loops (Inline pKa shifts to avoid array copying)
            # Use pH calculated above to determine the charge state of each protein
            total_prot_charge_molar = 0.0
            Z_prot = np.zeros(n_proteins, dtype=np.float64)
            if isotherm_type_id == 5:
                nu_eff = np.empty(n_proteins, dtype=np.float64)

            for p_idx in range(n_proteins):
                # Extract the specific protein concentration from the pore phase
                prot_conc_pore = cp_node[n_ions + p_idx]

                z_acidic = 0.0
                z_basic = 0.0

                n_acidic = acidic_pkas_base.shape[1]
                n_basic = basic_pkas_base.shape[1]

                for i in range(n_acidic):
                    pka_base = acidic_pkas_base[p_idx, i]
                    if not np.isnan(pka_base):
                        # Apply Davies shift directly as a scalar if active
                        if davies:
                            pka_corr = pka_base - 2.0 * davies_term
                            z_acidic += -1.0 / (1.0 + 10.0**(pka_corr - pH_conc))
                        else:
                            z_acidic += -1.0 / (1.0 + 10**(pka_base - pH_conc))

                for i in range(n_basic):
                    pka_base = basic_pkas_base[p_idx, i]
                    if not np.isnan(pka_base):
                        # Adjust if basic groups scale differently
                        pka_corr = pka_base  # Modify if basic groups scale differently
                        z_basic += 1.0 / (1.0 + 10.0**(pH_conc - pka_corr))

                prot_charge = z_acidic + z_basic
                Z_prot[p_idx] = prot_charge
                # Note: Ensure that cp_node units match your liquid charge basis
                total_prot_charge_molar += prot_charge * prot_conc_pore / MW_gmol[p_idx]

                # Calculate nu_i for each protein according to eqn 7 (Seelinger 2022 J Chrom A) if using pH-dependent SMA isotherm
                # pKa values from Table 2 of Seelinger et al. 2022 J Chrom A
                if isotherm_type_id == 5:
                    C_carb = N_carb[p_idx] / (1.0 + 10.0**(4.45 - pH_conc))
                    C_tyr = N_tyr[p_idx] / (1.0 + 10.0**(9.5 - pH_conc))
                    C_amine = N_amine[p_idx] / (1.0 + 10.0**(pH_conc - 10.40))
                    C_his = N_his[p_idx] / (1.0 + 10.0**(pH_conc - 6.0))
                    C_nterm = N_nterm[p_idx] / (1.0 + 10.0**(pH_conc - 7.5))

                    nu_eff[p_idx] = C_amine + C_his + C_nterm - (C_carb + C_tyr)

            # 4. True Speciation
            # Liquid-phase Davies shifts were already applied to log_species_base above
            concs = 10.0**log_species_base

            # --- Split Phases and Compute Totals ---
            liq_c = concs[:idx_liq_end]   # Liquid phase concentrations: [H+, OH-, Na+, Cl-, Buf1-, HBuf1, ...]
            res_c = concs[idx_res_start:]  # Resin phase concentrations: i.e. for CEX: [H+, Na+, Buf+(if present), qR-, qHR, ...]

            calc_liq_moles = liq_c @ S_liq       # A 1D array of the moles of each component (Na+, Cl-, Buffer1, Buffer 2, etc.) in the liquid phase
            calc_liq_charge = liq_c @ z_liq + total_prot_charge_molar  # Integrate protein charges directly into liquid phase charge balance
            calc_res_moles = res_c @ S_res       # A 1D array of the moles of each component (qH+, qNa+, qCl-, qBuf, qR-, ..., Psi) in the resin phase
            calc_res_charge = res_c @ z_res

            # 5. Total Mole Conservation inside the bead matrix
            # current_totals are derived natively from IDA's state vector copies
            calc_total_moles = Ep * calc_liq_moles + calc_res_moles  # res_moles are already in mol/L particle

            # --- A. Chemical Speciation Residuals (Dynamic equations) ---
            # Residual = Calculated total - What's currently in that node of the column

            # 0: Liquid Electroneutrality
            log_comp_res[n, 0] = calc_liq_charge

            # 1 to n_ions: Solute phase mass balances (Na, Cl, and all Buffers dynamically)
            for i in range(n_ions):
                log_comp_res[n, i + 1] = calc_total_moles[i + 1] - (Ep * cp_node[i] + q_node[i])  # res_moles are already in mol/L particle

            # (n_ions + 1) to (n_components - 2): Resin site mass balances
            # First, determine the total number of charged resin sites in this node and the concentration of each type of charged resin site
            Lambda_total_charged = 0.0
            Lambda_each_type = np.empty(n_resin_sites, dtype=np.float64)
            if isotherm_type_id == 5:  # Stoichiometric pH-dependent SMA isotherm
                if resin_type == "CEX":
                    Lambda_total_charged = np.sum(-res_c * np.minimum(z_res, 0.0))  # Total number of charged resin sites in this node
                    Lambda_each_type = -res_c[z_res < 0]      # Concentration of each type of charged resin sites in this node

                elif resin_type == "AEX":
                    Lambda_total_charged = np.sum(res_c * np.maximum(z_res, 0.0))
                    Lambda_each_type = res_c[z_res > 0]       # Concentration of each type of charged resin sites in this node

            for i in range(n_resin_sites):
                # Assumes Lambda is a 1D Numpy Array of capacities passed to Numba
                if isotherm_type_id == 5:  # Stoichiometric isotherm
                    # If using a stoichiometric isotherm, account for nu_eff*q_prot sites occupied by protein
                    # NB: We assume the protein has equal preference for all resin sites, so we distribute the total protein occupancy across
                    # all resin sites in proportion to their relative concentrations. This may be a poor assumption.

                    # Calculate how many sites are occupied by the protein in this node
                    displaced_charge = np.sum(nu_eff * q_node[n_ions:] / MW_gmol)  # Total number of resin sites occupied by the protein in this node (mol/L particle)
                    if Lambda_total_charged > 1e-15:
                        displaced_charge_i = displaced_charge * (Lambda_each_type[i] / Lambda_total_charged)  # Number of resin type i sites occupied by the protein in this node
                    else:
                        displaced_charge_i = 0.0  # Prevent divide by zero if all resin sites are uncharged (protonated or deprotonated)

                    # Calculate the residual for the resin site balance accounting for protein occupancy
                    log_comp_res[n, n_ions + 1 + i] = calc_res_moles[n_ions + 1 + i] - displaced_charge_i - Lambda[i]  # Subtract the total protein occupancy from the resin site balance

                else:
                    # Simply calculate the residual without protein
                    log_comp_res[n, n_ions + 1 + i] = calc_res_moles[n_ions + 1 + i] - Lambda[i]  # We want the element corresponding to resin sites (H+, Ions, resin sites, Psi)

            # (n_components - 1): Solid phase Electroneutrality (Donnan Potential)
            log_comp_res[n, n_components - 1] = calc_res_charge

            # --- B. Ion Equilibrium Adsorption ---
            # Dynamically loop over Na, Cl, and all Buffers
            for i in range(n_ions):
                q_star[n, i] = calc_res_moles[i + 1]

            # --- C. Protein Isotherm Equilibrium ---
            pH = pH_activity
            C_H = 10.0**(log_comp[0])                # H+ concentration for use in isotherms

            # Langmuir pH-dependent isotherm (Bhoyar 2024)
            if isotherm_type_id == 1:
                cp_star[n, :] = Langmuir_isotherm(
                    q_node[n_ions:],
                    C_H, MW_gmol,
                    K_vec, q_vec
                )

            # Mass action pH-dependent isotherm (Hahn 2025)
            elif isotherm_type_id == 2:
                cp_star[n, :] = hahn_isotherm(
                    q_node[n_ions:], pH,
                    MW_gmol, qm_hahn, b_hahn, Km_hahn, gamma_hahn, beta_hahn
                )

            # Colloidal pH-dependent isotherm (Bhoyar 2024)
            elif isotherm_type_id == 3:
                cp_star[n, :] = colloidal_isotherm(
                    q_node[n_ions:],
                    C_H, MW_gmol,
                    a_radius, phi_phase, kappa_screening,
                    K_vec, B_vec
                )

            # Colloidal pH- and salt-dependent isotherm (Briskot 2021)
            elif isotherm_type_id == 4:
                cp_star[n, :] = Briskot_colloidal_isotherm(
                    q_node[n_ions:],
                    I, pH,                               # Node conditions
                    Z_prot, MW_gmol, a_radius,           # Protein parameters (pH-dependent charge)
                    Gamma_res, zeta_res, pKL_res,        # Resin parameters
                    A_si, T_temp,                        # Structural & Thermal parameters
                    Z_ref, log10_Delta_i, Delta_i        # Fitting parameters
                )

            # pH-dependent SMA isotherm (Seelinger 2022)
            elif isotherm_type_id == 5:
                # Logic to determine charged resin site concentration (which is a function of pH for weak IEX resins)
                # i.e. we only want to use deprotonated sites for a CEX resin, and only protonated sites for an AEX resin
                # The Seelinger paper used a strong CEX resin, which is always fully deprotonated.
                # But for a weak resin, the capacity will be pH-dependent. We have to hope that the dependence of nu and sigma on ionic capacity
                # will be captured by fitting to experimental data on weak ion exchangers.

                if resin_type == "CEX":
                    Lambda_current = np.sum(-res_c * np.minimum(z_res, 0.0))
                elif resin_type == "AEX":
                    Lambda_current = np.sum(res_c * np.maximum(z_res, 0.0))

                displaced_charge = np.sum(nu_eff * q_node[n_ions:] / MW_gmol)
                Lambda_for_sma = Lambda_current + displaced_charge

                # Call the actual isotherm function
                cp_star[n, :] = sma_ph_isotherm(
                    q_node[n_ions:],                           # pass both adsorbed protein values
                    cp_node[:n_ions],                          # Pass the pore phase salt concentrations for use in Seelinger eqn 14
                    pH, davies_term,
                    MW_gmol, nu_eff, nu0,                          # Pre-calculated characteristic protein charges
                    resin_type, Lambda_for_sma,                # Resin type and capacity
                    Delta_G0i, Delta_G0s,                      # Fitting parameters for pH-dependent SMA isotherm
                )

            # pH-independent standard SMA isotherm (Brooks & Cramer)
            elif isotherm_type_id == 7:
                # Same logic as for isotherm 5
                if resin_type == "CEX":
                    Lambda_current = np.sum(-res_c * np.minimum(z_res, 0.0))
                elif resin_type == "AEX":
                    Lambda_current = np.sum(res_c * np.maximum(z_res, 0.0))

                displaced_charge = np.sum(nu * q_node[n_ions:] / MW_gmol)
                Lambda_for_sma = Lambda_current + displaced_charge

                cp_star[n, :] = sma_isotherm(
                    q_node[n_ions:],                           # pass both adsorbed protein values
                    cp_node[:n_ions],                          # Pass the pore phase salt concentrations for use in Seelinger eqn 14
                    davies_term,
                    MW_gmol, K_sma, nu, sigma,                 # pH-independent SMA parameters
                    resin_type, Lambda_for_sma                 # Resin type and capacity
                )

            # MMCIIC pH-dependent isotherm (Nick & Janani 2027)
            # TODO: Build out Nick's MMCIIC isotherm

    return log_comp_res, q_star, cp_star
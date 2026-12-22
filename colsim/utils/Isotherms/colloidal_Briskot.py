# colloidal_Briskot.py # Colloidal pH-dependent isotherm residual function for use with IDA solver from Briskot 2021 J. Chrom A.
import numpy as np
from numba import njit


# Function to calculate the interaction free energy per unit area between the resin and protein
@njit(cache=True)
def calculate_u_A(z, a_i, kappa, psi_res, psi_prot, epsilon):
    """
    Calculates u_A,i(z) via the closed-form Carnie & Chan integral of the 
    Parsegian-Gingell equation (Briskot et al. Eqns 18 & 19).
    """
    epsilon_0 = 8.854187817e-12                     # Vacuum permittivity (F/m)
    exp_kz = np.exp(-kappa * z)
    
    # Domain safeguard against log(0) for machine precision limits
    if exp_kz >= 1.0:
        exp_kz = 1.0 - 1e-12

    term1 = 2.0 * psi_res * psi_prot * np.log((1.0 + exp_kz) / (1.0 - exp_kz))
    term2 = (psi_res**2 + psi_prot**2) * np.log(1.0 - exp_kz**2)
    
    return np.pi * epsilon * epsilon_0 * a_i * (term1 + term2)  # Eqns 18 & 19

'''
# Function to calculate the z-position of the protein - resin interaction well minimum
# Uses a golden section search -- unfortunately this might introduce noise and mess up IDA!
@njit(cache=True)
def calculate_delta_i(a_i, kappa, psi_res, psi_prot, epsilon):
    # z values in [m] that are guaranteed to span the well's minimum (Eqn 1)
    z_low, z_high = 1e-10, 5e-9
    gr = (np.sqrt(5.0) + 1.0) / 2.0
    tol = 1e-11

    c = z_high - (z_high - z_low) / gr
    d = z_low + (z_high - z_low) / gr

    while abs(z_high - z_low) > tol:
        # Calculate u_i (interaction energy) for the guess z-value
        if calculate_u_A(c, a_i, kappa, psi_res, psi_prot, epsilon) < calculate_u_A(d, a_i, kappa, psi_res, psi_prot, epsilon):
            z_high = d
        else:
            z_low = c
        c = z_high - (z_high - z_low) / gr
        d = z_low + (z_high - z_low) / gr

    z_min = (z_high + z_low) / 2.0
    return z_min  # Eqn 1: delta_m,i = argmin u_A,i(z)
'''

# Function to calculate the z-position of the protein - resin interaction well minimum
@njit(cache=True)
def calculate_delta_i(a_i, kappa, psi_res, psi_prot, epsilon):
    """
    Calculates z_min (the z-position of the protein-resin interaction well minimum)
    analytically for Carnie & Chan / Parsegian-Gingell potential.
    
    Analytical derivation of du_A/dz = 0:
    exp(-kappa * z_min) = 2 * psi_res * psi_prot / (psi_res^2 + psi_prot^2)
    """
    z_low = 1e-12  # Physical contact lower bound (0.1 nm)
    
    prod = psi_res * psi_prot
    if prod > 0.0:
        sum_sq = psi_res**2 + psi_prot**2
        w_target = 2.0 * prod / sum_sq  # Always <= 1.0 for real numbers
        if w_target > 0.0 and kappa > 0.0:
            z_min = (1.0 / kappa) * np.log(1.0 / w_target)
            return max(z_min, z_low)

    return z_low  # Purely repulsive interaction limit


@njit(cache=True)
def compute_Henry_constants(Z, I, pH, Gamma, zeta, pKL, a, T, Z_ref, log10_Delta_i, Delta_i):
    """
    Helper function to pre-calculate Henry's constants and constant factors
    for node conditions (I, pH) prior to solver residual calls.
    """
    # --- 0. Constants ---
    N_A = 6.02214076e23                             # Avogadro's number (molecules/mol)
    k_b = 1.380649e-23                              # Boltzmann constant (J/K)
    e = 1.602176634e-19                             # Elementary charge (C)
    epsilon = 78.3                                  # Permittivity of water (Briskot paper)
    epsilon_0 = 8.854187817e-12                     # Vacuum permittivity (F/m)

    n_proteins = len(Z)

    # --- 2. Calculate inverse Debye length ---
    # All salt dependence is captured in the Debye length via the ionic strength I
    I_m3 = I * 1000.0
    kappa = np.sqrt((2.0 * e**2 * N_A * I_m3) / (k_b * T * epsilon * epsilon_0))  # [m^-1] (Eqn 13)

    # --- 3. Calculate protein - resin interaction ---
    # Calculate electrostatic surface potential of resin and protein ---
    alpha = 2.0 * epsilon * epsilon_0 * kappa * k_b * T / e

    # Solve for the surface potential of the resin
    # We use a Newton-Raphson method because the equation cannot be solved analytically.
    psi_res = 0.0                                   # initial guess

    for _ in range(1000):
        # sigma_I
        pH_0 = pH + e * psi_res / (k_b * T * np.log(10.0))  # Eqn 16
        
        exponent = pKL - pH_0                       # Eqns 15
        a_exp = 10.0**exponent

        sigma_I = (                                 # Eqn 15
            e * N_A * Gamma *
            (zeta - 1.0 / (1.0 + a_exp))
        )

        # sigma_D
        x = e * psi_res / (2.0 * k_b * T)           # sinh argument (Eqn 12)

        sigma_D = (                                 # Eqn 12
            2.0 * epsilon * epsilon_0 * kappa *
            (k_b * T / e) *
            np.sinh(x)
        )

        f_val = sigma_I - sigma_D                   # Eqn 17 (sigma_I = sigma_D)

        # derivative
        dsigma_I = - (e * N_A * Gamma * a_exp * e) / (k_b * T * (1.0 + a_exp)**2)
        dsigma_D = (epsilon * epsilon_0 * kappa * e / (k_b * T)) * np.cosh(x)

        df = dsigma_I - dsigma_D
        if abs(df) < 1e-15:
            break

        step = f_val / df
        psi_res -= step
        if abs(step) < 1e-10:
            break

    # Initialize arrays for each contribution to the isotherm
    K = np.zeros(n_proteins)                        # Protein - resin interaction
    g_factor = np.zeros(n_proteins)
    Coulomb_prefactor = e**2 / (4.0 * np.pi * epsilon_0 * epsilon) # First part of eqn. 22

    for i in range(n_proteins):
        # We can calculate the surface potential of the protein analytically, so we do this first.
        sigma_prot = Z[i] * e / (4.0 * np.pi * a[i]**2)               # Bottom of page 3
        psi_prot = 2.0 * k_b * T / e * np.arcsinh(sigma_prot / alpha) # Eqn 12 (inversed for psi_0)

        # Interaction energy at the potential energy minimum (Eqn 1)
        z_min = calculate_delta_i(a[i], kappa, psi_res, psi_prot, epsilon)

        # Calculate actual interaction energy for use in equation 10 (Eqns 18 & 19)
        u_A = calculate_u_A(z_min, a[i], kappa, psi_res, psi_prot, epsilon)

        # Calculate Delta (experimental fitting parameter) as a function of pH
        sigma_prefactor = e / (4.0 * np.pi * a[i]**2)
        sigma_ref = sigma_prefactor * Z_ref[i] # Protein net charge at reference pH (Briskot used pH 6.5)
        sigma_act = sigma_prefactor * Z[i]
        Delta = 10**(log10_Delta_i[i] + Delta_i[i]*(np.abs(sigma_act) - np.abs(sigma_ref))) # Eqn 39

        # Calculate Henry's constant for colloidal isotherm (Eqn 10)
        #K[i] = Delta * k_b * T / u_A * (1.0 - np.exp(-u_A / (k_b * T)))  # Eqn 10

        # Smooth Taylor expansion for u_A -> 0 to avoid 0/0 = NaN without derivative jumps
        x_energy = u_A / (k_b * T)
        if abs(x_energy) < 1e-6:
            # Taylor expansion of (1 - exp(-x))/x = 1 - x/2 + x^2/6 - x^3/24
            K[i] = Delta * (1.0 - 0.5 * x_energy + (x_energy**2) / 6.0 - (x_energy**3) / 24.0)
        else:
            K[i] = Delta * (1.0 - np.exp(-x_energy)) / x_energy  # Eqn 10

        # O(N) Factorized Yukawa potential term (Eqn 22)
        g_factor[i] = Z[i] * np.exp(kappa * a[i]) / (1.0 + kappa * a[i])

    return K, kappa, g_factor, Coulomb_prefactor


@njit(cache=True)
def Briskot_colloidal_isotherm(q_node_prot, I, pH, Z, MW_gmol, a, Gamma, zeta, pKL, A_si, T, Z_ref, log10_Delta_i, Delta_i):
    """
    Calculates equilibrium fluid target concentration (c*) for a single node.
    This isotherm is based on Briskot et al. 2021 J. Chrom A
    
    Parameters:
      # Conditions in this node
      q_node_prot : 1D array of bound concentrations [mg/mL resin]
      I           : Ionic strength of the solution [M]
      pH          : pH of the solution
      Z           : 1D array of protein net charges (from titration calculations)
      # Protein parameters
      MW_gmol     : 1D array of Molecular Weights [g/mol]
      a           : 1D array of protein radii [nm] (e.g., 4.5 nm)
      # Resin parameters     
      Gamma       : Ligand density of resin (ion_cap / specific surface area) [mol/m^2]
      zeta        : Charge of fully-protonated resin group (0 for CEX, 1 for AEX)
      pKL         : pKa of resin functional group
      A_si        : Specific surface area of the resin accessible by the protein [nm^2/nm^3]
      # Environmental conditions
      T           : Temperature [K]
      Z_ref       : 1D array of protein net charges at reference pH
      # Fitting parameters
      log10_Delta_i : Fitted interaction parameter
      Delta_i     : Fitted interaction parameter
    """

    # --- 0. Constants ---
    N_A = 6.02214076e23                             # Avogadro's number (molecules/mol)
    k_b = 1.380649e-23                              # Boltzmann constant (J/K)

    n_proteins = len(q_node_prot)

    a = a * 1e-9 # Convert from nm to m for volumetric concentration calculations
    A_si = A_si * 1e9 # Convert from 1/nm to 1/m for volumetric concentration calculations

    # --- 1. Molar Conversion ---
    # Physics MUST be done in Molar units (mol/L)
    q_M = q_node_prot / MW_gmol                     # q_node_prot has shape (n_proteins,)
    q_pos_M = np.maximum(q_M, 0.0)                  # Prevent negative concentration guesses by IDA from causing math errors
    
    q_vol_m3 = q_pos_M * 1000.0                     # Volumetric concentration q_v,i [mol/m^3]
    q_surf = q_vol_m3 / A_si                        # Surface density q_i = q_v,i / A_s,i [mol/m^2] (Eqn 7)

    # Compute Henry constants and pre-factors (Eqns 10, 12, 13, 15, 16, 17, 18, 19, 22)
    K, kappa, g_factor, Coulomb_prefactor = compute_Henry_constants(
        Z, I, pH, Gamma, zeta, pKL, a, T, Z_ref, log10_Delta_i, Delta_i
    )

    # --- 4. Calculate protein - protein interactions ---
    # Calculate the maximum packing density of proteins according to a hexagonal lattice
    # Taken from equations 20 - 24 of Briskot et al. 2021 J. Chrom A
    total_q_surf = np.sum(q_surf)
    PPI = np.ones(n_proteins)                       # Protein-protein interaction term

    if total_q_surf > 1e-12:
        D_hex = np.sqrt(2.0 / (np.sqrt(3.0) * N_A * total_q_surf))    # (eqn 24)

        # First part of eqn. 23
        denom_lat = 1.0 - np.exp(-3.0 * np.sqrt(3.0) / (2.0 * np.pi) * kappa * D_hex)
        interaction_prefactor = 3.0 * np.sqrt(3.0) * D_hex * N_A * np.exp(-kappa * D_hex) / denom_lat

        # O(N) factorized sum for Yukawa potential prefactor (eqn 22 & 23)
        S_g = np.sum(q_surf * g_factor)
        u_lat = interaction_prefactor * Coulomb_prefactor * g_factor * S_g # (eqn 23)

        PPI = np.exp(-u_lat / (k_b * T))                    # (eqn 11)

    # --- 5. Calculate available surface function ---
    # 5.1 Calculate the surface coverage
    # Based on Briskot equations 25 - 28
    theta = np.pi * N_A * np.sum(q_surf * a**2)                     # Surface coverage fraction (dimensionless) (eqn 7)
    theta = min(theta, 0.907)                                       # Section 4.4 & Figure 6 of Briskot

    # Pre-calculate summation terms for ASF calculation
    S1 = np.sum(q_surf) * N_A
    S2 = np.sum(q_surf * a) * N_A

    # SIMD-vectorized ASF calculation B_i(Theta) (eqn 28)
    inv_1m_theta = 1.0 / (1.0 - theta)
    first_term = -(np.pi * (a**2) * S1 + 2.0 * np.pi * a * S2) * inv_1m_theta
    second_term = -np.pi * (a**2) * (S2**2) * (inv_1m_theta**2)

    ASF = (1.0 - theta) * np.exp(first_term + second_term)  # Written as Beta/B_i(Theta) in the paper (eqn 28)

    # --- 6. Calculate c* ---
    # Calculate c* for each protein (eqn 11 rearranged)
    c_star_prot_M = q_vol_m3 / (K * PPI * ASF)              # Eqn 11: q_v = c_b * K_H * ASF * PPI

    # Convert back to mass units (mg/mL) to match Cp units
    c_star_prot = (c_star_prot_M / 1000.0) * MW_gmol

    return c_star_prot
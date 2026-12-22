# initial_resin_equilibration.py
"""
initial_resin_equilibration.py
------------------------------
Infinite-bath Donnan equilibrium solver for initializing ion-exchange resin
speciation at t = 0.

This module provides calculate_infinite_bath_equilibrium(), which determines
how mobile counter-ions partition into the charged resin phase (adsorbed/gel
phase, q) and how ionizable resin ligands protonate/deprotonate when exposed
to a bulk equilibrating buffer of fixed composition.

Methodology
-----------
1. Ideal Donnan Exclusion:
   Co-ions (ions sharing the same charge sign as the resin) and neutral
   species are assumed completely excluded from the adsorbed phase (q_i = 0).
   Only oppositely charged counter-ions partition into the resin phase.
2. Donnan Partitioning:
   Counter-ion concentrations in the resin phase follow the Boltzmann/Donnan
   relation with Donnan partitioning ratio lambda = 10^Psi:

       q_i = c_i * lambda^(z_i) = c_i * 10^(z_i * Psi)

   where Psi = log10(lambda) is the base-10 log Donnan ratio.
   - For CEX (negatively charged resin): lambda > 1, Psi > 0 (cations enriched).
   - For AEX (positively charged resin): lambda < 1, Psi < 0 (anions enriched).
3. Resin Site Speciation & Electroneutrality:
   Using the Donnan-partitioned resin-phase proton concentration
   q_H = c_H * 10^Psi and each site's acid dissociation constant Ka = 10^(-pKa):
   - CEX sites (RH <-> R- + H+):
       charged/deprotonated [R-]  = cap / (1 + q_H / Ka)
   - AEX sites (RH+ <-> R + H+):
       charged/protonated   [RH+] = cap * (q_H / Ka) / (1 + q_H / Ka)

   Brent's root-finding method (scipy.optimize.brentq) solves for Psi such that
   total adsorbed counter-ion charge magnitude equals total fixed resin charge.

Unit Conventions
----------------
- liquid_concs, resin_capacities, q_final : M (mol/L)
- deprotonated_sites_opt, protonated_sites_opt : M (mol/L)
- charges : dimensionless integer/float formal valency
- resin_pkas, donnan_potential (Psi) : dimensionless (base-10 log scale)
- donnan_ratio_linear (lambda) : dimensionless concentration multiplier
"""

import numpy as np
from scipy.optimize import brentq


def calculate_infinite_bath_equilibrium(
    liquid_concs, charges, resin_capacities, resin_pkas, resin_type="CEX"
):
    """
    Calculate initial resin equilibration state for an arbitrary number of
    ionizable resin sites under infinite-bath Donnan equilibrium.

    Uses Donnan theory to determine how counter-ions partition between the
    bulk/pore liquid phase and the charged resin phase, solving a 1D
    root-finding problem for the log10 Donnan ratio (Psi) where adsorbed
    counter-ion charge exactly balances fixed resin matrix charge
    (electroneutrality).

    Parameters
    ----------
    liquid_concs : array-like of float, shape (n_liq,)
        Equilibrating liquid-phase species concentrations (M), ordered as
        [H+, OH-, Na+, Cl-, *buffer_species]. Index 0 must be free H+ and
        index 1 must be free OH-.
    charges : array-like of float, shape (n_liq,)
        Formal ionic charge (valency z_i) corresponding to each entry in
        liquid_concs.
    resin_capacities : array-like of float, shape (n_sites,)
        Total ligand capacity (M) of each resin binding site type
        (e.g., [0.165, 0.005]).
    resin_pkas : array-like of float, shape (n_sites,)
        Acid dissociation constant (pKa) of each corresponding resin site
        (e.g., [1.0, 4.7]).
    resin_type : str, optional
        Ion-exchange resin mode: "CEX" (Cation Exchange, default) or
        "AEX" (Anion Exchange). Case-insensitive.

    Returns
    -------
    q_final : np.ndarray, shape (n_liq,)
        Adsorbed (resin-phase) concentrations (M) for all liquid species
        in the same order as liquid_concs; co-ions and neutral species are 0.0.
    deprotonated_sites_opt : np.ndarray, shape (n_sites,)
        Equilibrium concentrations (M) of deprotonated resin sites:
        negatively charged [R-] for CEX, neutral [R] for AEX.
    protonated_sites_opt : np.ndarray, shape (n_sites,)
        Equilibrium concentrations (M) of protonated resin sites:
        neutral [RH] for CEX, positively charged [RH+] for AEX.
    donnan_potential : float
        Converged base-10 logarithm of the Donnan partitioning ratio,
        Psi = log10(lambda). Positive for CEX, negative for AEX.
    donnan_ratio_linear : float
        Converged linear Donnan partitioning ratio, lambda = 10^Psi.

    Raises
    ------
    ValueError
        If resin_type is neither "CEX" nor "AEX", or if the electroneutrality
        root is not bracketed within Psi in [-20.0, 20.0].
    """
    liquid_concs = np.atleast_1d(liquid_concs)
    charges = np.atleast_1d(charges)
    resin_capacities = np.atleast_1d(resin_capacities)
    resin_pkas = np.atleast_1d(resin_pkas)

    # --- 1. Filter out physically excluded species (Donnan Exclusion) ---
    # Due to electrostatic repulsion, ions with the same charge as the resin
    # (co-ions) are largely excluded from the resin phase. For simplicity in this
    # ideal infinite bath, we assume they are completely excluded (concentration = 0).
    if resin_type.upper() == 'CEX':
        allowed_mask = charges > 0  # Only positively charged counter-ions bind to CEX resin
    elif resin_type.upper() == 'AEX':
        allowed_mask = charges < 0  # Only negatively charged counter-ions bind to AEX resin
    else:
        raise ValueError("resin_type must be 'CEX' or 'AEX'")

    # Isolate only the ions that partition into the resin phase
    active_concs = liquid_concs[allowed_mask]
    active_charges = charges[allowed_mask]

    # Extract free H+ concentration from the liquid vector (index 0)
    cH_bulk = liquid_concs[0]

    # --- 2. Objective Function (Electroneutrality) ---
    # We want to find Psi = log10(lambda), where lambda is the Donnan ratio.
    def get_ionic_capacity_residual(Psi):
        # Calculate adsorbed concentrations using the Donnan partitioning relationship:
        # q_i = c_i * lambda^(z_i)  =>  q_i = c_i * 10^(z_i * Psi)
        q_active = active_concs * (10 ** (active_charges * Psi))

        # Calculate total mobile counter-ion charge in the resin phase (sum of concentration * valency)
        mobile_charge = np.sum(q_active * active_charges)

        fixed_charge_magnitude = 0.0

        # Resin-phase H+ concentration following Donnan partitioning
        q_H = cH_bulk * (10 ** Psi)

        if resin_type.upper() == 'CEX':
            for cap, pka in zip(resin_capacities, resin_pkas):
                Ka = 10 ** (-pka)
                # qR- (deprotonated, negatively charged)
                r_minus = cap / (1.0 + q_H / Ka)
                fixed_charge_magnitude += r_minus

            return mobile_charge - fixed_charge_magnitude

        elif resin_type.upper() == 'AEX':
            for cap, pka in zip(resin_capacities, resin_pkas):
                Ka = 10 ** (-pka)
                # qRH+ (protonated, positively charged) = cap * (q_H / Ka) / (1 + q_H / Ka)
                qRH_plus = cap * (q_H / Ka) / (1.0 + q_H / Ka)
                fixed_charge_magnitude += qRH_plus

            return np.abs(mobile_charge) - fixed_charge_magnitude

    # --- 3. Run the Solver ---
    # Brent's method is highly robust if the root is bracketed.
    # A bracket of [-20, 20] for log10(lambda) easily covers any physically realistic Donnan ratio.
    bracket = [-20.0, 20.0]
    # Psi_opt is the precise root where electroneutrality is achieved
    Psi_opt = brentq(get_ionic_capacity_residual, bracket[0], bracket[1], xtol=1e-10)

    # --- 4. Reconstruct the full adsorbed state vector ---
    # Initialize all species to 0, then populate the allowed counter-ions
    q_final = np.zeros_like(liquid_concs)
    q_final[allowed_mask] = active_concs * (10 ** (active_charges * Psi_opt))

    deprotonated_sites_opt = []  # [R-] (charged) for CEX; [R] (neutral) for AEX
    protonated_sites_opt = []    # [RH] (neutral) for CEX; [RH+] (charged) for AEX

    # Re-calculate the final speciation of the resin sites using the converged Psi
    q_H_opt = cH_bulk * (10 ** Psi_opt)

    if resin_type.upper() == 'CEX':
        for cap, pka in zip(resin_capacities, resin_pkas):
            Ka = 10 ** (-pka)
            r_minus = cap / (1.0 + q_H_opt / Ka)
            deprotonated_sites_opt.append(r_minus)       # [R-]
            protonated_sites_opt.append(cap - r_minus)   # [RH]

    elif resin_type.upper() == 'AEX':
        for cap, pka in zip(resin_capacities, resin_pkas):
            Ka = 10 ** (-pka)
            rh_plus = cap * (q_H_opt / Ka) / (1.0 + q_H_opt / Ka)
            protonated_sites_opt.append(rh_plus)         # [RH+]
            deprotonated_sites_opt.append(cap - rh_plus) # [R]

    deprotonated_sites_opt = np.array(deprotonated_sites_opt)
    protonated_sites_opt = np.array(protonated_sites_opt)

    # --- 5. Return values ---
    donnan_potential = Psi_opt            # log10 scale (useful for numerical stability in DAEs)
    donnan_ratio_linear = 10 ** Psi_opt   # linear scale (actual concentration multiplier)

    return q_final, deprotonated_sites_opt, protonated_sites_opt, donnan_potential, donnan_ratio_linear
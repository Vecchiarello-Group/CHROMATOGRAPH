# mobile_titration_module.py
"""
mobile_titration_module.py
--------------------------
Mobile-phase pH and ionic-strength equilibrium solver for multi-buffer,
multi-protein aqueous mixtures using Numba-accelerated charge balance and
bounded Brent root-finding (scipy.optimize.brentq).

This module provides:
- get_mobile_charge_balance_jit() : Numba-compiled scalar electroneutrality
                                    residual evaluated at a candidate pH.
- MobilePHTitration               : Class that precomputes buffer/protein
                                    titration tables and solves node-by-node
                                    for equilibrium pH and ionic strength.

Methodology
-----------
1. Activity-Based pH & Optional Davies Correction:
   pH is defined on the hydrogen-ion activity scale (a_H = 10^(-pH)). When
   davies=True, the Davies equation at 25 deg C (A = 0.5114, b = 0.1) gives:

       D(I) = A * sqrt(I) / (1 + sqrt(I)) - b * I
       log10(gamma_z) = -z^2 * D(I)

   Accordingly:
   - Free water ion concentrations : [H+]  = 10^(-pH + D(I))
                                     [OH-] = 10^(pH - pKw + D(I))
   - Buffer cumulative log K       : log10(beta_i_app) = log10(beta_i_0)
                                                         + (z_i^2 - z_0^2) * D(I)
   - Protein acidic residues       : pKa_app = pKa_0 - D(I)
   - Protein basic residues        : pKa_app = pKa_0 + D(I)
   (Because -pH already uses activity a_H, the -i*D(I) proton term cancels out.)
2. Electroneutrality Root-Finding:
   At each spatial/time node, brentq finds the root pH in [-1.0, 15.0] where:
       [H+] - [OH-] + [Na+] - [Cl-] + sum(q_buf) + sum(q_prot) = 0
   When davies=True, this root-find is wrapped in a fixed-point loop updating
   ionic strength I (from Na+, Cl-, H+, OH-, and buffer ions; protein
   contribution to I is neglected) until |I - I_guess| <= 1e-4 M.

Unit Conventions
----------------
- total_na, total_cl, total_buf : M (mol/L)
- total_prot                    : mg/mL (numerically equal to g/L)
- MW_gmol                       : g/mol (Da); total_prot / MW_gmol yields M (mol/L)
- ionic_strength                : M (mol/L)
- pH, pKas, pKw                 : dimensionless (base-10 log scale)
"""

import numpy as np
import warnings
from numba import njit
from scipy.optimize import brentq

# This version uses brentq instead of a custom Newton-Raphson solver to avoid building our own solver.

# =====================================================================
# 1. NUMBA JIT FUNCTIONS (Must be outside the class to compile)
# =====================================================================

# Define the residual for a SINGLE point (clean and easy to read)
@njit(cache=True)
def get_mobile_charge_balance_jit(
    pH, total_na, total_cl, total_buf, total_prot,
    protons, log_k, z_buf, acidic_pkas, basic_pkas, davies_term, MW_gmol
):
    """
    Stateless, Numba-compiled electroneutrality objective function for brentq.

    Evaluates the net molar charge balance (positive minus negative equivalents
    per liter) at a single spatial/time point for a candidate activity-based pH.
    Returns exactly one float: the net charge balance (0.0 at equilibrium).

    Parameters
    ----------
    pH : float
        Candidate activity-based solution pH (-log10(a_H)).
    total_na : float
        Total sodium ion concentration [Na+] in M (mol/L).
    total_cl : float
        Total chloride ion concentration [Cl-] in M (mol/L).
    total_buf : np.ndarray, shape (num_buffers,)
        Total analytical concentration of each buffer species in M (mol/L).
        Buffers at or below 1e-12 M are skipped.
    total_prot : np.ndarray, shape (num_proteins,)
        Total concentration of each protein species in mg/mL (= g/L).
        Proteins with molar concentration at or below 1e-12 M are skipped.
    protons : np.ndarray, shape (num_buffers, max_species)
        Protonation count i = 0..N for each buffer state.
    log_k : np.ndarray, shape (num_buffers, max_species)
        Cumulative log10 association constants (Davies-corrected when active),
        padded with np.nan for unused columns.
    z_buf : np.ndarray, shape (num_buffers, max_species)
        Formal charge of each buffer protonation state.
    acidic_pkas : np.ndarray, shape (num_proteins, max_acidic)
        (Davies-corrected) pKa values for acidic protein residues
        (0 -> -1 upon deprotonation), padded with np.nan.
    basic_pkas : np.ndarray, shape (num_proteins, max_basic)
        (Davies-corrected) pKa values for basic protein residues
        (+1 -> 0 upon deprotonation), padded with np.nan.
    davies_term : float
        Davies activity factor D(I) = A*sqrt(I)/(1 + sqrt(I)) - b*I.
        Pass 0.0 for ideal behavior (davies=False).
    MW_gmol : np.ndarray, shape (num_proteins,)
        Molecular weight of each protein in g/mol (Da), used to convert
        total_prot (mg/mL = g/L) to molar concentration (mol/L).

    Returns
    -------
    net_charge : float
        Net charge balance in eq/L (mol_charge/L):
        [H+] - [OH-] + [Na+] - [Cl-] + total_charge_buf + total_prot_charge.
    """
    pKw = 14.0

    # [H+] and [OH-] are calculated as concentrations using the activity-based pH
    H = 10.0 ** (-pH + davies_term)
    OH = 10.0 ** (pH - pKw + davies_term)

    # --- 1. Buffer Charge (Alpha Fractions) ---
    total_charge_buf = 0.0

    for b in range(len(total_buf)):
        buf_conc = total_buf[b]
        if buf_conc <= 1e-12:
            continue

        # Prevent exponential overflow by finding max E
        max_E = -1e20
        for j in range(log_k.shape[1]):
            if not np.isnan(log_k[b, j]):
                E_val = -pH * protons[b, j] + log_k[b, j]
                if E_val > max_E:
                    max_E = E_val

        charge_sum = 0.0
        sum_terms = 0.0

        for j in range(log_k.shape[1]):
            if not np.isnan(log_k[b, j]):
                term = 10.0 ** (-pH * protons[b, j] + log_k[b, j] - max_E)
                sum_terms += term
                charge_sum += term * z_buf[b, j]

        total_charge_buf += (charge_sum / sum_terms) * buf_conc

    # --- 2. Protein Charge (Henderson-Hasselbalch via fast loops) ---
    total_prot_charge = 0.0

    # Loop over each protein
    for i in range(len(total_prot)):
        # mg/mL == g/L, so dividing by MW (g/mol) yields mol/L (M)
        prot_conc_molar = total_prot[i] / MW_gmol[i]
        if prot_conc_molar <= 1e-12:
            continue

        # Acidic residues
        for j in range(acidic_pkas.shape[1]):
            pka = acidic_pkas[i, j]
            if not np.isnan(pka):
                total_prot_charge += prot_conc_molar * (-1.0 / (1.0 + 10.0**(pka - pH)))

        # Basic residues
        for j in range(basic_pkas.shape[1]):
            pka = basic_pkas[i, j]
            if not np.isnan(pka):
                total_prot_charge += prot_conc_molar * (1.0 / (1.0 + 10.0**(pH - pka)))

    # --- 3. Net Charge Balance ---
    return H - OH + total_na - total_cl + total_charge_buf + total_prot_charge


# =====================================================================
# 2. MAIN CLASS
# =====================================================================

class MobilePHTitration:
    """
    Equilibrium pH and ionic-strength calculator for mobile-phase mixtures
    containing Na+, Cl-, arbitrary buffers, and titratable proteins.

    Precomputes NaN-padded 2D NumPy tables for buffer protonation states and
    protein acidic/basic residue pKas so per-node root-finding can run inside
    a Numba JIT kernel with minimal Python overhead.

    Attributes
    ----------
    pKw : float
        Negative base-10 log of water autoionization constant (fixed at 14.0).
    davies : bool
        Whether Davies ionic-strength activity corrections are applied.
    buffers : list of dict
        Raw buffer configuration dictionaries supplied at initialization.
    num_buffers : int
        Number of distinct buffer species in the system.
    max_species : int
        Maximum number of protonation states across all buffers (max(N) + 1).
    acidic_pkas : np.ndarray, shape (num_proteins, max_acidic)
        NaN-padded 2D array of thermodynamic acidic residue pKas per protein.
    basic_pkas : np.ndarray, shape (num_proteins, max_basic)
        NaN-padded 2D array of thermodynamic basic residue pKas per protein.
    protons : np.ndarray, shape (num_buffers, max_species)
        Protonation counts [0, 1, ..., N] for each buffer.
    log_k : np.ndarray, shape (num_buffers, max_species)
        Cumulative thermodynamic log10 association constants (NaN-padded).
    z_buf : np.ndarray, shape (num_buffers, max_species)
        Formal charges of each buffer protonation state.
    buf_base_charge : np.ndarray, shape (num_buffers,)
        Formal charge z0 of the fully deprotonated base form of each buffer.
    """

    def __init__(self, buffer_data, acidic_pkas, basic_pkas, davies=False):
        """
        Initialize the mobile-phase chemical system and precompute lookup tables.

        Parameters
        ----------
        buffer_data : list of dict
            Buffer definitions, each containing:
            - "name"   : str, buffer identifier
            - "pKas"   : list of float, thermodynamic pKa values
            - "charge" : int or float, formal charge of the fully deprotonated base
        acidic_pkas : list of list of float
            Per-protein sequences of acidic residue pKa values (one inner list
            per protein species; inner lists may have different lengths).
        basic_pkas : list of list of float
            Per-protein sequences of basic residue pKa values (one inner list
            per protein species; inner lists may have different lengths).
        davies : bool, optional
            Whether to apply Davies activity-coefficient corrections to pKa
            values and water ion concentrations (default: False).
        """
        self.pKw = 14.0
        self.davies = davies

        # Store the list of buffer dictionaries directly
        self.buffers = buffer_data
        self.num_buffers = len(self.buffers)

        # --- Numpy 2D Array Conversion (Eliminates Typed List Boundary Overhead) ---
        def _pad_protein_pkas(pka_list):  # This is for the protein pKas only -- not buffer or resin pKas
            if not pka_list:
                return np.zeros((0, 0), dtype=np.float64)
            max_len = max(len(p) for p in pka_list)
            if max_len == 0:
                return np.zeros((len(pka_list), 0), dtype=np.float64)

            padded = np.full((len(pka_list), max_len), np.nan, dtype=np.float64)
            for i, p in enumerate(pka_list):
                padded[i, :len(p)] = p
            return padded

        self.acidic_pkas = np.ascontiguousarray(_pad_protein_pkas(acidic_pkas))
        self.basic_pkas = np.ascontiguousarray(_pad_protein_pkas(basic_pkas))

        self._build_buffer()


    def _build_buffer(self):
        """
        Pre-calculate the 2D protonation, cumulative log K, and charge arrays
        needed for buffer alpha-fraction distributions.

        Populates self.max_species, self.protons, self.log_k, self.z_buf, and
        self.buf_base_charge.
        """
        if self.num_buffers == 0:
            self.max_species = 1
        else:
            self.max_species = max(len(b['pKas']) for b in self.buffers) + 1

        # Initialize 2D arrays to hold multiple buffers for Numba JIT
        self.protons = np.zeros((self.num_buffers, self.max_species), dtype=np.float64)
        self.log_k = np.full((self.num_buffers, self.max_species), np.nan, dtype=np.float64)
        self.z_buf = np.zeros((self.num_buffers, self.max_species), dtype=np.float64)
        self.buf_base_charge = np.zeros(self.num_buffers, dtype=np.float64)

        for b_idx, buf in enumerate(self.buffers):
            # Sort pKas Basic -> Acidic (e.g., Phosphate: 12.33, 7.20, 2.15)
            pkas = sorted(buf['pKas'], reverse=True)
            N = len(pkas)
            self.buf_base_charge[b_idx] = buf['charge']

            # Array of proton counts: [0, 1, 2, ... N]
            self.protons[b_idx, :N + 1] = np.arange(N + 1)

            # Cumulative Log K array: [0, pKa1, pKa1+pKa2, ...]
            lk = np.zeros(N + 1)
            for i in range(1, N + 1):
                lk[i] = lk[i - 1] + pkas[i - 1]
            self.log_k[b_idx, :N + 1] = lk

            # Charge array for the buffer states
            self.z_buf[b_idx, :N + 1] = buf['charge'] + self.protons[b_idx, :N + 1]

    def solve(self, total_na, total_cl, total_buf, total_prot, MW_gmol):
        """
        Solve node-by-node for equilibrium mobile-phase pH and ionic strength
        using bounded Brent root-finding.

        Parameters
        ----------
        total_na : array-like of float, shape (num_points,)
            Total Na+ concentration at each node/time point in M (mol/L).
        total_cl : array-like of float, shape (num_points,)
            Total Cl- concentration at each node/time point in M (mol/L).
        total_buf : array-like of float, shape (num_buffers, num_points) or (num_points, num_buffers)
            Total analytical buffer concentrations in M (mol/L). Expected as
            (num_buffers, num_points); transposed internally to
            (num_points, num_buffers) when shape matches (num_buffers, num_points).
        total_prot : np.ndarray, shape (num_proteins, num_points)
            Total protein concentrations in mg/mL (= g/L); transposed
            internally to (num_points, num_proteins).
        MW_gmol : np.ndarray, shape (num_proteins,)
            Molecular weight of each protein in g/mol (Da) as a 1D float array
            for Numba compatibility.

        Returns
        -------
        pH_results : np.ndarray, shape (num_points,)
            Equilibrium activity-based pH at each point (falls back to 7.0
            with a console warning if brentq fails to bracket a root).
        ionic_strength : np.ndarray, shape (num_points,)
            Equilibrium ionic strength I in M (mol/L) at each point, including
            Na+, Cl-, H+, OH-, and buffer species (excluding proteins).

        Notes
        -----
        - Input concentrations are clipped to a floor of 1e-16 before solving.
        - When self.davies is True, ionic strength is iterated per node until
          abs(I - I_guess) <= 1e-4 M.
        """
        # 1. Ensure inputs are arrays
        total_na = np.clip(np.atleast_1d(total_na), 1e-16, None)
        total_cl = np.clip(np.atleast_1d(total_cl), 1e-16, None)

        # total_buf comes in as shape (num_buffers, num_points)
        total_buf = np.atleast_2d(total_buf)
        if total_buf.shape[0] == self.num_buffers and total_buf.shape[1] == len(total_na):
            total_buf = total_buf.T  # Transpose to (num_points, num_buffers)
        total_buf = np.clip(total_buf, 1e-16, None)

        total_prot = np.clip(total_prot, 1e-16, None)

        num_points = len(total_na)
        total_prot = total_prot.T  # transpose to shape (num_points, num_proteins)
        pH_results = np.zeros(num_points)

        # 2. Setup Arrays
        ionic_strength = np.zeros(num_points)
        cor_log_k = self.log_k.copy()
        cor_acidic_pkas = self.acidic_pkas.copy()
        # cor_basic_pkas = self.basic_pkas.copy() # Davies equation does not correct basic pKas
        cor_basic_pkas = self.basic_pkas.copy()  # (Updated: Activity pH requires this to be active)

        # 3. PRE-COMPUTE EVERYTHING POSSIBLE OUTSIDE THE LOOP
        # totals_matrix = np.zeros((num_points, 5))
        # totals_matrix[:, 1] = total_na
        # totals_matrix[:, 2] = total_cl
        # totals_matrix[:, 3] = total_buf (Deprecated logic, handled directly in loops)

        # Davies constants (water at 25 deg C)
        A = 0.5114
        b = 0.1

        # Updated for activity: removes the -protons term (already captured by activity-based pH)
        # 2D array matching the multiple buffer shape
        davies_multiplier = np.zeros_like(self.z_buf)
        for b_idx in range(self.num_buffers):
            davies_multiplier[b_idx, :] = self.z_buf[b_idx, :]**2 - (self.buf_base_charge[b_idx]**2)

        self.pka_mask = ~np.isnan(self.log_k) & (self.protons > 0)

        # 4. Iterate through each spatial node and solve with guaranteed bracketing
        for i in range(num_points):
            # current_totals = totals_matrix[i]

            if self.davies:
                # --- DAVIES ON ---
                I = 0.5 * (total_na[i] + total_cl[i])
                I_guess = -1.0
                tol = 1e-4 # M tolerance for ionic strength convergence
                iter_count = 0
                max_iter = 200

                while abs(I - I_guess) > tol and iter_count <max_iter:
                    I_guess = I
                    iter_count += 1

                    # Calculate Davies math
                    sqrt_I = np.sqrt(I)
                    davies_term = A * sqrt_I / (1 + sqrt_I) - b * I

                    # Apply Davies pKa corrections using pre-computed multiplier
                    cor_log_k[self.pka_mask] = self.log_k[self.pka_mask] + davies_multiplier[self.pka_mask] * davies_term

                    # Correct the protein pKas (Updated for activity pH logic)
                    cor_acidic_pkas = self.acidic_pkas - davies_term
                    cor_basic_pkas = self.basic_pkas + davies_term

                    try:
                        # We know pH must be between 0 and 14. brentq will find it.
                        pH_results[i] = brentq(
                            get_mobile_charge_balance_jit,
                            -1.0, 15.0,  # Realistic pH bounds
                            args=(
                                total_na[i], total_cl[i], total_buf[i], total_prot[i],
                                self.protons, cor_log_k, self.z_buf,
                                cor_acidic_pkas, cor_basic_pkas, davies_term, MW_gmol
                            ),
                            xtol=1e-10
                        )

                        # Calculate buf_species AFTER brentq finds the pH root
                        buf_contribution = 0.0
                        for b_idx in range(self.num_buffers):
                            if total_buf[i, b_idx] > 1e-12:
                                mask = ~np.isnan(cor_log_k[b_idx])
                                E = -pH_results[i] * self.protons[b_idx, mask] + cor_log_k[b_idx, mask]
                                terms = 10 ** (E - np.max(E))
                                alpha = terms / np.sum(terms)
                                buf_species = alpha * total_buf[i, b_idx]
                                buf_contribution += np.sum(buf_species * self.z_buf[b_idx, mask]**2)

                    except ValueError:
                        # If brentq fails (usually due to bad inputs lacking opposite signs),
                        # print a warning to help you troubleshoot the specific node.
                        print(f"Warning: brentq failed at node {i}. Na:{total_na[i]}, Cl:{total_cl[i]}, Buf:{total_buf[i]}")
                        pH_results[i] = 7.0
                        buf_contribution = 0.0

                    # Recalculate I
                    H_conc = 10.0 ** (-pH_results[i] + davies_term)
                    OH_conc = 10.0 ** (pH_results[i] - self.pKw + davies_term)

                    salt_contribution = total_na[i] + total_cl[i] + H_conc + OH_conc
                    I = 0.5 * (salt_contribution + buf_contribution)
                    ionic_strength[i] = I

                # Warn if fixed-point loop exited without meeting convergence tolerance
                residual = abs(I - I_guess)
                if residual > tol:
                    warnings.warn(
                        f"Davies ionic strength iteration did not converge during "
                        f"buffer preparation within "
                        f"{max_iter} iterations. "
                        f"(final I={I:.4f} M, |dI|={residual:.2e} > {tol:.0e}). "
                        f"Note: the Davies equation is generally valid for I <= 0.5 M; "
                        f"check high salt/buffer inputs or disable Davies corrections.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                # --- DAVIES OFF ---
                try:
                    # We know pH must be between 0 and 14. brentq will find it.
                    pH_results[i] = brentq(
                        get_mobile_charge_balance_jit,
                        -1.0, 15.0,  # Realistic pH bounds
                        args=(
                            total_na[i], total_cl[i], total_buf[i], total_prot[i],
                            self.protons, cor_log_k, self.z_buf,
                            cor_acidic_pkas, cor_basic_pkas, 0.0, MW_gmol
                        ),
                        xtol=1e-10
                    )

                    # Calculate buf_species for Ionic Strength
                    buf_contribution = 0.0
                    for b_idx in range(self.num_buffers):
                        if total_buf[i, b_idx] > 1e-12:
                            mask = ~np.isnan(cor_log_k[b_idx])
                            E = -pH_results[i] * self.protons[b_idx, mask] + cor_log_k[b_idx, mask]
                            terms = 10 ** (E - np.max(E))
                            alpha = terms / np.sum(terms)
                            buf_species = alpha * total_buf[i, b_idx]
                            buf_contribution += np.sum(buf_species * self.z_buf[b_idx, mask]**2)

                except ValueError:
                    print(f"Warning: brentq failed at node {i}. Na:{total_na[i]}, Cl:{total_cl[i]}, Buf:{total_buf[i]}")
                    pH_results[i] = 7.0
                    buf_contribution = 0.0

                # Calculate I (Must explicitly set davies_term to 0.0 here)
                davies_term = 0.0
                H_conc = 10.0 ** (-pH_results[i] + davies_term)
                OH_conc = 10.0 ** (pH_results[i] - self.pKw + davies_term)

                salt_contribution = total_na[i] + total_cl[i] + H_conc + OH_conc
                I = 0.5 * (salt_contribution + buf_contribution)
                ionic_strength[i] = I

        return pH_results, ionic_strength
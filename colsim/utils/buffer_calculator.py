"""
buffer_calculator.py
--------------------
Equilibrium aqueous speciation calculator for single- and multi-buffer mixtures
with optional Davies ionic-strength activity corrections.

This module defines MultiBufferCalculator, which computes the equilibrium
concentrations of water ions (H+, OH-), background/titrant monovalent ions
(Na+, Cl-), and all protonation states of one or more monoprotic or multiprotic
buffer species at a specified target pH and added NaCl concentration.

Methodology
-----------
1. Each buffer with N dissociable protons is represented by N + 1 species
   indexed by protonation count i = 0, 1, ..., N, starting from the fully
   deprotonated base B^(z0) (i = 0) up to the fully protonated acid
   H_N B^(z0 + N) (i = N).
2. Cumulative association constants are built from the descending-sorted pKa
   values:
       log10(beta_i_0) = sum(pKa_j for j = 1..i)
3. When davies=True, ionic activity coefficients follow the Davies equation
   at 25 deg C (A = 0.5114, b = 0.1) with the same smooth ionic-strength
   saturation I_eff = I_max * tanh(I / I_max) (I_max = 3.3 M) used in
   ph_res_solve_davies.py:
       log10(gamma_i) = -z^2 * D(I_eff)
       D(I_eff) = A * sqrt(I_eff) / (1 + sqrt(I_eff)) - b * I_eff
   Because pH is defined on the activity scale (a_H = 10^(-pH)), the
   concentration-based cumulative constants become:
       log10(beta_i_c) = log10(beta_i_0) + (z_i^2 - z_0^2 - i) * D(I_eff)
4. Electroneutrality is enforced by adding the required strong base (NaOH,
   contributing Na+) or strong acid (HCl, contributing Cl-) on top of any
   added 1:1 background salt (NaCl), and the coupled Davies term D is solved
   via safeguarded 1D Newton-bisection on G(D) = D - D_calc(I(D)) = 0.

Unit Conventions
----------------
- All concentrations (conc_M, added_salt, and returned values) : M (mol/L)
- Ionic strength (ionic_strength)                              : M (mol/L)
- pH, pKas, pKw                                                : dimensionless (base-10 log scale)
"""

import warnings
import numpy as np


class MultiBufferCalculator:
    """
    Global equilibrium speciation calculator for mixtures of aqueous buffers.

    Solves all buffer protonation equilibria simultaneously under a single
    shared ionic strength (when Davies corrections are enabled) and global
    electroneutrality condition.

    Attributes
    ----------
    davies : bool
        Whether the Davies activity coefficient correction is active.
    pKw : float
        Negative base-10 logarithm of the water autoionization constant
        (fixed at 14.0, corresponding to ~25 deg C).
    buffers : list of dict
        Precomputed per-buffer parameter tables containing "name", "conc_M",
        "protons", "log_k", "z_buf", and "davies_mult".
    """

    def __init__(self, buffer_configs, davies=True):
        """
        Initialize a global calculator for a mixture of multiple buffers.

        Parameters
        ----------
        buffer_configs : list of dict
            Configuration for each buffer species in the mixture. Each
            dictionary must provide:

            - "name" : str
                Buffer identifier (e.g., "Tris", "Acetate").
            - "pKas" : float or sequence of float
                Thermodynamic pKa values (order does not matter; sorted
                descending internally).
            - "charge" : int or float
                Formal charge z0 of the fully deprotonated base species
                (e.g., 0 for Tris, -1 for Acetate, -3 for Phosphate PO4^3-).
            - "conc_M" : float
                Total analytical concentration of the buffer in M (mol/L).

            Example:
                [
                    {"name": "Tris", "pKas": [8.06], "charge": 0, "conc_M": 0.050},
                    {"name": "Acetate", "pKas": [4.76], "charge": -1, "conc_M": 0.030},
                ]
        davies : bool, optional
            Whether to apply the Davies activity coefficient correction
            (default: True). If False, ideal solution behavior (gamma_z = 1)
            is assumed.
        """
        self.davies = davies
        self.pKw = 14.0
        self.buffers = []

        # Pre-compute constants for EVERY buffer in the mixture
        for cfg in buffer_configs:
            # Sort pKas descending so index i = 0..N corresponds to adding
            # 0..N protons to the fully deprotonated base species (highest pKa first).
            pkas = sorted(np.atleast_1d(cfg["pKas"]), reverse=True)
            N = len(pkas)
            protons = np.arange(N + 1)

            # Cumulative log10 association constants: log_k[i] = sum(pkas[:i])
            log_k = np.zeros(N + 1)
            for i in range(1, N + 1):
                log_k[i] = log_k[i - 1] + pkas[i - 1]

            # Formal charge of each protonation state: z_i = z_0 + i
            z_buf = cfg["charge"] + protons
            # Activity-correction exponent factor: (z_i^2 - z_0^2 - i * 1^2)
            davies_multiplier = z_buf**2 - (cfg["charge"] ** 2) - protons

            self.buffers.append({
                "name": cfg["name"],
                "conc_M": cfg["conc_M"],
                "protons": protons,
                "log_k": log_k,
                "z_buf": z_buf,
                "davies_mult": davies_multiplier,
            })

    def _evaluate_speciation(self, D, a_H, a_OH, target_pH, added_salt):
        """
        Evaluate speciation, electroneutrality titrants, ionic strength I(D),
        and exact derivative dI/dD at a candidate Davies term D.
        """
        ln10 = np.log(10.0)
        gamma_mono = 10.0 ** (-D)

        # Convert H+ and OH- activities to molar concentrations (|z| = 1)
        c_H = a_H / gamma_mono
        c_OH = a_OH / gamma_mono
        log10_c_H = -target_pH + D

        total_buffer_charge = 0.0
        dQ_buf_dD = 0.0
        buffer_I = 0.0
        dI_buf_dD = 0.0
        buf_concs = []

        # Evaluate every buffer at the current Davies term D
        for buf in self.buffers:
            cor_log_k = buf["log_k"] + buf["davies_mult"] * D
            # Log-sum-exp shift prevents floating-point overflow for large log_k
            E = log10_c_H * buf["protons"] + cor_log_k
            E_shifted = E - np.max(E)
            terms = 10.0 ** E_shifted
            alpha = terms / np.sum(terms)

            concs = alpha * buf["conc_M"]
            buf_concs.append(concs)

            z = buf["z_buf"]
            z2 = z * z
            avg_z = np.sum(alpha * z)
            avg_z2 = np.sum(alpha * z2)
            avg_z3 = np.sum(alpha * z2 * z)
            avg_z4 = np.sum(alpha * z2 * z2)

            total_buffer_charge += buf["conc_M"] * avg_z
            buffer_I += 0.5 * buf["conc_M"] * avg_z2

            # At fixed activity pH, dE_i/dD = z_i^2 - z_0^2, so
            # d(alpha_i)/dD = ln(10) * alpha_i * (z_i^2 - <z^2>).
            dQ_buf_dD += ln10 * buf["conc_M"] * (avg_z3 - avg_z * avg_z2)
            dI_buf_dD += 0.5 * ln10 * buf["conc_M"] * (avg_z4 - avg_z2 * avg_z2)

        # Global Electroneutrality (titrate with NaOH if negative, HCl if positive)
        water_charge = c_H - c_OH
        net_system_charge = water_charge + total_buffer_charge
        dQ_net_dD = ln10 * water_charge + dQ_buf_dD

        target_Na = added_salt + max(0.0, -net_system_charge)
        target_Cl = added_salt + max(0.0, net_system_charge)

        # All non-buffer ions are monovalent (z^2 = 1)
        others_I = 0.5 * (target_Na + target_Cl + c_H + c_OH)
        I_val = buffer_I + others_I

        if net_system_charge > 0.0:
            sign_Q = 1.0
        elif net_system_charge < 0.0:
            sign_Q = -1.0
        else:
            sign_Q = 0.0

        dI_others_dD = 0.5 * sign_Q * dQ_net_dD + 0.5 * ln10 * (c_H + c_OH)
        dI_dD = dI_buf_dD + dI_others_dD

        return c_H, c_OH, target_Na, target_Cl, buf_concs, I_val, dI_dD

    def calculate_mixture_speciation(self, target_pH, added_salt=0.0):
        """
        Calculate global buffer speciation using a shared Davies solve.

        Computes all individual protonation-state concentrations, the strong
        titrant ions (Na+ from NaOH or Cl- from HCl) needed to achieve
        electroneutrality at target_pH, and the resulting equilibrium ionic
        strength.

        Parameters
        ----------
        target_pH : float
            Target solution pH (defined on the hydrogen-ion activity scale,
            pH = -log10(a_H)).
        added_salt : float, optional
            Concentration of added background 1:1 monovalent salt (NaCl) in
            M (mol/L) (default: 0.0). Note: convert from mM before passing
            if reading from BUFFER_PARAMS.

        Returns
        -------
        dict
            Equilibrium speciation results with keys:

            - "liquid_concs_vector" : np.ndarray
                1D array of molar concentrations ordered as
                [c_H, c_OH, c_Na, c_Cl, *buffer_species], where each buffer's
                species appear in the input order of buffer_configs from
                fully deprotonated (i = 0) to fully protonated (i = N).
            - "H+" : float
                Free hydronium concentration [H+] (M).
            - "OH-" : float
                Free hydroxide concentration [OH-] (M).
            - "Na+" : float
                Total sodium concentration (added salt + NaOH titrant) (M).
            - "Cl-" : float
                Total chloride concentration (added salt + HCl titrant) (M).
            - "Buf_bases" : list of float
                Concentrations (M) of the fully deprotonated base state
                (i = 0) for each buffer, in input order.
            - "ionic_strength" : float
                Converged (or ideal) solution ionic strength I (M).

        Notes
        -----
        When self.davies is True, safeguarded 1D Newton-bisection terminates
        once abs(D - D_calc) < 1e-12, the bracket shrinks below 1e-13, or
        after 50 iterations (emitting a RuntimeWarning if unconverged). The
        Davies equation is generally valid for aqueous solutions up to I ~ 0.5 M;
        I_max = 3.3 M matches ph_res_solve_davies.py so inlet and column
        speciation remain consistent at elevated salt concentrations.
        """
        # Activities of H+ and OH- fixed by target pH and pKw
        a_H = 10.0 ** (-target_pH)
        a_OH = 10.0 ** (target_pH - self.pKw)

        # Davies equation parameters matched to ph_res_solve_davies.py (water at 25 deg C)
        A_davies = 0.5114
        b_davies = 0.1
        I_max = 1.0  # Must match I_max in ph_res_solve_davies.py

        if self.davies:
            sqrt_I_max = np.sqrt(I_max)
            D_lo = 0.0
            D_hi = A_davies * sqrt_I_max / (1.0 + sqrt_I_max)
            D = 0.5 * (D_lo + D_hi)

            tol = 1e-12
            max_iter = 50
            converged = False
            davies_term = 0.0
            last_I = np.nan
            last_residual = np.nan

            for _ in range(max_iter):
                _, _, _, _, _, I_val, dI_dD = self._evaluate_speciation(
                    D, a_H, a_OH, target_pH, added_salt
                )
                last_I = I_val

                if not np.isfinite(I_val):
                    break

                if I_val > 1e-12:
                    t_val = np.tanh(I_val / I_max)
                    I_eff = I_max * t_val
                    sqrt_I = np.sqrt(I_eff)
                    D_calc = A_davies * sqrt_I / (1.0 + sqrt_I) - b_davies * I_eff
                    dD_dIeff = A_davies / (2.0 * sqrt_I * (1.0 + sqrt_I) ** 2) - b_davies
                    dDcalc_dI = dD_dIeff * (1.0 - t_val * t_val)
                else:
                    D_calc = 0.0
                    dDcalc_dI = 0.0

                davies_term = D_calc
                G = D - D_calc
                last_residual = abs(G)

                if last_residual < tol or (D_hi - D_lo) < 1e-13:
                    converged = True
                    break

                # Shrink the guaranteed bracket around the sign change
                if G < 0.0:
                    D_lo = D
                else:
                    D_hi = D

                # Newton step, falling back to bisection if flat or outside (D_lo, D_hi)
                dG_dD = 1.0 - dDcalc_dI * dI_dD
                if abs(dG_dD) > 1e-12:
                    D_new = D - G / dG_dD
                else:
                    D_new = 0.5 * (D_lo + D_hi)

                if not (D_lo < D_new < D_hi):
                    D_new = 0.5 * (D_lo + D_hi)
                D = D_new

            if not converged:
                warnings.warn(
                    f"Davies Newton-bisection did not converge during "
                    f"buffer preparation within {max_iter} iterations at "
                    f"pH={target_pH:.2f}, added_salt={added_salt:.4g} M "
                    f"(final I={last_I:.4f} M, |dD|={last_residual:.2e} >= {tol:.0e}). "
                    f"Note: the Davies equation is generally valid for I <= 0.5 M; "
                    f"check high salt/buffer inputs or disable Davies corrections.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Final evaluation at exact returned davies_term for full self-consistency
            c_H, c_OH, target_Na, target_Cl, final_buf_concs, I, _ = (
                self._evaluate_speciation(davies_term, a_H, a_OH, target_pH, added_salt)
            )
        else:
            # --- DAVIES OFF (Instant single-pass; ideal activities gamma = 1) ---
            c_H, c_OH, target_Na, target_Cl, final_buf_concs, I, _ = (
                self._evaluate_speciation(0.0, a_H, a_OH, target_pH, added_salt)
            )

        # Flatten all buffer species for the final vector
        # (e.g., [Tris_base, Tris_H, Ac_base, Ac_H])
        flat_buf_concs = np.concatenate(final_buf_concs) if final_buf_concs else np.array([])
        liquid_concs_vector = np.concatenate(([c_H, c_OH, target_Na, target_Cl], flat_buf_concs))

        # Extract the fully deprotonated base concentration (i = 0) for each buffer in input order
        base_concs = [concs[0] for concs in final_buf_concs]

        return {
            "liquid_concs_vector": liquid_concs_vector,
            "H+": c_H,
            "OH-": c_OH,
            "Na+": target_Na,
            "Cl-": target_Cl,
            "Buf_bases": base_concs,  # List of fully deprotonated buffer base concentrations in order
            "ionic_strength": float(I),
        }


# --- Example Usage (Test script) ---
if __name__ == "__main__":
    # 1. Single Buffer: Acetate at pH 3.0
    acetate_config = [
        {"name": "Acetate", "pKas": [4.76], "charge": -1, "conc_M": 0.020}
    ]
    acetate_calc = MultiBufferCalculator(acetate_config, davies=True)
    res_ac = acetate_calc.calculate_mixture_speciation(target_pH=3.0, added_salt=0.010)

    print("--- 1. Acetate Only (pH 3.0) ---")
    print(f"Ionic Strength: {res_ac['ionic_strength']:.4f} M")
    print(f"Req Na+: {res_ac['Na+']:.4f} M, Req Cl-: {res_ac['Cl-']:.4f} M")
    print(f"Vector Form: {res_ac['liquid_concs_vector']}\n")

    # 2. Multi-Buffer Mixture: Tris & Acetate at pH 7.4
    tris_acetate_config = [
        {"name": "Tris", "pKas": [8.06], "charge": 0, "conc_M": 0.100},
        {"name": "Acetate", "pKas": [4.76], "charge": -1, "conc_M": 0.100},
    ]
    tris_ac_calc = MultiBufferCalculator(tris_acetate_config, davies=True)
    res_tris_ac = tris_ac_calc.calculate_mixture_speciation(target_pH=7.4, added_salt=0.050)

    print("--- 2. Tris-Acetate Mixture (pH 7.4) ---")
    print(f"Ionic Strength: {res_tris_ac['ionic_strength']:.4f} M")
    print(f"Req Na+: {res_tris_ac['Na+']:.4f} M, Req Cl-: {res_tris_ac['Cl-']:.4f} M")
    print(f"Vector Form: {res_tris_ac['liquid_concs_vector']}\n")
    print(f"Buffer Bases: {res_tris_ac['Buf_bases']}\n")

    # 3. Multiprotic Buffer: Phosphate at pH 7.4
    phosphate_config = [
        {"name": "Phosphate", "pKas": [12.33, 7.20, 2.15], "charge": -3, "conc_M": 0.050}
    ]
    phosphate_calc = MultiBufferCalculator(phosphate_config, davies=True)
    res_phos = phosphate_calc.calculate_mixture_speciation(target_pH=7.4, added_salt=0.0)

    print("--- 3. Phosphate (pH 7.4) ---")
    print(f"Ionic Strength: {res_phos['ionic_strength']:.4f} M")
    print(f"Req Na+: {res_phos['Na+']:.4f} M, Req Cl-: {res_phos['Cl-']:.4f} M")
    print(f"Vector Form: {res_phos['liquid_concs_vector']}")

    # 4. Zwitterionic / Diprotic Buffer: Glycine at pH 3.5
    glycine_config = [
        {"name": "Glycine", "pKas": [2.35, 9.78], "charge": -1, "conc_M": 0.100}
    ]
    glycine_calc = MultiBufferCalculator(glycine_config, davies=True)
    res_gly = glycine_calc.calculate_mixture_speciation(target_pH=3.5, added_salt=0.0)

    print("--- 4. Glycine (pH 3.5) ---")
    print(f"Ionic Strength: {res_gly['ionic_strength']:.4f} M")
    print(f"Req Na+: {res_gly['Na+']:.4f} M, Req Cl-: {res_gly['Cl-']:.4f} M")
    print(f"Vector Form: {res_gly['liquid_concs_vector']}")
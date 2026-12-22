# titration_module.py
"""
titration_module.py
-------------------
Coupled liquid- and resin-phase aqueous chemical equilibrium builder and
residual dispatcher for ion-exchange chromatography DAE simulations.

This module defines PHTitration, which constructs the thermodynamic
stoichiometric matrix (S), cumulative log10 formation constants (log_k), and
species charge vectors (z) spanning both the intraparticle pore liquid and
the ion-exchange resin phase (including Donnan electrostatic partitioning and
weak/strong ligand protonation equilibria), and delegates per-node residual
evaluation to the Numba-compiled kernel get_all_column_residuals_jit().

Thermodynamic & Donnan Equilibrium Model
----------------------------------------
1. Independent Chemical Components (length n_components):
   Ordered identically across S, log_comp, and residual vectors:
       [H+, Na+, Cl-, Buffer_Base_1 .. Buffer_Base_B,
        Resin_Site_1 .. Resin_Site_R, Donnan_Psi]
   where Donnan_Psi represents log10(eta_Donnan) = -F * Psi / (2.303 * R * T),
   governing counter-ion partitioning between pore liquid and resin phase:
       [i_res] = [i_liq] * (eta_Donnan ** z_i)
2. Liquid-Phase Species (indices 0 .. idx_liq_end - 1):
   - Free water ions : H+ (logK = 0, z = +1) and OH- (logK = -14.0, z = -1)
   - Salt ions       : Na+ (logK = 0, z = +1) and Cl- (logK = 0, z = -1)
   - Buffer species  : Deprotonated base (logK = 0, z = z_base) plus each
                       stepwise protonated state H_p(Buf) with cumulative
                       logK = sum_{k=1..p} pKa_k and charge z = z_base + p.
3. Resin-Phase Species (indices idx_res_start .. idx_res_end - 1):
   - Partitioned counter-ions : Liquid species carrying opposite charge to
                                the resin (z > 0 for CEX; z < 0 for AEX),
                                prefixed with "q" and coupled to Donnan_Psi
                                with stoichiometric coefficient z_i.
   - Resin binding sites      : For each site s with pKa_s:
       * CEX : deprotonated qR{s} (z = -1, logK = 0) and protonated
               qR{s}H (z = 0, logK = pKa_s, coupled to H+ and Donnan_Psi).
       * AEX : deprotonated qR{s} (z = 0, logK = 0) and protonated
               qR{s}H (z = +1, logK = pKa_s, coupled to H+ and Donnan_Psi).
4. Optional Davies Activity Correction:
   Precomputes per-species liquid activity shift multipliers:
       Delta(z^2) = z_species^2 - sum_c(S_{species,c} * z_c^2)
   so get_all_column_residuals_jit() can update log_k dynamically with local
   ionic strength I at every spatial node without recomputing stoichiometry
   sums inside the DAE residual loop.

Unit Conventions
----------------
- Liquid concentrations      : M (mol/L pore volume)
- Resin-phase concentrations : mol/L particle volume
- Lambda (site capacities)   : mol/L particle volume
- sim.MW                     : kDa (multiplied by 1000 inside this module to
                               g/mol before passing to Numba)
- pKw, pKa, log_k            : dimensionless (base-10 log scale)
"""

import numpy as np
from utils.ph_residuals import get_all_column_residuals_jit


class PHTitration:
    """
    Stoichiometric equilibrium matrix builder and DAE chemistry residual
    dispatcher for coupled pore-liquid and ion-exchange resin systems.

    Constructs contiguous NumPy arrays encoding mass-action stoichiometry,
    formation constants, formal charges, Davies activity shift multipliers,
    and NaN-padded protein residue pKas, and invokes
    get_all_column_residuals_jit() during SUNDIALS IDA residual evaluations.

    Attributes
    ----------
    pKw : float
        Negative base-10 log of water autoionization constant (fixed at 14.0).
    resin_sites : list of dict
        Resin ionizable site definitions, each containing "pka" and "capacity".
    Lambda : np.ndarray, shape (n_resin_sites,)
        Contiguous float64 array of total binding capacities (mol/L particle)
        for each resin ligand site.
    resin_type : str
        Uppercase resin exchange mode ("CEX" or "AEX").
    davies : bool
        Whether Davies ionic-strength activity corrections are enabled.
    buffers : list of dict
        Buffer definitions passed at initialization.
    n_buffers : int
        Number of distinct buffer species in the system.
    n_resin_sites : int
        Number of distinct ionizable resin ligand site types.
    n_components : int
        Total number of independent algebraic equilibrium components per node
        (3 + n_buffers + n_resin_sites + 1).
    donnan_idx : int
        Column index of the Donnan potential component (n_components - 1).
    acidic_pkas : np.ndarray, shape (n_proteins, max_acidic)
        Contiguous NaN-padded 2D array of acidic protein residue pKa values.
    basic_pkas : np.ndarray, shape (n_proteins, max_basic)
        Contiguous NaN-padded 2D array of basic protein residue pKa values.
    species_names : list of str, shape (n_species,)
        Ordered names of all liquid-phase species followed by all resin-phase
        species (resin species prefixed with "q").
    S : np.ndarray, shape (n_species, n_components)
        Full stoichiometric matrix mapping species to independent components.
    S_T : np.ndarray, shape (n_components, n_species)
        Contiguous transpose of S used for log10 speciation evaluation.
    log_k : np.ndarray, shape (n_species,)
        Thermodynamic log10 formation constants for all liquid and resin species.
    z : np.ndarray, shape (n_species,)
        Formal ionic/site charges for all liquid and resin species.
    n_species : int
        Total number of stoichiometric chemical species across both phases.
    idx_liq_start, idx_liq_end : int
        Start (0) and end slice indices for liquid-phase species in S, log_k, z.
    idx_res_start, idx_res_end : int
        Start and end slice indices for resin-phase species in S, log_k, z.
    S_liq : np.ndarray, shape (idx_liq_end, n_components)
        Liquid-phase submatrix of S.
    S_res : np.ndarray, shape (n_res_species, n_components)
        Resin-phase submatrix of S.
    z_liq : np.ndarray, shape (idx_liq_end,)
        Formal charges of liquid-phase species.
    z_res : np.ndarray, shape (n_res_species,)
        Formal charges of resin-phase species.
    davies_multiplier : np.ndarray, shape (idx_liq_end,)
        Precomputed Delta(z^2) activity-correction multipliers for all
        liquid-phase species (including water autoionization for OH-).
    """

    def __init__(self, buffer_data, acidic_pkas, basic_pkas, resin_sites, resin_type='CEX', davies=False):
        """
        Initialize the coupled liquid/resin chemical system and build all
        stoichiometric and thermodynamic lookup arrays.

        Parameters
        ----------
        buffer_data : list of dict
            Buffer definitions, each containing:
            - "name"   : str, buffer identifier
            - "pKas"   : list of float, thermodynamic pKa values
            - "charge" : int or float, formal charge of the fully deprotonated base
        acidic_pkas : list of list of float
            Per-protein sequences of acidic residue pKa values (one inner list
            per protein species; inner lists may differ in length).
        basic_pkas : list of list of float
            Per-protein sequences of basic residue pKa values (one inner list
            per protein species; inner lists may differ in length).
        resin_sites : list of dict
            Ionizable resin site definitions, each containing "pka" (float)
            and "capacity" (float, in mol/L particle volume).
        resin_type : str, optional
            Ion-exchange resin mode: "CEX" (cation exchange) or "AEX" (anion
            exchange), case-insensitive (default: "CEX").
        davies : bool, optional
            Whether to enable Davies ionic-strength activity corrections
            during DAE residual evaluations (default: False).
        """
        self.pKw = 14.0
        self.resin_sites = resin_sites  # Contains site names, pKas, and ionic capacities
        self.Lambda = np.ascontiguousarray([site["capacity"] for site in self.resin_sites], dtype=np.float64)
        self.resin_type = resin_type.upper()
        self.davies = davies

        # Sort Buffer pKas Basic -> Acidic
        # Store the list of buffer dictionaries directly
        self.buffers = buffer_data

        self.n_buffers = len(self.buffers)
        self.n_resin_sites = len(resin_sites)

        # Base components: [H+, Na+, Cl-] + [Buffer_1, Buffer_2, ...] + [Resin_Site_1, Resin_Site_2, ...] + [Donnan_Psi]
        self.n_components = 3 + self.n_buffers + self.n_resin_sites + 1
        self.donnan_idx = self.n_components - 1

        # --- Numpy 2D Array Conversion (Eliminates Typed List Boundary Overhead) ---
        self.acidic_pkas = np.ascontiguousarray(self._pad_protein_pkas(acidic_pkas))
        self.basic_pkas = np.ascontiguousarray(self._pad_protein_pkas(basic_pkas))

        self._build_matrices()

    @staticmethod  # Doesn't need self
    def _pad_protein_pkas(pka_list):
        """
        Pad per-protein residue pKa sequences with NaN into a uniform 2D array.

        This is for protein residue pKas only -- not buffer or resin pKas.

        Parameters
        ----------
        pka_list : list of array-like
            Sequence of 1D pKa collections, one per protein species.

        Returns
        -------
        padded : np.ndarray of float64, shape (n_proteins, max_len)
            2D array right-padded with np.nan to the longest sequence length
            (returns shape (0, 0) if pka_list is empty).
        """
        if not pka_list:
            return np.zeros((0, 0), dtype=np.float64)
        max_len = max(len(p) for p in pka_list)
        if max_len == 0:
            return np.zeros((len(pka_list), 0), dtype=np.float64)

        padded = np.full((len(pka_list), max_len), np.nan, dtype=np.float64)
        for i, p in enumerate(pka_list):
            padded[i, :len(p)] = p
        return padded

    def _build_matrices(self):
        """
        Construct contiguous Stoichiometry (S, S_T, S_liq, S_res), cumulative
        LogK (log_k), formal charge (z, z_liq, z_res), Davies multipliers
        (davies_multiplier), and species_names arrays for both phases.
        """
        # --- 1. Define Components ---
        # Fixed Order: [H+, Na+, Cl-, Buffer_Base_1, Buffer_Base_2, ..., Resin_Site_1, Resin_Site_2, ..., Donnan_Psi]

        # --- 2. Build Liquid Phase Matrices ---
        # Initialize rows dynamically based on n_components
        row_H = [0] * self.n_components
        row_H[0] = 1  # H+

        row_OH = [0] * self.n_components
        row_OH[0] = -1  # OH-

        row_Na = [0] * self.n_components
        row_Na[1] = 1  # Na+

        row_Cl = [0] * self.n_components
        row_Cl[2] = 1  # Cl-

        s_rows = [row_H, row_OH, row_Na, row_Cl]

        lk_vals = [0, -self.pKw, 0, 0]
        z_vals = [1, -1, 1, -1]
        self.species_names = ["H+", "OH-", "Na+", "Cl-"]

        for buf_idx, buf in enumerate(self.buffers):
            buf_col = 3 + buf_idx

            # Buffer Base Row
            row_Buf = [0] * self.n_components
            row_Buf[buf_col] = 1  # Buffer Base
            s_rows.append(row_Buf)

            lk_vals.append(0)  # LogK for base form is 0
            z_vals.append(buf['charge'])  # Charge of the buffer base
            self.species_names.append(f"{buf['name']}_Base")

            # Buffer Species (Protonation Steps)
            buf_pkas = sorted(buf['pKas'], reverse=True)
            current_cumulative_logk = 0
            current_charge = buf['charge']

            for i, pka in enumerate(buf_pkas):  # Need to call pKas for this specific buffer
                protons = i + 1
                current_cumulative_logk += pka
                current_charge += 1

                buf_row = [0] * self.n_components
                buf_row[0] = protons
                buf_row[buf_col] = 1
                s_rows.append(buf_row)

                lk_vals.append(current_cumulative_logk)
                z_vals.append(current_charge)
                self.species_names.append(f"H{protons}{buf['name']}")

        n_liq_species = len(s_rows)

        # --- 3. Build Solid Phase Matrices (Dynamic Partitioning) ---
        q_s_rows = []
        q_lk_vals = []
        q_z_vals = []
        q_species_names = []

        # A. Partition Mobile Ions into Resin
        for i in range(n_liq_species):
            z = z_vals[i]
            if (self.resin_type == 'CEX' and z > 0) or (self.resin_type == 'AEX' and z < 0):
                q_row = list(s_rows[i])
                q_row[self.donnan_idx] = z

                q_s_rows.append(q_row)
                q_lk_vals.append(lk_vals[i])
                q_z_vals.append(z)
                q_species_names.append(f"q{self.species_names[i]}")

        # B. Intrinsic Resin Binding Sites
        base_resin_col = 3 + self.n_buffers

        if self.resin_type == 'CEX':
            for site_idx, site in enumerate(self.resin_sites):
                col_idx = base_resin_col + site_idx  # Component column of stoichiometry matrix for this specific site

                # Deprotonated form (qR-) -- Negatively-charged
                r_deprot = [0] * self.n_components
                r_deprot[col_idx] = 1
                # add to q_s_rows, set log_k = 0, charge = -1
                q_s_rows.append(r_deprot)
                q_lk_vals.append(0)
                q_z_vals.append(-1)
                q_species_names.append(f"qR{site_idx}")

                # Protonated form (qRH) -- Neutral
                r_prot = [0] * self.n_components
                r_prot[0] = 1                # Uses H+
                r_prot[col_idx] = 1          # Uses Site
                r_prot[self.donnan_idx] = 1  # Carries Donnan charge +1
                # add to q_s_rows, set log_k = site['pka'], charge = 0
                q_s_rows.append(r_prot)
                q_lk_vals.append(site['pka'])
                q_z_vals.append(0)
                q_species_names.append(f"qR{site_idx}H")

        elif self.resin_type == 'AEX':
            for site_idx, site in enumerate(self.resin_sites):
                col_idx = base_resin_col + site_idx  # Component column for this specific site

                # Deprotonated form (qR) -- Neutral
                r_deprot = [0] * self.n_components
                r_deprot[col_idx] = 1
                # add to q_s_rows, set log_k = 0, charge = 0 for the deprotonated form
                q_s_rows.append(r_deprot)
                q_lk_vals.append(0)
                q_z_vals.append(0)
                q_species_names.append(f"qR{site_idx}")

                # Protonated form (qRH) -- Positively-charged
                r_prot = [0] * self.n_components
                r_prot[0] = 1                # Uses H+
                r_prot[col_idx] = 1          # Uses Site
                r_prot[self.donnan_idx] = 1  # Donnan factor for H+ (+1)
                # add to q_s_rows, set log_k = site['pka'], charge = 1
                q_s_rows.append(r_prot)
                q_lk_vals.append(site['pka'])
                q_z_vals.append(1)
                q_species_names.append(f"qR{site_idx}H")

        # --- 4. Combine and Convert to Numpy Contiguous Arrays ---
        s_rows.extend(q_s_rows)
        lk_vals.extend(q_lk_vals)
        z_vals.extend(q_z_vals)
        self.species_names.extend(q_species_names)

        # Enforce memory contiguity for maximum Numba math speed
        self.S = np.ascontiguousarray(np.array(s_rows, dtype=np.float64))
        self.S_T = np.ascontiguousarray(self.S.T)  # Pre-transpose
        self.log_k = np.ascontiguousarray(np.array(lk_vals, dtype=np.float64))
        self.z = np.ascontiguousarray(np.array(z_vals, dtype=np.float64))

        self.n_species = len(self.S)

        self.idx_liq_start = 0
        self.idx_liq_end = n_liq_species
        self.idx_res_start = n_liq_species
        self.idx_res_end = self.n_species

        self.S_liq = np.ascontiguousarray(self.S[:self.idx_liq_end, :])
        self.S_res = np.ascontiguousarray(self.S[self.idx_res_start:, :])

        self.z_liq = np.ascontiguousarray(self.z[:self.idx_liq_end])
        self.z_res = np.ascontiguousarray(self.z[self.idx_res_start:])

        # --- 5. Precompute Davies Activity Multipliers ---
        # Components order matches s_rows: [H+, Na+, Cl-, Buffer_Bases, Resin_Sites..., Donnan_Psi]
        z_components = np.zeros(self.n_components, dtype=np.float64)
        z_components[0] = 1.0   # H+
        z_components[1] = 1.0   # Na+
        z_components[2] = -1.0  # Cl-
        for buf_idx, buf in enumerate(self.buffers):
            z_components[3 + buf_idx] = buf['charge']  # Buffer_Base charge

        # Delta z^2 = z_species^2 - sum(Stoichiometry * z_components^2)
        # Correctly shifts buffer pKas and water autoionization (Kw for OH-)
        delta_z2 = self.z[:self.idx_liq_end]**2 - np.sum(
            self.S[:self.idx_liq_end] * (z_components**2), axis=1
        )
        self.davies_multiplier = np.ascontiguousarray(delta_z2, dtype=np.float64)

    def compute_chemistry_residuals(self, log_comp_matrix, q_matrix, cp_matrix, sim):
        """
        Evaluate local chemical equilibrium residuals and equilibrium
        adsorbed/pore concentrations across all spatial nodes via Numba.

        Dispatches the precomputed stoichiometric matrices, Davies activity
        multipliers, and packed simulation parameters to
        get_all_column_residuals_jit().

        Parameters
        ----------
        log_comp_matrix : np.ndarray, shape (num_nodes, n_components)
            Current IDA guesses for log10 chemical components at each node:
            [log10(H+), log10(Na+), log10(Cl-), log10(Buffer_bases...),
             log10(Resin_sites...), log10(Donnan_ratio)].
        q_matrix : np.ndarray, shape (num_nodes, n_ions + n_proteins)
            Current adsorbed concentrations at each node (mol/L particle for
            ions [0:n_ions]; mg/mL particle for proteins [n_ions:]).
        cp_matrix : np.ndarray, shape (num_nodes, n_ions + n_proteins)
            Current pore liquid concentrations at each node (mol/L pore for
            ions [0:n_ions]; mg/mL pore for proteins [n_ions:]).
        sim : ChromatographySimulation
            Prepared simulation instance providing Ep, MW (kDa), n_ions,
            and isotherm_jit_args.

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
            Equilibrium pore-phase concentrations (mg/mL) for each protein
            species evaluated from the active adsorption isotherm.
        """
        MW_gmol = sim.MW * 1000  # Convert kDa to g/mol for molar calculations

        # Davies constants (water at 25 deg C)
        A_davies, b_davies = 0.5114, 0.1

        # --- Delegate to the Vectorized Numba Column Loop ---
        return get_all_column_residuals_jit(
            log_comp_matrix, sim.Ep, q_matrix, cp_matrix,
            self.log_k, self.S_liq, self.S_res, self.S_T, self.z_liq, self.z_res,
            self.acidic_pkas, self.basic_pkas,
            self.idx_liq_end, self.idx_res_start,
            self.n_components, sim.n_ions, self.resin_type, self.n_resin_sites,
            self.davies, A_davies, b_davies, self.davies_multiplier,
            MW_gmol, self.Lambda,
            *sim.isotherm_jit_args,
        )
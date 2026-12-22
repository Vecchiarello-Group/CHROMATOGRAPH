# jac_sparsity.py
"""
jac_sparsity.py
---------------
Jacobian sparsity pattern generator for the pseudo-2D General Rate Model
chromatography DAE system.

This module provides build_jac_sparsity(), which constructs the structural
non-zero pattern of the combined DAE Jacobian matrix

    J = dF/dy + alpha * dF/d(dy/dt)

in Compressed Sparse Row (CSR) format for SUNDIALS IDA (via SUNDAE). Supplying
this sparsity pattern enables graph-coloring finite-difference Jacobian
evaluation and sparse linear solves, dramatically reducing residual calls per
Jacobian assembly compared to dense finite differences.

State Vector Layout (Fortran / Column-Major Flattening, order='F')
------------------------------------------------------------------
All 3D and 2D arrays are flattened in Fortran order so axial index z varies
fastest, radial shell index r second, and species/component index slowest:

    y = [q_all, cp_all, cm_all, log_comp_all]

- q_all        : shape (nax, nrad, n_species)  -> offset 0
- cp_all       : shape (nax, nrad, n_species)  -> offset q_size
- cm_all       : shape (nax, n_species)        -> offset q_size + cp_size
- log_comp_all : shape (nax, nrad, n_log)      -> offset q_size + cp_size + cm_size

Coupling Structure Encoded
--------------------------
1. Local Node Coupling (at each (z, r)):
   - Solid-phase residuals (q) couple with all local species in q and cp and
     all local equilibrium components in log_comp (via pH, ionic strength,
     Donnan partitioning, and competitive adsorption isotherms).
   - Pore-phase residuals (cp) couple with local q (via dq/dt) and local cp.
   - Chemical equilibrium residuals (log_comp) couple with all local log_comp,
     q, and cp variables.
2. Radial Pore Diffusion Coupling (for each species s1):
   - Nearest-neighbor shells (r - 1, r, r + 1) in cp, plus boundary coupling
     to bulk mobile phase cm(z, s1) at the outer bead shell r = nrad - 1.
3. Axial Mobile-Phase Coupling (for each species s1):
   - 6-point WENO5 upwind convection stencil [z - 3 .. z + 2] in cm (a valid
     superset of both WENO5 and BFD stencils) plus radial bead mass-transfer
     coupling to q(z, 0..nrad-1, s1) and cp(z, 0..nrad-1, s1).
"""

import numpy as np
import scipy.sparse as sp


def build_jac_sparsity(sim):
    """
    Build the DAE Jacobian sparsity matrix for the pseudo-2D column model.

    Accounts for both state (y) and time-derivative (dy/dt) dependencies across
    all residual equations in column_dae_residuals(), returning a SciPy CSR
    pattern matrix suitable for SUNDAE/IDA's sparse Jacobian solver.

    Parameters
    ----------
    sim : ChromatographySimulation
        Prepared simulation instance providing grid dimensions (nax, nrad),
        total species count (n_species), and chemical equilibrium component
        count (ph_solver.n_components).

    Returns
    -------
    J_csr : scipy.sparse.csr_matrix of int, shape (total_size, total_size)
        Binary (0/1) Compressed Sparse Row matrix marking all potentially
        non-zero entries in dF/dy + alpha * dF/d(dy/dt), where
        total_size = (2 * n_species + n_log) * nax * nrad + n_species * nax.
    """
    # 1. Extract dimensions
    nax = sim.nax
    nrad = sim.nrad
    n_species = sim.n_species
    n_log = sim.ph_solver.n_components  # Number of components in log_comp

    # 2. Calculate offset boundaries for the 1D state vector
    q_size = nax * nrad * n_species
    cp_size = nax * nrad * n_species
    cm_size = nax * n_species
    log_comp_size = nax * nrad * n_log

    total_size = q_size + cp_size + cm_size + log_comp_size

    q_offset = 0
    cp_offset = q_size
    cm_offset = q_size + cp_size
    log_offset = q_size + cp_size + cm_size

    # Helper functions for Fortran ('F') order 1D indexing
    def idx_q(z, r, s):
        return q_offset + z + r * nax + s * nax * nrad

    def idx_cp(z, r, s):
        return cp_offset + z + r * nax + s * nax * nrad

    def idx_cm(z, s):
        return cm_offset + z + s * nax

    def idx_log(z, r, c):
        return log_offset + z + r * nax + c * nax * nrad

    # 3. Initialize the sparse matrix (LIL is fastest for construction)
    J = sp.lil_matrix((total_size, total_size), dtype=int)

    # 4. Map the dependencies looping over the spatial grid
    for z in range(nax):
        for r in range(nrad):

            # --- Local Chemistry, Binding, and pH Coupling ---
            for s1 in range(n_species):
                row_q = idx_q(z, r, s1)
                row_cp = idx_cp(z, r, s1)

                for s2 in range(n_species):
                    col_q = idx_q(z, r, s2)
                    col_cp = idx_cp(z, r, s2)

                    # q residuals depend on local q and cp (all species)
                    J[row_q, col_q] = 1
                    J[row_q, col_cp] = 1

                    # cp residuals depend on local cp, AND the y' of q (dq_dt)
                    J[row_cp, col_q] = 1
                    J[row_cp, col_cp] = 1

                for c in range(n_log):
                    col_log = idx_log(z, r, c)
                    # q residuals heavily depend on pH / chemistry
                    J[row_q, col_log] = 1
                    J[row_cp, col_log] = 1

                # Radial Diffusion in dcp/dt (same species only, spatial neighbors)
                if r > 0:
                    J[row_cp, idx_cp(z, r - 1, s1)] = 1
                if r < nrad - 1:
                    J[row_cp, idx_cp(z, r + 1, s1)] = 1
                # Boundary Condition: cp at the outer radius couples with cm
                if r == nrad - 1:
                    J[row_cp, idx_cm(z, s1)] = 1

            # --- Chemistry Residuals (log_comp) ---
            for c1 in range(n_log):
                row_log = idx_log(z, r, c1)

                # Chemistry balances depend on all local log_comp variables
                for c2 in range(n_log):
                    J[row_log, idx_log(z, r, c2)] = 1

                # Chemistry balances depend on all local q and cp variables
                for s in range(n_species):
                    J[row_log, idx_q(z, r, s)] = 1
                    J[row_log, idx_cp(z, r, s)] = 1

        # --- Mobile Phase Convection and Sink ---
        for s1 in range(n_species):
            row_cm = idx_cm(z, s1)

            # Convection (WENO5 Stencil) - Same species only
            J[row_cm, idx_cm(z, s1)] = 1
            if z > 0:
                J[row_cm, idx_cm(z - 1, s1)] = 1
            if z > 1:
                J[row_cm, idx_cm(z - 2, s1)] = 1
            if z > 2:
                J[row_cm, idx_cm(z - 3, s1)] = 1
            if z < nax - 1:
                J[row_cm, idx_cm(z + 1, s1)] = 1
            if z < nax - 2:
                J[row_cm, idx_cm(z + 2, s1)] = 1

            # Mass Transfer Sink
            # cm depends on yd of q and yd of cp for this specific species across all r
            for r in range(nrad):
                J[row_cm, idx_q(z, r, s1)] = 1
                J[row_cm, idx_cp(z, r, s1)] = 1

    # Convert sparse Jacobian structure for SUNDAE
    return J.tocsr()
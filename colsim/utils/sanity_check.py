# sanity_check.py
"""
sanity_check.py
---------------
Post-simulation global mass conservation check for 1D/pseudo-2D General Rate
Model chromatography simulations.

This module provides perform_mass_balance_check(), which verifies global mole
conservation for all ionic/buffer species (in mmol) and global mass
conservation for all protein species (in mg) across the entire simulation time
span:

    Accumulation_Initial + Injected_In = Eluted_Out + Accumulation_Final

Methodology
-----------
1. Macroscopic Volume Decomposition:
   Each axial slice (volume V_slice = V_col / nax) is partitioned into:
   - Bulk mobile phase : V_bulk_slice  = V_slice * Ee
   - Bead volume       : V_beads_slice = V_slice * (1 - Ee)
   - Intraparticle pore: V_pore_slice  = V_beads_slice * Ep
   Radial shell fractions (shell_volumes / shell_volsum) distribute V_beads_slice
   and V_pore_slice across the nrad spherical shells in each axial slice.
2. Spatial Inventory (t = 0 and t = t_final):
   Integrates solid/adsorbed phase (q), pore liquid phase (cp), and bulk
   mobile phase (cm) inventories across all axial and radial nodes.
3. Time-Integrated Boundary Fluxes:
   Integrates inlet concentrations c_inlet(t) and outlet mobile-phase
   concentrations cm(z = L, t) over solution.t using composite Simpson's rule
   (scipy.integrate.simpson) multiplied by volumetric flow rate Q_mL_s.
4. Percent Recovery Check:
   Computes % Recovery = 100 * (Out + Final) / (In + Initial) for every salt
   ion, buffer, and protein species, flagging any deviation > 1.0% (when
   expected total > 1e-8).

Unit Conventions
----------------
- Ion / buffer concentrations (q, cp, cm, c_in) : mol/L (= mmol/mL)
- Protein concentrations (q, cp, cm, c_in)      : mg/mL
- Column and slice volumes                      : cm^3 (= mL)
- Volumetric flow rate Q_mL_s                   : mL/s (= cm^3/s)
- Time (solution.t)                             : s
- Integrated ion/buffer quantities              : mmol
- Integrated protein quantities                 : mg
"""

import numpy as np
from scipy.integrate import simpson


def perform_mass_balance_check(solution, sim, run_id="default_run"):
    """
    Perform a global mass-balance conservation check across the completed
    chromatography simulation and print per-species percent recoveries.

    Evaluates:
        Mass_In + Mass_Initial = Mass_Out + Mass_Final
    in mmol for salt and buffer species and in mg for protein species, printing
    warnings whenever percent recovery deviates from 100% by more than 1.0%
    (for species with total expected amount > 1e-8).

    Parameters
    ----------
    solution : OdeResult or solver solution object
        Completed time-integration result with attributes:
        - t : np.ndarray, shape (n_times,), solution time points in seconds (s).
        - y : np.ndarray, shape (n_states, n_times), state trajectory in
              Fortran (order='F') layout [q_all, cp_all, cm_all, log_comp_all].
    sim : ChromatographySimulation
        Prepared simulation instance providing grid dimensions (nax, nrad),
        species counts (n_ions, n_buffers, n_proteins, n_species), state block
        sizes (q_size, cp_size, cm_size), geometry and porosities (col_vol,
        Ep, Ee, shell_volumes, shell_volsum), flow_rate, and gradient_manager.
    run_id : str, optional
        Label prefixed to every console output line to identify the run in
        batch logs (default: "default_run").

    Returns
    -------
    None
        Results and imbalance warnings are printed directly to stdout.

    Notes
    -----
    Assumes the column contains zero protein at t = 0 (so total expected
    protein mass equals mass_in).
    """
    print(f"\n[{run_id}] --- Mass Balance Check ---", flush=True)

    # --- 0. Unpack Parameters from Class ---
    nax, nrad = sim.nax, sim.nrad

    # n_ions contains both salts and buffers
    # We use n_buffers to separate them appropriately to avoid double counting.
    n_ions_total = sim.n_ions
    n_buffers = getattr(sim, 'n_buffers', 1)
    n_salts = n_ions_total - n_buffers

    n_proteins = sim.n_proteins
    n_species = sim.n_species

    # Get Geometric/Flow parameters
    col_vol = sim.col_vol
    Ep = sim.Ep
    Ee = sim.Ee

    # Calculate Volumetric Flow Rate (mL/s)
    Q_mL_s = sim.Q

    # Use class attributes for sizing
    q_size = sim.q_size
    cp_size = sim.cp_size
    cm_size = sim.cm_size

    # --- Scale single-bead shells to macroscopic axial slices ---
    v_slice_total = col_vol / nax
    v_bulk_slice = v_slice_total * Ee
    v_beads_slice = v_slice_total * (1.0 - Ee)

    # v_solid_total_slice = v_beads_slice * (1.0 - Ep)
    v_pore_total_slice = v_beads_slice * Ep

    shell_volume_fractions = sim.shell_volumes / sim.shell_volsum

    v_particle_shell_slice = shell_volume_fractions * v_beads_slice  # Particle volume per shell
    # v_solid_shell_slice = shell_volume_fractions * v_solid_total_slice
    v_pore_shell_slice = shell_volume_fractions * v_pore_total_slice

    # --- 1. Calculate Initial Equilibrated Mass (mg/mmol) ---
    q_initial = solution.y[0:q_size, 0].reshape((nax, nrad, n_species), order='F')
    cp_initial = solution.y[q_size : q_size + cp_size, 0].reshape((nax, nrad, n_species), order='F')
    cm_initial = solution.y[q_size + cp_size : q_size + cp_size + cm_size, 0].reshape((nax, n_species), order='F')

    moles_initial = np.zeros(n_ions_total)

    for j in range(n_ions_total):
        mol_solid = np.sum(q_initial[:, :, j] * v_particle_shell_slice[np.newaxis, :])  # q is defined as mol/L particle
        mol_pore = np.sum(cp_initial[:, :, j] * v_pore_shell_slice[np.newaxis, :])
        mol_bulk = np.sum(cm_initial[:, j]) * v_bulk_slice
        moles_initial[j] = mol_solid + mol_pore + mol_bulk

    # --- 2. Calculate Mass IN (mg/mmol) ---
    inlet_all = sim.gradient_manager.get_inlet_at_time(solution.t)  # shape (n_times, n_species)

    c_in_non_protein_true = inlet_all[:, :n_ions_total].T
    c_in_prot_true = inlet_all[:, n_ions_total:].T

    moles_in = simpson(y=c_in_non_protein_true, x=solution.t, axis=1) * Q_mL_s
    mass_in = simpson(y=c_in_prot_true, x=solution.t, axis=1) * Q_mL_s

    # --- 3. Calculate Mass OUT (mg/mmol) ---
    cm_soln_3d = solution.y[q_size + cp_size : q_size + cp_size + cm_size, :].reshape((nax, n_species, len(solution.t)), order='F')
    c_out = cm_soln_3d[-1, :, :]

    integral_c_out_dt = simpson(y=c_out, x=solution.t, axis=1)  # Sum up everything that left the column during the entire simulation
    moles_out = integral_c_out_dt[:n_ions_total] * Q_mL_s
    mass_out = integral_c_out_dt[n_ions_total:] * Q_mL_s

    # --- 4. Calculate Final Mass ACCUMULATED (mg/mmol) ---
    q_final = solution.y[0:q_size, -1].reshape((nax, nrad, n_species), order='F')
    cp_final = solution.y[q_size : q_size + cp_size, -1].reshape((nax, nrad, n_species), order='F')
    cm_final = solution.y[q_size + cp_size : q_size + cp_size + cm_size, -1].reshape((nax, n_species), order='F')

    moles_final = np.zeros(n_ions_total)
    mass_final = np.zeros(n_proteins)

    for j in range(n_ions_total):
        mol_solid = np.sum(q_final[:, :, j] * v_particle_shell_slice[np.newaxis, :])  # q is defined as mol/L particle
        mol_pore = np.sum(cp_final[:, :, j] * v_pore_shell_slice[np.newaxis, :])      # Cp is defined as mol/L pore phase
        mol_bulk = np.sum(cm_final[:, j]) * v_bulk_slice                              # Cm is defined as mol/L mobile phase
        moles_final[j] = mol_solid + mol_pore + mol_bulk

    for i in range(n_proteins):
        prot_idx = n_ions_total + i
        m_solid = np.sum(q_final[:, :, prot_idx] * v_particle_shell_slice[np.newaxis, :])
        m_pore = np.sum(cp_final[:, :, prot_idx] * v_pore_shell_slice[np.newaxis, :])
        m_bulk = np.sum(cm_final[:, prot_idx]) * v_bulk_slice
        mass_final[i] = m_solid + m_pore + m_bulk

    # --- 5. Check Conservation ---
    total_moles_expected = moles_in + moles_initial
    total_moles_actual = moles_out + moles_final

    total_mass_expected = mass_in
    total_mass_actual = mass_out + mass_final

    with np.errstate(divide='ignore', invalid='ignore'):
        solute_recovery = (total_moles_actual / total_moles_expected) * 100
        solute_recovery = np.nan_to_num(solute_recovery, nan=0.0)

        protein_recovery = (total_mass_actual / total_mass_expected) * 100
        protein_recovery = np.nan_to_num(protein_recovery, nan=0.0)

    print(f"[{run_id}] " + "-" * 30, flush=True)

    # We now loop cleanly without indexing out of bounds
    for j in range(n_salts):
        print(f"[{run_id}] Ion {j+1} Recovery: {solute_recovery[j]:.2f}%", flush=True)
        if abs(100 - solute_recovery[j]) > 1.0 and total_moles_expected[j] > 1e-8:
            print(f"[{run_id}]  ⚠️ WARNING: Mass imbalance detected for ion {j+1}!", flush=True)

    for k in range(n_buffers):
        buf_idx = n_salts + k
        print(f"[{run_id}] Buffer {k+1} Recovery: {solute_recovery[buf_idx]:.2f}%", flush=True)
        if abs(100 - solute_recovery[buf_idx]) > 1.0 and total_moles_expected[buf_idx] > 1e-8:
            print(f"[{run_id}]  ⚠️ WARNING: Mass imbalance detected for buffer {k+1}!", flush=True)

    for i in range(n_proteins):
        print(f"[{run_id}] Protein {i+1} Recovery: {protein_recovery[i]:.2f}%", flush=True)
        if abs(100 - protein_recovery[i]) > 1.0 and total_mass_expected[i] > 1e-8:
            print(f"[{run_id}]  ⚠️ WARNING: Mass imbalance detected for Protein {i+1}!", flush=True)

    print(f"[{run_id}] " + "-" * 30, flush=True)
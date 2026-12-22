# pdes_DAE.py
"""
pdes_DAE.py
-----------
Implicit Differential-Algebraic Equation (DAE) residual evaluation for a
pseudo-2D General Rate Model (1D axial column + 1D spherical radial pore
diffusion) with coupled buffer/resin/protein equilibria.

This module provides column_dae_residuals(), which is called by the SUNDIALS
IDA solver at every integration step and numerical Jacobian perturbation to
evaluate F(t, y, dy/dt) = 0 across all axial nodes, radial shells, tracked
species, and algebraic chemical equilibrium components.

Governing Equations
-------------------
1. Chemical Equilibrium & Isotherm Algebraic Equations (at each (z, r) node):
   Evaluated by sim.ph_solver.compute_chemistry_residuals() for log10
   equilibrium components (H+, Na+, Cl-, buffer bases, resin sites, Donnan
   ratio), yielding equilibrium adsorbed ions q_star and liquid-side protein
   equilibrium concentrations cp_star.

2. Solid / Adsorbed Phase (q):
   - Ions (0 .. n_ions - 1)             : Instantaneous algebraic equilibrium
         q - q_star = 0
   - Proteins (n_ions .. n_species - 1) : Liquid-film Linear Driving Force
     (LDF) kinetics when sim.protein_binding is True, or zero rate when False:
         dq/dt - k_LDF * (cp - cp_star) = 0

3. Intraparticle Pore Phase (cp):
   Spherical pore diffusion coupled with adsorption accumulation:
         dcp/dt - (1 / Ep) * d2cdr2(cp, cm) + (1 / Ep) * dq/dt = 0

4. Bulk Mobile Phase (cm):
   Axial convection (BFD or WENO5; axial dispersion neglected) coupled with
   volume-averaged bead mass-transfer accumulation:
         dcm/dt - [ -v_int * dcm/dz - ((1 - Ee) / Ee) * mass_transfer_flux ] = 0
   where:
         mass_transfer_flux = Ep * <dcp/dt>_bead + <dq/dt>_bead

State Vector Layout (Fortran / Column-Major Flattening, order='F')
------------------------------------------------------------------
    y  = [q_all, cp_all, cm_all, log_comp_all]
    yd = [dq_all_dt, dcp_all_dt, dcm_all_dt, dlog_comp_all_dt]

- q_all        : shape (nax, nrad, n_species)
- cp_all       : shape (nax, nrad, n_species)
- cm_all       : shape (nax, n_species)
- log_comp_all : shape (nax, nrad, n_components)

Unit Conventions
----------------
- q (adsorbed/solid phase) : mol/L particle volume (ions) or mg/mL particle volume (proteins)
- cp (pore liquid phase)   : mol/L pore volume (ions) or mg/mL pore volume (proteins)
- cm (bulk mobile phase)   : mol/L mobile volume (ions) or mg/mL mobile volume (proteins)
- t                        : s
- delta_z, delta_r         : cm
- interstitial_v           : cm/s
- k_LDF                    : 1/s
"""

import numpy as np
from utils.dcdz_BFD import dcdz
from utils.dcdz_WENO5 import dcdz_WENO5
from utils.d2cdr2 import d2cdr2


def column_dae_residuals(t, y, yd, sim):
    """
    Evaluate the complete implicit DAE residual vector F(t, y, dy/dt) = 0
    for the 1D axial / 1D spherical radial chromatography column model.

    Unpacks the monolithic state and time-derivative vectors in Fortran
    (order='F') layout, evaluates coupled buffer/resin/isotherm algebraic
    equilibria, computes LDF adsorption, spherical pore diffusion, and axial
    convection residuals, and returns the concatenated residual vector.

    Parameters
    ----------
    t : float
        Current simulation time in seconds (s).
    y : np.ndarray, shape (n_states,)
        Current monolithic state vector [q_all, cp_all, cm_all, log_comp_all].
    yd : np.ndarray, shape (n_states,)
        Current time-derivative vector dy/dt supplied by SUNDIALS IDA
        (entries corresponding to algebraic variables are unused).
    sim : ChromatographySimulation
        Prepared simulation instance providing grid geometry (nax, nrad,
        delta_z, delta_r, shell_volumes, shell_volsum), phase porosities
        (Ep, Ee), interstitial velocity (interstitial_v), species counts and
        diffusivities (n_species, n_ions, n_proteins, De_all_species),
        isotherm/binding settings (protein_binding, k_LDF), discretization
        mode ("BFD" or "WENO5"), gradient_manager, ph_solver, and progress-
        tracking attributes (_highest_t_reached, _last_print_time,
        _print_interval, t_final).

    Returns
    -------
    all_residuals : np.ndarray, shape (n_states,)
        Flattened residual vector ordered identically to y:
        [q_residuals, cp_residuals, cm_residuals, log_comp_residuals].
        All entries equal 0.0 when (t, y, yd) satisfies the DAE system.
    """
    # --- -1. Progress Tracking ---
    if t < sim._highest_t_reached - 1.0:
        percent = (t / sim.t_final) * 100
        print(f"    [!] Step rejected. IDA Backtracking to {t:.1f} s ({percent:.1f}%)")
        sim._highest_t_reached = t
        sim._last_print_time = t
    elif t - sim._last_print_time >= sim._print_interval:
        percent = (t / sim.t_final) * 100
        print(f" >  Time: {t:.1f} s ({percent:.1f}%)")
        sim._last_print_time = t
        sim._highest_t_reached = t

    # --- 0. Unpack Parameters ---
    nrad, nax = sim.nrad, sim.nax
    delta_z, delta_r = sim.delta_z, sim.delta_r
    n_species, n_ions, n_proteins = sim.n_species, sim.n_ions, sim.n_proteins  # Total tracked components (Ions + Proteins)
    Ep, Ee = sim.Ep, sim.Ee
    interstitial_v = sim.interstitial_v

    shell_vols = sim.shell_volumes
    # solid_vols = sim.solid_phase_shell_volumes
    # pore_vols = sim.pore_phase_shell_volumes

    n_components = sim.ph_solver.n_components  # Dynamically fetch the component count

    # Sizing partitions
    # n_species = Total_Na, Total_Cl, Total_Buf1, Total_Buf2, ..., Protein1, Protein2, ...
    q_size = sim.nax * sim.nrad * n_species
    cp_size = sim.nax * sim.nrad * n_species
    cm_size = sim.nax * n_species
    # log_comp_size = sim.nax * sim.nrad * n_components

    # --- 1. Unpack Full State Vectors (y and yd) ---
    q_all = y[0 : q_size]
    cp_all = y[q_size : q_size + cp_size]
    cm_all = y[q_size + cp_size : q_size + cp_size + cm_size]
    log_comp_all = y[q_size + cp_size + cm_size :]

    # Read derivatives directly from SUNDIALS input
    dq_all_dt = yd[0 : q_size]
    dcp_all_dt = yd[q_size : q_size + cp_size]
    dcm_all_dt = yd[q_size + cp_size : q_size + cp_size + cm_size]

    # --- 2. Shape for Spatial Calculus ---
    q_3d = q_all.reshape((nax, nrad, n_species), order='F')
    cp_3d = cp_all.reshape((nax, nrad, n_species), order='F')
    cm_3d = cm_all.reshape((nax, n_species), order='F')
    # log_comp_3d = log_comp_all.reshape((nax, nrad, n_components), order='F')

    dq_dt_3d = dq_all_dt.reshape((nax, nrad, n_species), order='F')
    dcp_dt_3d = dcp_all_dt.reshape((nax, nrad, n_species), order='F')
    dcm_dt_3d = dcm_all_dt.reshape((nax, n_species), order='F')

    # Convert 3D grids to flat node arrays for the chemical system
    q_flat_nodes = q_all.reshape((nax * nrad, n_species), order='F')
    cp_flat_nodes = cp_all.reshape((nax * nrad, n_species), order='F')
    log_comp_flat_nodes = log_comp_all.reshape((nax * nrad, n_components), order='F')

    # --- 3. Execute Unified Algebraic Constraint Resolver ---
    log_comp_residuals_flat, q_star_flat, cp_star_flat = sim.ph_solver.compute_chemistry_residuals(
        log_comp_flat_nodes,
        q_flat_nodes,
        cp_flat_nodes,
        sim
    )

    q_star_3d = q_star_flat.reshape((nax, nrad, n_ions), order='F')
    cp_star_3d = cp_star_flat.reshape((nax, nrad, n_proteins), order='F')

    # Formulate the Solid Phase Residuals:
    # - Ions: algebraic equilibrium, Res = q - q*
    # - Proteins: liquid-driving-force LDF kinetics, Res = dq/dt - k_LDF * (cp - cp*)
    # (Assuming sim.k_LDF matches the shape/units of your protein species)
    # Define a massive kinetic rate for instantaneous ion equilibrium
    # k_fast = 1e6  # 1e6 1/s is effectively instantaneous for chromatography timescales

    q_residuals_3d = np.zeros_like(q_3d)

    # For Ions: Maintain algebraic equilibrium (q = q_equilibrium)
    q_residuals_3d[:, :, :n_ions] = q_3d[:, :, :n_ions] - q_star_3d

    # For Ions: Pseudo-kinetic driving force to drop DAE Index
    # Note: This performs roughly the same as the algebraic equilibrium model above (or very slightly slower).
    # I suggest using algebraic equilibrium because it is mathematically simpler and we assume these phenomena are very rapid.
    # However, this functionality is available if it becomes necessary in the future.
    # q_residuals_3d[:, :, :n_ions] = dq_dt_3d[:, :, :n_ions] - k_fast * (q_star_3d - q_3d[:, :, :n_ions])

    # For Proteins: Apply the dynamic LDF kinetics
    # Note: We maintain LDF kinetics for protein because their large size likely limits adsorption rate.
    # k_LDF may come from a paper or be selected by the user to approximate this rate.
    if sim.protein_binding:
        q_residuals_3d[:, :, n_ions:] = dq_dt_3d[:, :, n_ions:] - sim.k_LDF * (cp_3d[:, :, n_ions:] - cp_star_3d)
    else:
        q_residuals_3d[:, :, n_ions:] = dq_dt_3d[:, :, n_ions:]

    # --- 4. Transport Differential Equations ---
    # A. Pore Diffusion
    dcp_diffusion = d2cdr2(cp_3d, cm_3d, nax, nrad, n_species, delta_r, sim.De_all_species) / Ep
    # Pore phase DAE: y' - Diffusion + (1/Ep) * dq/dt = 0
    cp_residuals_3d = dcp_dt_3d - dcp_diffusion + dq_dt_3d / Ep

    # B. Mobile Phase Convection
    c_inlet = sim.gradient_manager.get_inlet_at_time(t)
    if sim.discretization == "BFD":
        convection = -interstitial_v * dcdz(cm_3d, c_inlet, nax, delta_z, n_species)
    elif sim.discretization == "WENO5":
        convection = -interstitial_v * dcdz_WENO5(cm_3d, c_inlet, nax, delta_z)
    else:
        raise ValueError(f"Invalid axial discretization method: {sim.discretization}. Available options are: 'BFD' or 'WENO5'.")

    # Pore and Solid integral averages
    # pore_vols_bc = pore_vols[np.newaxis, :, np.newaxis]
    shell_vols_bc = shell_vols[np.newaxis, :, np.newaxis]

    d_avg_Cp_dt = np.sum(dcp_dt_3d * shell_vols_bc, axis=1) / sim.shell_volsum
    d_avg_q_dt_all = np.sum(dq_dt_3d * shell_vols_bc, axis=1) / sim.shell_volsum

    # General Rate Model Flux (mass transfer into / out of beads)
    mass_transfer_flux = (Ep * d_avg_Cp_dt) + d_avg_q_dt_all

    # Mobile Phase DAE: y' - Convection + External Flux = 0
    cm_residuals_3d = dcm_dt_3d - (convection - (1.0 - Ee) / Ee * mass_transfer_flux)

    # --- 5. Concatenate out to Monolithic Layout ---
    all_residuals = np.concatenate((
        q_residuals_3d.flatten(order='F'),
        cp_residuals_3d.flatten(order='F'),
        cm_residuals_3d.flatten(order='F'),
        log_comp_residuals_flat.flatten(order='F')
    ))

    # Kill script for debugging purposes
    # import sys
    # sys.exit()

    return all_residuals
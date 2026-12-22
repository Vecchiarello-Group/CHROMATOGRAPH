# initial_conditions.py
"""
initial_conditions.py
---------------------
Initialize the state vector, absolute tolerance vector, DAE variable masks,
and inequality constraints for the SUNDIALS/IDA solver, and verify that the
initial state is consistent with the DAE residual function.

This module provides four helper functions called by ChromatographySimulation.run():
1. initialize_state_vector(sim) : Computes a t = 0 equilibrated state vector y0.
2. initialize_atol_vector(sim)  : Builds per-variable absolute tolerances matching y0.
3. test_initialization(sim, y0, yd0) : Evaluates initial DAE residuals and prints
   per-block diagnostics before launching IDA.
4. get_dae_masks(sim)           : Identifies algebraic variable indices and
   non-negativity constraints for IDA.

State Vector Layout (Fortran / Column-Major Flattening, order='F')
------------------------------------------------------------------
All 3D and 2D arrays are flattened with order='F' so spatial axes (axial, then
radial) vary fastest and species/components vary slowest:

    y = [q_all, cp_all, cm_all, log_comp_all]

- q_all        : shape (nax, nrad, n_species) -> size q_size
                 Adsorbed concentrations; ions [0:n_ions] are algebraic,
                 proteins [n_ions:] are differential.
- cp_all       : shape (nax, nrad, n_species) -> size cp_size
                 Pore-phase concentrations (all differential).
- cm_all       : shape (nax, n_species)       -> size cm_size
                 Mobile-phase concentrations (all differential).
- log_comp_all : shape (nax, nrad, n_components)
                 Base-10 log chemical equilibrium components (all algebraic):
                 [H+, Na+, Cl-, Buffer_1..N_buf bases, Resin_site_1..N_sites, Donnan ratio].

Unit Conventions
----------------
- Ion and buffer concentrations (cm, cp, q) : M (mol/L)
- Protein concentrations (cm, cp, q)        : mg/mL (initialized to 0.0 at t = 0)
- log_comp entries                          : log10(M) or log10(dimensionless)
- Time (t_equil)                            : s
"""

import numpy as np

from utils.initial_resin_equilibration import calculate_infinite_bath_equilibrium
from utils.pdes_DAE import column_dae_residuals


def initialize_state_vector(sim):
    """
    Build the initial state vector y0 for a column equilibrated with the
    initial mobile phase buffer at t = 0.

    Populates uniform mobile-phase (cm) and pore-phase (cp) ion/buffer
    concentrations across the column, solves infinite-bath Donnan equilibrium
    to initialize adsorbed ions (q) and resin-site speciation, initializes
    protein concentrations to zero, and constructs consistent log10 algebraic
    component guesses (log_comp).

    Parameters
    ----------
    sim : ChromatographySimulation
        Prepared simulation object (after prepare_simulation() has run),
        providing grid dimensions (nax, nrad, n_species, n_ions, n_salt_ions),
        buf_params, inlet_vectors, inlet_speciations, buffer_system,
        resin_capacities, resin_pkas, resin_type, resin_sites, and ph_solver.

    Returns
    -------
    y0 : np.ndarray, shape (n_states,)
        Flattened initial DAE state vector stacked as
        [q_all, cp_all, cm_all, log_comp_all] using Fortran (order='F')
        memory order.
    """
    print("\n--- Equilibrating Column at t=0 ---")

    # --- Set up Mobile (cm) and Pore (cp) Phases ---
    # Protein slots [n_ions:] remain 0.0 (column starts equilibrated with protein-free buffer)
    cm_init = np.zeros((sim.nax, sim.n_species))
    cp_init = np.zeros((sim.nax, sim.nrad, sim.n_species))

    # 1. Total Inorganic Ions AND Total Buffers
    # sim.inlet_vectors holds [Na+, Cl-, Buf_1_Total, Buf_2_Total, ...]
    initial_mobile_phase_key = list(sim.buf_params.keys())[0]   # Find first mobile phase name (e.g., "Load" or "Equilibration")
    inlet_concs = sim.inlet_vectors[initial_mobile_phase_key]   # Extract the inlet concentrations calculated in prepare_simulation.py
    cm_init[:, :sim.n_ions] = inlet_concs
    cp_init[:, :, :sim.n_ions] = inlet_concs

    print(f"  Initial Mobile Phase Concentrations (cm): {cm_init[0, :]}")
    print(f"  Initial Pore Phase Concentrations (cp): {cp_init[0, 0, :]}")

    # --- Fetch Pre-calculated Speciation for the Initial Phase ---
    initial_speciation = sim.inlet_speciations[initial_mobile_phase_key]  # Previously calculated in prepare_simulation.py
    initial_liq_concs = initial_speciation['liquid_concs_vector']         # Extract the full liquid concentration vector for the load buffer

    # --- 2. Set up Solid Phase (q) via Infinite Bath Equilibrium ---
    q_init = np.zeros((sim.nax, sim.nrad, sim.n_species))

    # Get the charge array corresponding to just the liquid species
    num_liq = sim.ph_solver.idx_liq_end
    species_charges = sim.ph_solver.z[:num_liq]

    # Call the initial_resin_equilibration function to get the adsorbed species and Donnan potential
    q_species_concs, deprotonated_sites, protonated_sites, donnan_potential, donnan_ratio = calculate_infinite_bath_equilibrium(
        liquid_concs=initial_liq_concs,
        charges=species_charges,
        resin_capacities=sim.resin_capacities,
        resin_pkas=sim.resin_pkas,
        resin_type=sim.resin_type,
    )

    # Map Speciated Adsorbed Mass back to Totals for the ODE Solver dynamically
    # Speciation vector order: [H+, OH-, Na+, Cl-, Buf1_base, Buf1_H..., Buf2_base, ...]
    q_init[:, :, 0] = q_species_concs[2]          # Adsorbed Na+
    q_init[:, :, 1] = q_species_concs[3]          # Adsorbed Cl-

    idx = 4  # Start of buffer species in q_species_concs
    for i, buf in enumerate(sim.buffer_system.buffers):
        num_species = len(buf["protons"])
        # Sum all protonation states of this specific buffer
        q_init[:, :, sim.n_salt_ions + i] = np.sum(q_species_concs[idx : idx + num_species])
        idx += num_species

    print(f"  Donnan Potential: {donnan_potential:.2e}")
    print(f"  Donnan Ratio: {donnan_ratio:.2e}")
    print(f"  Adsorbed Na+: {q_init[0,0,0]:.2e} M")
    print(f"  Adsorbed Cl-: {q_init[0,0,1]:.2e} M")

    # --- 3. Provide a realistic initial guess for log_comp ---
    n_components = sim.ph_solver.n_components  # H+, Na+, Cl-, buffers, resin sites, Donnan ratio
    log_comp_init_3d = np.zeros((sim.nax, sim.nrad, n_components))

    # Helper floor function to protect against log(0)
    def _safe_log10(val):
        return np.log10(val) if val > 1e-30 else -30.0

    # Populate the known baseline values dynamically
    log_comp_init_3d[:, :, 0] = _safe_log10(initial_speciation["H+"])   # Free H+
    log_comp_init_3d[:, :, 1] = _safe_log10(initial_speciation["Na+"])  # Free Na+
    log_comp_init_3d[:, :, 2] = _safe_log10(initial_speciation["Cl-"])  # Free Cl-

    # Map multiple buffer bases
    for i, base_conc in enumerate(initial_speciation["Buf_bases"]):
        log_comp_init_3d[:, :, 3 + i] = _safe_log10(base_conc)

    # Map resin sites (offset by 3 core ions + N buffers)
    deprotonated_sites_arr = np.atleast_1d(deprotonated_sites)
    num_buffers = len(sim.buffer_system.buffers)

    for i, sites in enumerate(sim.resin_sites):
        val = deprotonated_sites_arr[i] if i < len(deprotonated_sites_arr) else deprotonated_sites_arr[0]
        log_comp_init_3d[:, :, 3 + num_buffers + i] = _safe_log10(val)

    log_comp_init_3d[:, :, sim.ph_solver.donnan_idx] = _safe_log10(donnan_ratio)

    # Flatten log_comp vector
    log_comp_init = log_comp_init_3d.flatten(order='F')

    # --- Assemble Final y0 Vector ---
    y0 = np.concatenate((
        q_init.flatten(order='F'),
        cp_init.flatten(order='F'),
        cm_init.flatten(order='F'),
        log_comp_init
    ))

    return y0


def initialize_atol_vector(sim):
    """
    Build the per-variable absolute tolerance (atol) vector for SUNDIALS/IDA.

    Applies separate tolerances to ion/buffer species, protein species, and
    log10 chemical equilibrium variables, aligned with the Fortran (order='F')
    flattening order of y0. Called inside ChromatographySimulation.run() after
    y0 is generated.

    Parameters
    ----------
    sim : ChromatographySimulation
        Prepared simulation object providing n_species, n_ions, nax, nrad,
        ion_atol, protein_atol, log_comp_atol, and ph_solver.n_components.

    Returns
    -------
    atol_vector : np.ndarray, shape (n_states,)
        Per-state absolute tolerance vector matching y0 element-for-element.
    """
    # 1. Default all species to a looser tolerance (e.g., 1e-4) for the salts/buffers
    base_tols = np.ones(sim.n_species) * sim.ion_atol

    # 2. Apply the tighter tolerance (e.g., 1e-8) ONLY to the proteins.
    # Proteins occupy indices [n_ions:] after the ions in the state vector.
    base_tols[sim.n_ions:] = sim.protein_atol

    # np.repeat groups all spatial nodes per species consecutively, matching order='F' flattening
    atol_q = np.repeat(base_tols, sim.nax * sim.nrad)
    atol_cp = np.repeat(base_tols, sim.nax * sim.nrad)
    atol_cm = np.repeat(base_tols, sim.nax)

    # Log variables need looser absolute tolerances because a small change
    # in a log value is physically meaningful.
    n_components = sim.ph_solver.n_components
    atol_log_comp = np.ones(sim.nax * sim.nrad * n_components) * sim.log_comp_atol

    atol_vector = np.concatenate((atol_q, atol_cp, atol_cm, atol_log_comp))

    return atol_vector


def test_initialization(sim, y0, yd0):
    """
    Diagnostic check to verify that (y0, yd0) satisfies the DAE residual
    equations at t ~ 0 and pinpoint any block with large residuals.

    Evaluates column_dae_residuals() at t = 1e-10 s and prints a breakdown of
    maximum absolute residuals for q, Cp, Cm, and each algebraic component in
    log_comp.

    Parameters
    ----------
    sim : ChromatographySimulation
        Prepared simulation object providing state block sizes (q_size,
        cp_size, cm_size), grid dimensions, unique_buffers, resin_sites, and
        ph_solver metadata.
    y0 : np.ndarray, shape (n_states,)
        Initial state vector returned by initialize_state_vector().
    yd0 : np.ndarray, shape (n_states,)
        Initial time-derivative guess dy/dt (typically all zeros for an
        equilibrated column).

    Returns
    -------
    passed : bool
        True if the global maximum absolute residual is strictly less than
        1e-6; False otherwise.
    """
    t_equil = 1e-10  # Check the residual over a very small time step from t = 0.
    residuals = column_dae_residuals(t_equil, y0, yd0, sim)

    max_res = np.max(np.abs(residuals))

    if max_res < 1e-6:
        print("\n✅ Initialization test passed: Residuals are consistent (better than 1e-6).")
    else:
        print(f"\n❌ Initialization test failed! Max global residual: {max_res:.3e}")

    print("-" * 60)
    print(f"{'Variable Block':<25} | {'Max Absolute Residual':<25}")
    print("-" * 60)

    # Track our index pointers through the flattened vector
    start_idx = 0

    # 1. Solid-phase / bound concentrations (q)
    q_res = residuals[start_idx : start_idx + sim.q_size]
    print(f"{'q (Solid Phase)':<25} | {np.max(np.abs(q_res)):.3e}")
    start_idx += sim.q_size

    # 2. Pore-phase concentrations (Cp)
    cp_res = residuals[start_idx : start_idx + sim.cp_size]
    print(f"{'Cp (Pore Phase)':<25} | {np.max(np.abs(cp_res)):.3e}")
    start_idx += sim.cp_size

    # 3. Mobile-phase concentrations (Cm)
    cm_res = residuals[start_idx : start_idx + sim.cm_size]
    print(f"{'Cm (Mobile Phase)':<25} | {np.max(np.abs(cm_res)):.3e}")
    start_idx += sim.cm_size

    # 4. Algebraic Chemical Equilibrium Components (log_comp)
    n_components = sim.ph_solver.n_components
    log_comp_size = sim.nax * sim.nrad * n_components
    log_comp_res = residuals[start_idx : start_idx + log_comp_size]
    log_comp_3d = log_comp_res.reshape((sim.nax, sim.nrad, n_components), order='F')

    print("\nAlgebraic Components:")
    # Print out diagnostics for known names dynamically
    diagnostic_names = ['H+', 'Na+', 'Cl-']
    for buf_name in sim.unique_buffers:
        diagnostic_names.append(buf_name)
    for i in range(sim.ph_solver.n_resin_sites):
        diagnostic_names.append(f"Lambda_{sim.resin_sites[i]['name']}")
    diagnostic_names.append('Donnan Ratio')

    for i in range(min(n_components, len(diagnostic_names))):
        name = f"log_comp ({diagnostic_names[i]})"
        print(f"{name:<25} | {np.max(np.abs(log_comp_3d[:, :, i])):.3e}")

    print("-" * 60)
    if max_res >= 1e-6:
        print("💡 Diagnostic Tip:")
        if np.max(np.abs(log_comp_res)) > 1e-6:
            print("   -> Your local chemical equilibrium/speciation equations are complaining.")
            print("      Check that pH, buffer, and counter-ion relationships perfectly solve your algebraic equations at t=0.")
        elif max(np.max(np.abs(cp_res)), np.max(np.abs(cm_res))) > 1e-8:
            print("   -> Your spatial boundary conditions or transport fluxes have a step mismatch.")
            print("      Check that your inlet concentrations equal your initial column concentrations.")
    print("-" * 60)

    return True if max_res < 1e-6 else False


def get_dae_masks(sim):
    """
    Build the algebraic-variable index list and inequality constraint vector
    for the SUNDAE/IDA DAE solver.

    In SUNDAE, algebraic_idx expects a 1D integer array of indices where
    algebraic variables live in y (e.g., [0, 1, 2, ...]).

    State and derivative vector layout:
        y  = [q_all, cp_all, cm_all, log_comp_all]
        yd = [dq_all_dt, dcp_all_dt, dcm_all_dt, dlog_comp_all_dt]
             (entries in yd corresponding to algebraic indices are ignored by IDA)

    Variable classification:
    - Algebraic    : q_ions (q[:, :, :n_ions]) and log_comp_all
    - Differential : q_proteins (q[:, :, n_ions:]), cp_all (ions + proteins),
                     and cm_all (ions + proteins)

    Parameters
    ----------
    sim : ChromatographySimulation
        Prepared simulation object providing nax, nrad, n_species, n_ions,
        q_size, cp_size, cm_size, and ph_solver.n_components.

    Returns
    -------
    algvar_indices : np.ndarray of int, shape (n_algebraic,)
        Sorted integer indices of all algebraic state variables in y.
    constraints : np.ndarray of float, shape (n_states,)
        Per-variable SUNDIALS constraint codes:
        - 1.0 (y[i] >= 0) for all physical concentrations (q, cp, cm).
        - 0.0 (unconstrained) for log_comp_all, which may take negative values.
    """
    n_components = sim.ph_solver.n_components

    # 0 = algebraic; 1 = differential

    # Create a 3D mask for q so we can easily separate ions and proteins
    q_mask = np.zeros((sim.nax, sim.nrad, sim.n_species))
    q_mask[:, :, :sim.n_ions] = 0   # q_ions are algebraic
    q_mask[:, :, sim.n_ions:] = 1   # q_proteins are differential

    algvar = np.concatenate((
        q_mask.flatten(order='F'),
        np.ones(sim.cp_size),
        np.ones(sim.cm_size),
        np.zeros(sim.nax * sim.nrad * n_components)
    ))

    algvar_indices = np.where(algvar == 0)[0]  # integer indices of algebraic variables

    # Protect all physical concentrations from going negative, but allow log_comp to be negative
    # Values should be in {-2, -1, 0, 1, 2} which apply y[i] < 0, y[i] <= 0, none, y[i] >= 0, and y[i] > 0, respectively.
    constraints = np.concatenate((
        np.ones(sim.q_size + sim.cp_size + sim.cm_size),    # Enforce non-negativity for q, cp, cm
        np.zeros(sim.nax * sim.nrad * n_components)         # Apply no constraints to log_comp
    ))

    return algvar_indices, constraints
# prepare_simulation.py
"""
prepare_simulation.py
---------------------
Pre-simulation parameter derivation, database lookup, chemistry speciation,
grid sizing, and sub-solver initialization for ChromatographySimulation.

This module provides prepare_simulation(sim), called once at the start of
ChromatographySimulation.run(), which executes nine sequential setup stages and
attaches all derived attributes directly onto the sim instance:

0. Geometry & Flow       : Cross-sectional area, column volume (CV), volumetric
                           flow rate, and interstitial velocity.
1. Resin Resolution      : Lookup against resin_database.py (with custom
                           fallback), particle radius Rp, and binding-site
                           capacities/pKa arrays.
2. Multi-Buffer Chemistry: Unique buffer discovery, buffer_database.py lookup,
                           buffering-capacity check, and Davies/ideal aqueous
                           speciation for every mobile phase in buf_params.
3. Inlet Vectors         : Total ion/buffer concentration vectors per phase.
4. Proteins & Dialysis   : ProteinBuilder instantiation, reference charge Z_ref,
                           feed concentrations Cf, and neutralizing feed
                           counter-ion load.
5. Diffusion & Grid Size : Effective pore diffusivities (De_all_species),
                           displacer index, spatial step sizes (delta_r, delta_z),
                           state block sizes, and spherical shell volumes.
6. Gradient & Time       : Cumulative phase volumes (CV), total run time t_final,
                           and GradientManager instantiation.
7. Isotherm Setup        : IsothermManager instantiation and Numba JIT argument
                           packaging.
8. pH Titration Solvers  : MobilePHTitration, PHTitration, and bound-ion
                           index mapping for mass-balance checks.

Unit Conventions
----------------
- Column dimensions, Rp, delta_z, delta_r : cm
- Column & shell volumes                  : cm^3 (mL)
- Volumetric flow rate Q                  : cm^3/s (mL/s); sim.flow_rate in mL/min
- Interstitial velocity                   : cm/s
- Effective pore diffusivities (De)       : cm^2/s
- Ion & buffer concentrations, Lambda     : M (mol/L)
- Protein concentrations (Cf)             : mg/mL
- Protein molecular weights (sim.MW)      : kDa (g/mmol; multiplied by 1000 for g/mol)
- Phase durations                         : Column Volumes (CV); t_final in s
"""

import copy
import numpy as np

from utils.resin_database import get_resin, RESINS
from utils.buffer_database import get_buffer
from utils.buffer_calculator import MultiBufferCalculator
from utils.gradient_manager import GradientManager
from utils.protein_builder import ProteinBuilder
from utils.titration_module import PHTitration
from utils.mobile_titration_module import MobilePHTitration
from utils.isotherm_manager import IsothermManager


def prepare_simulation(sim):
    """
    Resolve database entries and compute all derived physical, chemical,
    numerical, and sub-solver attributes on a ChromatographySimulation instance.

    Parameters
    ----------
    sim : ChromatographySimulation
        Simulation instance initialized with raw user configuration dictionaries
        (L, d, Ee, resin_params, buf_params, prot_params, isotherm_params,
        flow_rate, gradient_type, equilibration_volume, load_volume,
        wash_volume, linear_settings/step_settings, nrad, nax, discretization,
        Davies, protein_binding). Mutated in-place to attach all derived
        arrays, scalars, and helper objects needed by initial_conditions,
        pdes_DAE, sanity_check, and plot_chromatogram.

    Raises
    ------
    ValueError
        If resin_type is not recognized ("CEX", "AEX", or "ProA" in Section 1;
        "CEX" or "AEX" in Section 5), or if a database lookup fails.
    """
    # =====================================================================
    # 0. Geometry & Flow Calculations
    # =====================================================================
    sim.column_area = np.pi * (sim.d / 2)**2  # cm^2
    sim.col_vol = sim.L * sim.column_area  # cm^3
    sim.CV_per_min = sim.flow_rate / sim.col_vol  # 1/min
    sim.Q = sim.flow_rate / 60.0  # cm^3/s
    sim.interstitial_v = (sim.Q / sim.column_area) / sim.Ee  # cm/s
    sim.system_dead_volume_CV = sim.system_dead_volume / sim.col_vol  # CV
    
    # =====================================================================
    # 1. RESIN DATABASE LOOKUP & UNPACKING
    # =====================================================================
    sim.resin_params = copy.deepcopy(sim.resin_params)
    requested_resin = (sim.resin_params.get("resin_name") or "").strip()

    if not requested_resin:
        available = ", ".join(sorted(RESINS.keys()))
        raise ValueError(
            "No resin specified in resin_params['resin_name']. "
            f"Choose a database resin ({available}) or set resin_name='custom'."
        )

    if requested_resin.lower() == "custom":
        print("Using custom resin parameters from chroma_config.py.")
    else:
        # Raises ValueError automatically if requested_resin is not in RESINS
        db_resin = get_resin(requested_resin)
        sim.resin_params["resin_type"] = db_resin["resin_type"]
        sim.resin_params["particle_dia_microns"] = db_resin["particle_dia_microns"]
        sim.resin_params["IEX_settings"] = {
            "sites": copy.deepcopy(db_resin["sites"])
        }

        if db_resin.get("porosity_intra") is not None:
            sim.resin_params["porosity_intra"] = db_resin["porosity_intra"]
        else:
            print(
                f"NOTE: '{db_resin['full_name']}' does not have a stored porosity_intra "
                f"in resin_database.py; using chroma_config.py value "
                f"({sim.resin_params['porosity_intra']})."
            )

        print(
            f"Loaded resin '{db_resin['full_name']}' ({db_resin['resin_type']}) "
            f"from resin_database.py."
        )

    # Validate resin_type up front before unpacking geometry or binding sites
    sim.resin_type = (sim.resin_params.get("resin_type") or "").strip().upper()

    if sim.resin_type == "PROA":
        raise NotImplementedError(
            "Protein A ('ProA') affinity chromatography is not yet supported. "
            "Please select an ion-exchange resin ('CEX' or 'AEX')."
        )
    if sim.resin_type not in ["CEX", "AEX"]:
        raise ValueError(
            f"Unknown resin_type '{sim.resin_type}'. Expected 'CEX' or 'AEX'."
        )

    # Unpack resolved resin properties onto sim
    sim.particle_diameter_microns = sim.resin_params["particle_dia_microns"]
    sim.Rp = sim.particle_diameter_microns * 1e-4 / 2.0  # [cm]
    sim.Ep = sim.resin_params["porosity_intra"]

    sim.resin_sites = sim.resin_params["IEX_settings"]["sites"]
    sim.resin_capacities = np.array([site["capacity"] for site in sim.resin_sites])
    sim.resin_pkas = np.array([site["pka"] for site in sim.resin_sites])
    sim.Lambda = np.sum(sim.resin_capacities)

    # =====================================================================
    # 2. DYNAMIC MULTI-BUFFER & CHEMISTRY SETUP
    # =====================================================================
    MIN_ION_CONC_M = 1e-9  # 0.001 mM floor for salt & buffers to prevent log10(0) crashes in IDA

    # Step A: Find all unique buffer species across all inlets (case-insensitive)
    sim.inlet_vectors = {}
    sim.unique_buffers = []
    seen_buffers = set()

    for inlet_key in sim.buf_params.keys():
        for species in sim.buf_params[inlet_key].get("buffer_species", []):
            clean_name = species["name"].strip()
            key = clean_name.lower()
            if key not in seen_buffers:
                seen_buffers.add(key)
                sim.unique_buffers.append(clean_name)
    print(f"Unique buffers in simulation: {sim.unique_buffers}")

    # Step B: Load properties for each unique buffer from the database
    sim.buffer_properties = {}
    global_buffer_configs = []  # Needed for the global MultiBufferCalculator

    for name in sim.unique_buffers:
        buf_data = get_buffer(name)
        pkas = buf_data["pka"] if isinstance(buf_data["pka"], list) else [buf_data["pka"]]
        charge = float(buf_data["base_charge"])

        sim.buffer_properties[name] = {
            "name": name,
            "full_name": buf_data["full_name"],
            "pKas": pkas,
            "charge": charge
        }

        global_buffer_configs.append({
            "name": name,
            "pKas": pkas,
            "charge": charge,
            "conc_M": MIN_ION_CONC_M  # Placeholder, overridden per inlet
        })

    # Step C: Instantiate the GLOBAL MultiBufferCalculator
    sim.buffer_system = MultiBufferCalculator(global_buffer_configs, davies=sim.Davies)

    # Step D: Helper function to calculate the total ions for a given inlet
    sim.inlet_speciations = {}

    def calculate_inlet_state(inlet_key):
        inlet_data = sim.buf_params[inlet_key]
        target_pH = inlet_data["pH"]

        # Apply floor to added NaCl so both Na+ and Cl- remain >= MIN_ION_CONC_M
        added_salt_M = max(float(inlet_data.get("salt_mM", 0.0)) / 1000.0, MIN_ION_CONC_M)

        # Build case-insensitive concentration map [M] (sums duplicates if any)
        inlet_species_dict = {}
        for species in inlet_data.get("buffer_species", []):
            key = species["name"].strip().lower()
            conc_M = float(species["conc_mM"]) / 1000.0
            inlet_species_dict[key] = inlet_species_dict.get(key, 0.0) + conc_M

        # Apply floor consistently to both speciation and inlet vector
        buf_total_concs = []
        for buf in sim.buffer_system.buffers:
            key = buf["name"].strip().lower()
            conc_M = max(inlet_species_dict.get(key, 0.0), MIN_ION_CONC_M)
            buf["conc_M"] = conc_M
            buf_total_concs.append(conc_M)

        # --- Buffering Capacity Sanity Check (±1.0 pH unit of any active pKa) ---
        PH_BUFFER_TOL = 1.0
        active_pkas = []  # List of (pKa, buffer_name) for buffers actually in this inlet

        for buf in sim.buffer_system.buffers:
            key = buf["name"].strip().lower()
            if inlet_species_dict.get(key, 0.0) > MIN_ION_CONC_M:
                for pka in sim.buffer_properties[buf["name"]]["pKas"]:
                    active_pkas.append((pka, buf["name"]))

        if not active_pkas:
            print(
                f"WARNING: Inlet '{inlet_key}' (pH {target_pH:.2f}) has no active "
                f"buffer species (unbuffered solution)."
            )
        elif not any(abs(target_pH - pka) <= PH_BUFFER_TOL for pka, _ in active_pkas):
            closest_pka, closest_name = min(
                active_pkas, key=lambda item: abs(target_pH - item[0])
            )
            print(
                f"WARNING: Inlet '{inlet_key}' (pH {target_pH:.2f}) may be poorly buffered. "
                f"No active buffer has a pKa within ±{PH_BUFFER_TOL:.1f} units of pH {target_pH:.2f} "
                f"(closest is {closest_name}, pKa = {closest_pka:.2f})."
            )

        # Calculate Full Speciation
        speciation = sim.buffer_system.calculate_mixture_speciation(
            target_pH, added_salt=added_salt_M
        )
        sim.inlet_speciations[inlet_key] = speciation

        na_conc = speciation["Na+"]
        cl_conc = speciation["Cl-"]
        return np.concatenate(([na_conc, cl_conc], buf_total_concs))

    # 3. Build Species Concentration Arrays (DYNAMIC LOOP)
    # Here, we loop through each buffer solution to create the inlet vectors. At the same time, we also calculate the full
    # speciation for each buffer solution and store it in an "inlet_vectors" dictionary for later use and store it in "inlet_speciations".
    for inlet_key in sim.buf_params.keys():
        sim.inlet_vectors[inlet_key] = calculate_inlet_state(inlet_key)

    # =====================================================================
    # 4. PROTEIN SETUP & VIRTUAL DIALYSIS
    # =====================================================================
    # Use sim.prot_params instead of hardcoding the import from chroma_config
    sim.proteins = []
    # Safely extract pH_ref from isotherm parameters (Briskot paper default = 6.25)
    iso_params = sim.isotherm_params.get("params", sim.isotherm_params)
    sim.pH_ref = float(iso_params.get("pH_ref", 6.25))

    # 1. Loop through the config and instantiate the ProteinBuilder objects
    for prot_config in sim.prot_params["species"]:
        prot = ProteinBuilder(csv_path=prot_config["pka_csv"])
        prot.name = prot_config["name"]
        prot.MW = prot_config["mw_kDa"]
        prot.diffusion_coeff = prot_config["diffusion_coeff"]
        prot.extinction_coeff = prot_config["extinction_coeff"]
        prot.fraction = prot_config["fraction"]

        # Compute charge at reference pH on the instance
        prot.Z_ref = prot.calculate_charge_at_pH(sim.pH_ref)

        sim.proteins.append(prot)

    # 2. Extract properties into flat NumPy arrays for the ODE solver
    sim.MW = np.array([p.MW for p in sim.proteins])
    sim.prot_frac = np.array([p.fraction for p in sim.proteins])
    sim.De_proteins = np.array([p.diffusion_coeff for p in sim.proteins])
    sim.ext_coeffs = np.array([p.extinction_coeff for p in sim.proteins])
    sim.Z_ref = np.array([p.Z_ref for p in sim.proteins])

    acidic_pkas_list = [p.acidic_pkas for p in sim.proteins]
    basic_pkas_list = [p.basic_pkas for p in sim.proteins]

    # 3. Calculate actual Feed Concentrations (Cf) for each protein
    total_feed = sim.prot_params["cf_total"]  # mg/ml
    sim.Cf = total_feed * sim.prot_frac  # mg/ml

    # --- Virtual Dialysis / Protein Pre-Equilibration ---
    # First entry in buf_params is treated as the initial equilibration/load buffer
    load_phase_key = list(sim.buf_params.keys())[0]
    load_pH = sim.buf_params[load_phase_key]["pH"]

    # Initialize counter-ion array to match the length of our new dynamic inlet vectors
    sim.protein_counter_ion_load = np.zeros(len(sim.inlet_vectors[load_phase_key]))

    for i, p in enumerate(sim.proteins):
        prot_molarity = sim.Cf[i] / (p.MW * 1000.0)
        charge_per_molecule = p.calculate_charge_at_pH(load_pH)
        isoelectric_point = p.calculate_isoelectric_point()
        print(f"\nProtein '{p.name}': Isoelectric Point = {isoelectric_point:.2f}, Charge at Load pH ({load_pH}) = {charge_per_molecule:.3f}")
        total_charge_molarity = charge_per_molecule * prot_molarity

        if total_charge_molarity > 0:
            sim.protein_counter_ion_load[1] += total_charge_molarity
        elif total_charge_molarity < 0:
            sim.protein_counter_ion_load[0] += abs(total_charge_molarity)

    print("protein_counter_ion_load = ", sim.protein_counter_ion_load)

    # =====================================================================
    # 5. DIFFUSION & GRID SIZING
    # =====================================================================

    sim.De_Na = np.array([1.33e-5])  # SAK: 1.33e-5
    sim.De_Cl = np.array([2.03e-5])  # SAK: 2.03e-5
    sim.De_buffer_ions = [1.09e-5] * len(sim.unique_buffers)  # SAK 1.09e-5

    sim.De_all_species = np.concatenate((sim.De_Na, sim.De_Cl, sim.De_buffer_ions, sim.De_proteins))

    # 4. Resin Configuration (Identify Displacer)
    if sim.resin_type == 'CEX':
        sim.displacer_index = 0  # Na+
    elif sim.resin_type == 'AEX':
        sim.displacer_index = 1  # Cl-
    else:
        raise ValueError(f"Error: Resin must be either 'CEX' or 'AEX'. Received: '{sim.resin_type}'")

    # 5. Grid Sizing
    sim.n_salt_ions = 2
    sim.n_buffers = len(sim.unique_buffers)
    sim.n_ions = sim.n_salt_ions + sim.n_buffers
    sim.n_proteins = len(sim.De_proteins)
    sim.n_species = sim.n_ions + sim.n_proteins

    sim.q_size = sim.nax * sim.nrad * sim.n_species
    sim.cp_size = sim.nax * sim.nrad * sim.n_species
    sim.cm_size = sim.nax * sim.n_species

    sim.delta_r = sim.Rp / sim.nrad
    sim.delta_z = sim.L / sim.nax

    # 6. Shell volumes for mass balance checks
    sim.r_midpoints = (np.arange(sim.nrad) + 0.5) * sim.delta_r
    sim.shell_volumes = 4 * np.pi * sim.r_midpoints**2 * sim.delta_r
    sim.solid_phase_shell_volumes = sim.shell_volumes * (1 - sim.Ep)
    sim.pore_phase_shell_volumes = sim.shell_volumes * sim.Ep

    sim.shell_volsum = np.sum(sim.shell_volumes)
    sim.pore_phase_shell_volsum = np.sum(sim.pore_phase_shell_volumes)
    sim.solid_phase_shell_volsum = np.sum(sim.solid_phase_shell_volumes)

    # =====================================================================
    # 6. Gradient & Time Setup (Everything in CVs)
    # =====================================================================
    cumulative_vols = [
        sim.system_dead_volume_CV + sim.equilibration_volume,
        sim.system_dead_volume_CV + sim.load_volume + sim.equilibration_volume,
        sim.system_dead_volume_CV + sim.load_volume + sim.wash_volume + sim.equilibration_volume,
    ]

    if sim.gradient_type == "linear":
        elute_vol = sim.linear_settings.get("elute", 0.0)
        hold_vol = sim.linear_settings.get("hold", 0.0)

        cumulative_vols.append(cumulative_vols[-1] + elute_vol)
        cumulative_vols.append(cumulative_vols[-1] + hold_vol)

    elif sim.gradient_type == "step":
        sim.gradient_steps = []
        for step in sim.step_settings:
            cumulative_vols.append(cumulative_vols[-1] + step["cv"])
            sim.gradient_steps.append(step["ratio"])
        sim.gradient_steps = np.array(sim.gradient_steps)

    sim.gradient_vols = np.array(cumulative_vols)
    sim.t_final = (np.max(sim.gradient_vols) / sim.CV_per_min) * 60

    sim.gradient_manager = GradientManager(sim)

    # =====================================================================
    # 7. ISOTHERM INSTANTIATION
    # =====================================================================
    # Pass Z_ref to isotherm_params dictionary before passing to IsothermManager
    if "params" in sim.isotherm_params:
        sim.isotherm_params["params"]["Z_ref"] = sim.Z_ref
    else:
        sim.isotherm_params["Z_ref"] = sim.Z_ref

    sim.isotherm_mgr = IsothermManager(sim.isotherm_params, sim.n_proteins, sim.resin_params)
    sim.isotherm_jit_args = sim.isotherm_mgr.get_jit_args()
    sim.k_LDF = sim.isotherm_mgr.k_LDF

    # =====================================================================
    # 8. SETUP pH TITRATION SOLVERS
    # =====================================================================
    titration_params = list(sim.buffer_properties.values())

    sim.mobile_ph_solver = MobilePHTitration(
        buffer_data=titration_params,
        acidic_pkas=acidic_pkas_list,
        basic_pkas=basic_pkas_list,
        davies=sim.Davies
    )

    sim.ph_solver = PHTitration(
        buffer_data=titration_params,
        acidic_pkas=acidic_pkas_list,
        basic_pkas=basic_pkas_list,
        resin_sites=sim.resin_sites,
        resin_type=sim.resin_type,
        davies=sim.Davies
    )

    species_names = sim.ph_solver.species_names
    ion_base_names = ["Na", "Cl"] + sim.unique_buffers
    sim.bound_ion_mapping = []

    for base_name in ion_base_names:
        indices = [i for i, name in enumerate(species_names)
                   if name.startswith('q') and base_name in name]
        sim.bound_ion_mapping.append(indices)
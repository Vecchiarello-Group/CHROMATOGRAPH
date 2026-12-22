"""
config.py
---------
User configuration for the chromatography simulation.
Edit these dictionaries to define your system parameters.
"""
import os
import numpy as np

# --- 0. File Paths ---
# Define the base directory for your pKa data relative to the project root.
# This makes it easy to change the folder structure later if needed.
BASE_PKA_DIR = os.path.join("pka", "results", "protein_pka_analysis")

# --- 1. Column Geometry ---
# Defines the physical dimensions and porosity of the column.
COLUMN_PARAMS = {
    "length": 8.8,                  # Column length (cm) # Nick: 5; Pabst: 5; Hahn 2.5; HiTrap column: 2.5; Seelinger: 5.0
    "diameter": 1.0,               # Column inner diameter (cm) # Nick: 0.5046; Pabst: 0.5; Hahn: 1.0; HiTrap column: 0.7; Seelinger: 0.5
    "porosity_extra": 0.35,         # Void fraction between particles (e_c) Nick: 0.35; Pabst. 0.31; Hahn: 0.30; Seelinger: 0.35
}

# --- 2. Resin Properties ---
# Defines the resin type and parameters.
# Set "resin_name" to a resin in resin_database.py (e.g., "CM_Sepharose_FF", "Capto MMC")
# to auto-load its parameters, or set to "Custom" (or any unlisted name) to use the
# custom parameters below.
RESIN_PARAMS = {
    "resin_name": "Nuvia_cPrime",         # Library name (case/space-insensitive) or "Custom"

    # --- Custom Resin Parameters ---
    # Used when resin_name is "Custom" or not found in resin_database.py.
    # Note: porosity_intra is also used as a fallback if a database resin lacks a measured value.
    "resin_type": "CEX",            # 'CEX' (Cation Exchange), 'AEX' (Anion Exchange), or ProA
    "particle_dia_microns": 70.0,   # Particle diameter in microns Hahn: 27.1 CM_Sepharose: 90.0; Seelinger: 50.0
    "porosity_intra": 0.9,          # Porosity inside the particle pores (e_p) Nick: 0.9; Pabst: 0.76; Hahn 0.9; CM_Sepharose: 0.84; Seelinger: 0.645
    
    # --- IEX Settings ---
    # Only read by the solver if resin_type == "CEX" or "AEX"
    "IEX_settings": {
        # Define as a list of sites. The solver will dynamically build the math 
        # for 1, 2, or N sites based on the length of this list.
        # NB: Capacity is defined in the simulation as moles of binding site per unit volume of resin (mmol_eq/ml is equivalent toM).
        "sites": [
            {
                "name": "Strong", 
                "pka": 0.6,           # Sulfopropyl (SP) groups are permanently charged above pH 2
                "capacity": 0.122     # Ionic capacity of strong groups (M) Seelinger: 0.122
            },
            #{
            #    "name": "Weak", 
            #    "pka": 5.2,           # Trace carboxylate groups from matrix synthesis
            #    "capacity": 0.030     # Ionic capacity of weak groups (M)
            #},
            #{
            #    "name": "CEX_Resin",   # CM_Sepharose_FF
            #    "pka": 5.12,           # pKa of carboxylate groups measured by Vecchiarello lab # 5.12 for CM Sepharose
            #    "capacity": 0.100      # Ionic capacity of weak groups (M)
            #},
            #{
            #    "name": "Hahn",
            #    "pka": 6.0,           # Simple model fitted to ProA (paper says 3.0, but this does not make sense and 6.0 fits exp data)
            #    "capacity": 0.02794   # Ionic capacity of weak groups (M) 0.01794
            #}
            # {
            #     "name": "Resin_486",
            #     "pka": 4.6, # This is a guess value
            #     "capacity": 0.087
            # }
        # Add more sites here as needed. The solver will dynamically read the number of sites.
        ]
    },
    
    # --- ProA Settings ---
    # Only read by the solver if resin_type == "ProA"
    # "ProA_settings": {
    #     "resin_pka": 3.0,             # pKa of the resin
    #     "q_ProA": 4.6e-4 * 39,        # Total ionic capacity of resin (M) (Hahn 2025)
    # }
}

# --- 3. Buffer & Chemistry ---
# Defines the mobile phase conditions for Buffer A (Equilibration/Wash) and Buffer B (Elution).
BUFFER_PARAMS = {
    "Load": {                            # Buffer A: Equilibration/Load/Wash
        "pH": 6.5,
        "salt_mM": 0.0,             # Background displacing salt (NaCl) (137.0 mM for PBS) [mM]
        "buffer_species": [
            # {"name": "Acetate", "conc_mM": 20.0},      # (10.0 mM for PBS)
            {"name": "Citrate", "conc_mM": 20.0}
        ]
    },
    
    "Elute": {                            # Buffer B: Elution
        "pH": 8.5,
        "salt_mM": 200.0,              # Background displacing salt (NaCl) [mM]
        "buffer_species": [
            {"name": "Phosphate", "conc_mM": 20.0},
            # {"name": "Citrate", "conc_mM": 20.0}
        ]
    }
}

# --- 4. Protein Properties ---
# A list of dictionaries. Each dictionary represents one protein species.
# The simulation can dynamically loop through this list to build the state vector.
PROTEIN_PARAMS = {
    "protein_binding": True, # Set to False to disable protein binding in the simulation
    "cf_total": 1.0,  # Total feed concentration (mg/mL) Hahn: 5.0

    "species": [
        {
            "name": "mAb A",
            "fraction": 0.6,
            "mw_kDa": 150.0,
            "diffusion_coeff": 3.0e-8, # Hahn: 1.1e-8; Nick MATLAB: 1e-7
            # Just append the specific folder and filename to the base directory
            "extinction_coeff": 1.42, # (mg/ml)-1 cm-1
            "pka_csv": os.path.join(
                BASE_PKA_DIR, # DO NOT MODIFY THIS LINE
                "Blank_protein",    # Folder name containing the pKa CSV file
                "Blank_protein_no_residues.csv" # pKa CSV file name
                #"NISTmAb_from_mmcif_rsasa_20%",
                #"NISTmAb_from_mmcif_pka_exposed_residues.csv"
            )
        },
        {
            "name": "mAb B",
            "fraction": 0.4,
            "mw_kDa": 150.0,
            "diffusion_coeff": 2.6e-8,
            "extinction_coeff": 1.42, # (mg/ml)-1 cm-1
            "pka_csv": os.path.join(
                BASE_PKA_DIR, # DO NOT MODIFY THIS LINE
                "Blank_protein",    # Folder name containing the pKa CSV file
                "Blank_protein_no_residues.csv" # pKa CSV file name
                #"NISTmAb_from_mmcif_rsasa_20%",
                #"NISTmAb_from_mmcif_pka_exposed_residues.csv"
            )
        }
        # To add a 3rd protein, just add another dictionary here!
    ]
}

# --- 5. Isotherm (SMA) ---
# Steric Mass Action parameters for the proteins defined above.
# Lists must match the order in PROTEIN_PARAMS.
# NB: Saturation capacities are defined here in mol/L particle!
ISOTHERM_TYPE = "SMA"  # Available isotherms: 'LANGMUIR_PH' or 'Hahn_PH' or 'COLLOIDAL_PH' or 'COLLOIDAL_BRISKOT_PH' or 'SMA_PH' or 'SMA' or 'MMCICC_PH'

# Isotherm Parameter Library
ISOTHERM_LIBRARY = {
    # pH-dependent Langmuir isotherm from Bhoyar et al. 2024
    "LANGMUIR_PH": {
        "model": "Langmuir_pH",
        "params": {
            "K_vec": [
                [25.13, 17050.0, 0.0028, 0.38],
                [19.47, 16000.0, 0.0133, 0.38]
            ],
            "q_vec": [
                [9.0e-4, 0.0, 0.0, 1.0],  # Maximum protein capacity fit vector (mol/L particle)
                [8.0e-4, 0.0, 0.0, 1.0]
            ],
            "k_LDF": 10.0                   # Linear driving force constant
        }
    },

    # pH-dependent mass action isotherm from Hahn et al. 2024
    "HAHN_PH": {
        "model": "hahn_pH",
        "params": {
            "qm": [9.0e-4, 9.0e-4],         # Maximum protein adsorption capacity (mol/L particle)
            "b": [6.0, 6.0],                # Equilibrium constant (dimensionless or M^-nu)
            "Km": [3.4e26, 3.4e26],         # Characteristic Charge
            "gamma": [10.0, 10.0],          # Steric Factor
            "beta": [5.4, 5.4],             # Adsorption energy parameter
            "k_LDF": 10.0                   # Linear driving force constant (Hahn paper uses 10 1/s)
        }
    },

    # pH-dependent colloidal isotherm from Bhoyar et al. 2024
    "COLLOIDAL_PH": {
        "model": "colloidal_pH",
        "params": {
            "K_vec": [
                [25.13, 17050.0, 0.0028, 0.38],
                [19.47, 16000.0, 0.0133, 0.38]
            ],
            "B_vec": [
                [11.5, 8067.0, 0.3804, 2.74],
                [9.348, 6993.0, 0.0004, 0.516]
            ],
            "a": [4.5e-9, 4.5e-9],          # Protein radius [m]
            "phi": 1.6e8,                   # Phase ratio [m^-1]
            "kappa": 1.0 / 4.5e-9,          # Debye screening parameter [m^-1]
            "Km": [3.4e26, 3.4e26],         # Characteristic Charge
            "gamma": [10.0, 10.0],          # Steric Factor
            "beta": [5.4, 5.4],             # Adsorption energy parameter
            "k_LDF": 10.0                   # Linear driving force constant (default is 10.0)
        }
    },

    # pH- and salt-dependent colloidal isotherm from Briskot et al. 2021
    "COLLOIDAL_BRISKOT_PH": {
        "model": "colloidal_Briskot_pH",
        "params": {
            "a": [5.5, 5.5],                # Protein radius [nm] (Briskot used 5.5 for mAb)
            "A_s0": 0.46,                   # Total accessible surface area of resin A_s,0 [1/nm]
            "A_si": 0.24,                   # Total accessible surface area of resin accessible by protein A_s,i [1/nm]
            "T": 298.15,                    # Temperature [K]
            "pH_ref": 6.5,                  # Reference pH for pH-dependent fitting parameters below
            "log10_Delta_i": [-3.61, -3.61],       # Low-load fitting parameter [unitless]
            "Delta_i": [-94.11, -94.11],    # Low-load fitting parameter [m^2/C]
            "k_LDF": 10.0                   # Linear driving force constant (default is 10.0)
        }
    },

    # Steric Mass Action (SMA) isotherm (pH-dependent)
    "SMA_PH": {
        "model": "SMA_pH",                      # Steric mass action isotherm
        "params": {
            "Delta_G0i": [19.08, 3.05],       # Gibb's energy change of adsorption of protein i to the resin surface [unitless]
            "Delta_G0s": 0.93,              # Gibb's energy change of association of the cocunterion witht the resin surface [unitless]
            "nu0": [47.54, 38.41],           # Characteristic protein charges at reference pH = 0 (maximum positive charge)
            "N_carb": [22.94, 17.34],        # Number of acidic amino acids interacting with the resin surface
            "N_amine": [32.71, 53.98],       # Number of lysines and arginines interacting with the resin surface
            "N_his": [1.81, 0.94],           # Number of histidines interacting with the resin surface
            "N_nterm": [2.31, 3.11],         # Number of n-termini interacting with the resin surface
            "N_tyr": [4.56, 2.72],           # Number of tyrosines interacting with the resin surface
            "k_LDF": 10.0                     # Linear driving force constant (default is 10.0)
        }
    },
        # Steric Mass Action (SMA) isotherm (pH-independent)
    "SMA": {
        "model": "SMA",                      # Steric mass action isotherm (with Davies correction)
        "params": {
            "K_sma": [26.007, 4.08],             # SMA equilibrium constants
            "nu": [7.792, 22.6],                # Steric factor
            "sigma": [36.0, 12.0],             # Surface coverage factor
            "k_LDF": 10.0                     # Linear driving force constant (default is 10.0)
        }
    },
}

# Unified active configuration object for IsothermManager
ACTIVE_ISOTHERM_CONFIG = ISOTHERM_LIBRARY[ISOTHERM_TYPE.upper()]

# --- 6. Operating Strategy ---
# Defines the chromatography method/recipe.
OPERATING_PARAMS = {
    "flow_rate": 2.0,          # Flow rate (mL/min) Pabst: 4.0; Hahn: 0.5
    "gradient_type": "linear",   # 'linear' or 'step'
    
    # Core phases used in all methods
    "volumes": {
        "equilibrate": 1.0,    # Volume for equilibration phase (CVs)
        "load": 2.0,           # Volume for protein loading phase (CVs)
        "wash": 1.0,           # Volume for wash phase (CVs)
    },

    # --- Linear Gradient Settings ---
    # Only read by the solver if gradient_type == "linear"
    "linear_settings": {
        "elute": 20.0,         # Volume for linear gradient elution (CVs)
        "hold": 10.0           # Volume for final hold at 100% B (CVs)
    },

    # --- Step Gradient Settings ---
    # Only read by the solver if gradient_type == "step"
    # Formatted as a list of dictionaries: [{"cv": duration, "ratio": %B}]
    "step_settings": [
        {"cv": 10.0, "ratio": 1.0},  # Step 1: 10 CVs at 100% B
        # {"cv": 75.0, "ratio": 0.0},  # Step 2: 10 CVs at 0% B
        # {"cv": 10.0, "ratio": 1.0}   # Step 3: 10 CVs at 100% B
        # Add steps here as desired (chromatography_model.py will dynamically read the number of steps and durations)
    ]
}

SKID_PARAMS = {
    "system_dead_volume": 0.0,  # Volume of the pre-column (ml)
    "UV_saturation_limit": 2.5, # UV saturation point (AU)
    "protein_plot_units": "mg/ml"  # Options: "mg/ml" or "AU". Plot individual protein concentrations in mg/ml or total absorbancee in AU
}

# --- 7. Solver Settings ---
# Technical settings for the numerical integrator.
SOLVER_PARAMS = {
    "nrad": 20,                     # Number of radial grid points
    "nax": 20,                      # Number of axial grid points
    "discretization": "WENO5",      # Spatial discretization method for convection ('WENO5' or 'BFD')
    "rtol": 1e-7,                   # Relative tolerance, dimensionless (default: 1e-6)
    "ion_atol": 1e-8,               # Absolute tolerance, M (default: 1e-6)
    "protein_atol": 1e-8,           # Absolute tolerance, mg/ml (default: 1e-6)
    "log_comp_atol": 1e-7,          # Absolute tolerance, log10([H+]) applies to other log comp values as well
    "Davies_eqn": "Enabled",        # Apply the Davies eqn pKa correction to titration calcs (enabled or disabled)
    "enable_profiling": True        # Enable performance profiling of the simulation (True or False)
}
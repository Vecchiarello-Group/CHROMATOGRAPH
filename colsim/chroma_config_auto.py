"""
chroma_config_auto.py
---------------------
Auto-generated via chroma_config_gui.ipynb on 2026-12-21T17:11:51.
"""
import os
import numpy as np

BASE_PKA_DIR = 'pka\\results\\protein_pka_analysis'

COLUMN_PARAMS = {
    'length': 8.8,
    'diameter': 1.0,
    'porosity_extra': 0.35
}

RESIN_PARAMS = {
    'resin_name': 'CM_Sepharose_FF',
    'resin_type': 'CEX',
    'particle_dia_microns': 90.0,
    'porosity_intra': 0.84,
    'IEX_settings': {
        'sites': [
            {
                'name': 'Carboxyl',
                'pka': 5.12,
                'capacity': 0.1
            }
        ]
    }
}

BUFFER_PARAMS = {
    'Load': {
        'pH': 5.5,
        'salt_mM': 0.0,
        'buffer_species': [
            {
                'name': 'Acetate',
                'conc_mM': 20.0
            }
        ]
    },
    'Elute': {
        'pH': 5.5,
        'salt_mM': 200.0,
        'buffer_species': [
            {
                'name': 'Citrate',
                'conc_mM': 20.0
            }
        ]
    }
}

PROTEIN_PARAMS = {
    'protein_binding': True,
    'cf_total': 15.0,
    'species': [
        {
            'name': 'mAb A',
            'fraction': 1.0,
            'mw_kDa': 150.0,
            'diffusion_coeff': 3e-08,
            'extinction_coeff': 1.42,
            'pka_csv': 'pka\\results\\protein_pka_analysis\\Blank_protein\\Blank_protein_no_residues.csv'
        }
    ]
}

ISOTHERM_TYPE = 'SMA'

ISOTHERM_LIBRARY = {
    'LANGMUIR_PH': {
        'model': 'Langmuir_pH',
        'params': {
            'K_vec': [
                [25.13, 17050.0, 0.0028, 0.38],
                [19.47, 16000.0, 0.0133, 0.38]
            ],
            'q_vec': [
                [0.0009, 0.0, 0.0, 1.0],
                [0.0008, 0.0, 0.0, 1.0]
            ],
            'k_LDF': 10.0
        }
    },
    'HAHN_PH': {
        'model': 'hahn_pH',
        'params': {
            'qm': [0.0009, 0.0009],
            'b': [6.0, 6.0],
            'Km': [3.4e+26, 3.4e+26],
            'gamma': [10.0, 10.0],
            'beta': [5.4, 5.4],
            'k_LDF': 10.0
        }
    },
    'COLLOIDAL_PH': {
        'model': 'colloidal_pH',
        'params': {
            'K_vec': [
                [25.13, 17050.0, 0.0028, 0.38],
                [19.47, 16000.0, 0.0133, 0.38]
            ],
            'B_vec': [
                [11.5, 8067.0, 0.3804, 2.74],
                [9.348, 6993.0, 0.0004, 0.516]
            ],
            'a': [4.5e-09, 4.5e-09],
            'phi': 160000000.0,
            'kappa': 222222222.22222224,
            'Km': [3.4e+26, 3.4e+26],
            'gamma': [10.0, 10.0],
            'beta': [5.4, 5.4],
            'k_LDF': 10.0
        }
    },
    'COLLOIDAL_BRISKOT_PH': {
        'model': 'colloidal_Briskot_pH',
        'params': {
            'a': [5.5],
            'A_s0': 0.46,
            'A_si': 0.24,
            'T': 298.15,
            'pH_ref': 6.5,
            'log10_Delta_i': [-3.61],
            'Delta_i': [-94.11],
            'k_LDF': 10.0
        }
    },
    'SMA_PH': {
        'model': 'SMA_pH',
        'params': {
            'Delta_G0i': [19.08, 19.08],
            'Delta_G0s': 0.93,
            'nu0': [47.54, 47.54],
            'N_carb': [22.94, 22.94],
            'N_amine': [32.71, 32.71],
            'N_his': [1.81, 1.81],
            'N_nterm': [2.31, 2.31],
            'N_tyr': [4.56, 4.56],
            'k_LDF': 10.0
        }
    },
    'SMA': {
        'model': 'SMA',
        'params': {
            'K_sma': [12.007],
            'nu': [7.792],
            'sigma': [36.0],
            'k_LDF': 10.0
        }
    },
    'COLLOIDAL_BRISKOT_pH': {
        'model': 'colloidal_Briskot_pH',
        'params': {
            'a': [5.5, 5.5],
            'A_s0': 0.46,
            'A_si': 0.24,
            'T': 298.15,
            'pH_ref': 6.5,
            'log10_Delta_i': [-3.61, -3.61],
            'Delta_i': [-94.11, -94.11],
            'k_LDF': 10.0
        }
    }
}

ACTIVE_ISOTHERM_CONFIG = ISOTHERM_LIBRARY[ISOTHERM_TYPE]

OPERATING_PARAMS = {
    'flow_rate': 2.0,
    'gradient_type': 'linear',
    'volumes': {
        'equilibrate': 1.0,
        'load': 2.0,
        'wash': 1.0
    },
    'linear_settings': {
        'elute': 20.0,
        'hold': 10.0
    },
    'step_settings': [
        {
            'cv': 10.0,
            'ratio': 1.0
        },
        {
            'cv': 10.0,
            'ratio': 1.0
        },
        {
            'cv': 10.0,
            'ratio': 1.0
        }
    ]
}

SKID_PARAMS = {
    'system_dead_volume': 0.0,
    'UV_saturation_limit': 2.5,
    'protein_plot_units': 'AU'
}

SOLVER_PARAMS = {
    'nrad': 20,
    'nax': 20,
    'discretization': 'WENO5',
    'rtol': 1e-07,
    'ion_atol': 1e-08,
    'protein_atol': 1e-08,
    'log_comp_atol': 1e-07,
    'Davies_eqn': 'Enabled',
    'enable_profiling': True
}

# --- Preserved Extra Parameters from chroma_config.py ---
SKID_PARAMETERS = {
    'system_dead_volume': 1.0,
    'UV_saturation_point': 2.5
}


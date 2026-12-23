"""
chroma_config_auto.py
---------------------
Auto-generated via chroma_config_gui.ipynb on 2026-12-22T20:30:43.
"""
import os
import numpy as np

BASE_PKA_DIR = 'pKa_results'

COLUMN_PARAMS = {
    'length': 8.8,
    'diameter': 1.0,
    'porosity_extra': 0.35
}

RESIN_PARAMS = {
    'resin_name': 'Custom',
    'resin_type': 'CEX',
    'particle_dia_microns': 90.0,
    'porosity_intra': 0.84,
    'IEX_settings': {
        'sites': [
            {
                'name': 'Strong',
                'pka': 0.6,
                'capacity': 0.122
            }
        ]
    }
}

BUFFER_PARAMS = {
    'Load': {
        'pH': 6.0,
        'salt_mM': 0.0,
        'buffer_species': [
            {
                'name': 'Acetate',
                'conc_mM': 20.0
            }
        ]
    },
    'Elute': {
        'pH': 7.5,
        'salt_mM': 500.0,
        'buffer_species': [
            {
                'name': 'Phosphate',
                'conc_mM': 20.0
            }
        ]
    }
}

PROTEIN_PARAMS = {
    'protein_binding': True,
    'cf_total': 1.0,
    'species': [
        {
            'name': 'mAb A',
            'fraction': 0.4,
            'mw_kDa': 150.0,
            'diffusion_coeff': 3e-08,
            'extinction_coeff': 1.42,
            'pka_csv': 'colsim\\pKa_results\\Blank_protein\\Blank_protein_no_residues.csv'
        },
        {
            'name': 'mAb B',
            'fraction': 0.6,
            'mw_kDa': 150.0,
            'diffusion_coeff': 2.6e-08,
            'extinction_coeff': 1.63,
            'pka_csv': 'colsim\\pKa_results\\Blank_protein\\Blank_protein_no_residues.csv'
        }
    ]
}

ISOTHERM_TYPE = 'SMA_PH'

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
            'Delta_G0i': [19.08, 3.05],
            'Delta_G0s': 0.93,
            'nu0': [47.54, 56.41],
            'N_carb': [22.94, 17.34],
            'N_amine': [32.71, 48.98],
            'N_his': [1.81, 0.94],
            'N_nterm': [2.31, 3.11],
            'N_tyr': [4.56, 2.71],
            'k_LDF': 10.0
        }
    },
    'SMA': {
        'model': 'SMA',
        'params': {
            'K_sma': [12.007, 12.007],
            'nu': [7.792, 7.792],
            'sigma': [36.0, 36.0],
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
    'protein_plot_units': 'mg/ml'
}

SOLVER_PARAMS = {
    'nrad': 24,
    'nax': 20,
    'discretization': 'WENO5',
    'rtol': 1e-07,
    'ion_atol': 1e-08,
    'protein_atol': 1e-08,
    'log_comp_atol': 1e-07,
    'Davies_eqn': 'Enabled',
    'enable_profiling': False
}

# --- Preserved Extra Parameters from chroma_config.py ---
SKID_PARAMETERS = {
    'system_dead_volume': 1.0,
    'UV_saturation_point': 2.5
}


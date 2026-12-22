# isotherm_manager.py
"""
isotherm_manager.py
-------------------
Configuration parser and parameter container for protein adsorption isotherms.

This module defines IsothermManager, which parses isotherm settings from the
simulation configuration dictionary, allocates uniformly typed NumPy arrays
and scalars for all supported models, and packs them into a fixed-order tuple
for Numba JIT-compiled isotherm kernels.

Supported Isotherm Models
-------------------------
- "langmuir_ph"                      (type_id = 1) : pH-dependent Langmuir
- "hahn_ph"                          (type_id = 2) : pH-dependent Hahn
- "colloidal_ph"                     (type_id = 3) : pH-dependent Colloidal
- "colloidal_briskot_ph"/"briskot_ph"(type_id = 4) : pH-dependent Briskot Colloidal
- "sma_ph"                           (type_id = 5) : pH-dependent SMA (Seelinger et al., 2022)
- (reserved: MODEL_MMCIIC_PH)        (type_id = 6) : Planned MMCIIC isotherm
- "sma"                              (type_id = 7) : pH-independent SMA (Carta & Jungbauer, 2020)

Design Note (Numba Compatibility)
---------------------------------
Numba JIT functions require static argument types across all calls. Because
the active isotherm is selected at runtime via type_id, IsothermManager
pre-initializes every model's parameter attributes to consistent float64
scalars or float64 NumPy arrays so get_jit_args() always returns an
identically typed 31-element tuple regardless of which model is active.
"""

import numpy as np


class IsothermManager:
    """
    Parses configuration settings, initializes isotherm parameter arrays,
    and packages JIT-compatible arguments for Numba residual functions.

    =============================================================================
    HOW TO ADD A NEW ISOTHERM MODEL:
    -----------------------------------------------------------------------------
    1. Define a unique integer constant (e.g., MODEL_MY_MODEL = 8).
    2. Add default parameter containers in __init__() initialized as Numba-
       compatible types (floats or np.ndarray with dtype=np.float64).
    3. Add an 'elif self.model_name == "my_model":' block in _parse_config() to
       extract and validate model-specific parameters from the config dictionary.
    4. Append all new attributes to the tuple returned by get_jit_args() so
       they are passed consistently to JIT-compiled Numba kernels.
    =============================================================================

    Attributes
    ----------
    full_config : dict
        Reference to the isotherm or full configuration dictionary passed at
        initialization.
    resin_params : dict or None
        Resolved resin parameter dictionary passed from prepare_simulation().
    num_proteins : int
        Number of protein species in the simulation.
    isotherm_config : dict
        Extracted "isotherm" sub-dictionary (or full_config itself if passed
        directly as an isotherm config).
    model_name : str
        Lowercase identifier of the selected isotherm model.
    resin_type : str
        Uppercase resin exchange mode ("CEX" or "AEX").
    type_id : int
        Integer model dispatcher code matching one of the MODEL_* class constants.
    k_LDF : np.ndarray, shape (num_proteins,)
        Linear Driving Force (LDF) adsorption rate constant(s) for each protein
        (stored on the manager; not included in get_jit_args()).
    K_vec, q_vec, B_vec : np.ndarray
        2D coefficient arrays for polynomial/vector pH-dependent Langmuir and
        Colloidal models.
    qm, b, Km, gamma, beta : np.ndarray, shape (num_proteins,)
        Per-protein parameters for the Hahn isotherm.
    a_radius, phi, kappa, A_s0, A_si, T, Z_ref, log10_Delta_i, Delta_i,
    Gamma, zeta, pKL : float or np.ndarray
        Colloidal and Briskot colloidal isotherm parameters stored in paper
        units (unit conversions to SI are handled inside colloidal_Briskot.py):
        temperature T in K, A_s0 and A_si in 1/nm, Gamma = ionic_capacity_mM / A_s0,
        resin charge flag zeta = 0.0 for CEX or 1.0 for AEX.
    nu0, Delta_G0i, Delta_G0s, N_carb, N_amine, N_his, N_nterm, N_tyr :
        float or np.ndarray
        pH-dependent SMA parameters (Seelinger et al., 2022).
    K_sma, nu, sigma : np.ndarray, shape (num_proteins,)
        pH-independent SMA parameters (Carta & Jungbauer, 2020): equilibrium
        constant, characteristic charge, and steric factor.
    """

    # ---------------------------------------------------------------------------
    # Model Identifier Constants
    # ---------------------------------------------------------------------------
    # To add an isotherm: Define a new integer constant below (e.g., MODEL_NEW = N).
    MODEL_LANGMUIR_PH = 1
    MODEL_HAHN_PH = 2
    MODEL_COLLOIDAL_PH = 3
    MODEL_BRISKOT_PH = 4
    MODEL_SMA_PH = 5
    MODEL_MMCIIC_PH = 6            # For future MMCIIC isotherm (Nick and Janani)
    MODEL_SMA = 7

    def __init__(self, full_config: dict, num_proteins: int, resin_params: dict = None):
        """
        Initialize the IsothermManager from isotherm and resin config dicts.

        Pre-allocates all model parameter containers with Numba-compatible
        float64 types and immediately calls _parse_config() to populate the
        selected model's parameters.

        Parameters
        ----------
        full_config : dict
            Either a full simulation configuration dictionary (containing an
            "isotherm" sub-dict and optional "resin" / "temperature" entries)
            or an isotherm configuration dictionary directly (with "model" and
            "params" keys).
        num_proteins : int
            Number of protein species tracked in the simulation; used to size
            default 1D parameter arrays.
        resin_params : dict, optional
            Resolved resin configuration dictionary (typically sim.resin_params
            after resin database lookup), containing "resin_type" and
            "IEX_settings" -> "sites". If None, falls back to any "resin" entry
            inside full_config or defaults to "CEX" (default: None).

        -------------------------------------------------------------------------
        HOW TO EXTEND __INIT__:
        - Declare any new model parameter container here with default values.
        - Scalar parameters should be initialized as float (e.g., 0.0).
        - Protein-specific parameters should be initialized as 1D arrays:
          np.zeros(num_proteins, dtype=np.float64).
        - Matrix/pair parameters should be 2D arrays:
          np.zeros((num_proteins, num_proteins), dtype=np.float64).
        -------------------------------------------------------------------------
        """
        self.full_config = full_config
        self.resin_params = resin_params
        self.num_proteins = num_proteins

        # Extract isotherm section, default to langmuir if not specified
        self.isotherm_config = self.full_config.get("isotherm", self.full_config)
        self.model_name = self.isotherm_config.get("model", "langmuir_ph").lower()

        # Extract resin type from resolved resin_params (or fallback to full_config)
        resin_cfg = self.resin_params if self.resin_params is not None else self.full_config.get("resin", {})
        self.resin_type = str(resin_cfg.get("resin_type", resin_cfg.get("type", "CEX"))).upper()

        # Dispatcher type identifier
        self.type_id = 0

        # General & Langmuir / Hahn containers
        self.K_vec = np.empty((0, 0), dtype=np.float64)
        self.q_vec = np.empty((0, 0), dtype=np.float64)
        self.B_vec = np.empty((0, 0), dtype=np.float64)
        self.qm = np.zeros(num_proteins, dtype=np.float64)
        self.b = np.zeros(num_proteins, dtype=np.float64)
        self.Km = np.zeros(num_proteins, dtype=np.float64)
        self.gamma = np.zeros(num_proteins, dtype=np.float64)
        self.beta = np.zeros(num_proteins, dtype=np.float64)
        self.k_LDF = np.zeros(num_proteins, dtype=np.float64)

        # Colloidal containers (General & Briskot)
        self.a_radius = np.zeros(num_proteins, dtype=np.float64)
        self.phi = 0.0
        self.kappa = np.zeros(1, dtype=np.float64)
        self.A_s0 = 0.0
        self.A_si = np.zeros(num_proteins, dtype=np.float64)
        self.T = 298.15
        self.Z_ref = np.zeros(num_proteins, dtype=np.float64)

        # Briskot Eq. 39 fitting parameters: log10(Delta_i(pH_ref)) and Delta_1,i
        self.log10_Delta_i = np.zeros(num_proteins, dtype=np.float64)
        self.Delta_i = np.zeros(num_proteins, dtype=np.float64)

        self.Gamma = 0.0
        self.zeta = 0.0
        self.pKL = 0.0

        # SMA-specific parameters (Seelinger et al. 2022)
        self.nu0 = np.zeros(num_proteins, dtype=np.float64)
        self.Delta_G0i = np.zeros(num_proteins, dtype=np.float64)
        self.Delta_G0s = 0.0
        self.N_carb = np.zeros(num_proteins, dtype=np.float64)
        self.N_amine = np.zeros(num_proteins, dtype=np.float64)
        self.N_his = np.zeros(num_proteins, dtype=np.float64)
        self.N_nterm = np.zeros(num_proteins, dtype=np.float64)
        self.N_tyr = np.zeros(num_proteins, dtype=np.float64)

        # SMA pH-independent parameters (Protein Chromatography, Carta & Jungbauer, 2020)
        self.K_sma = np.zeros(num_proteins, dtype=np.float64)
        self.nu = np.zeros(num_proteins, dtype=np.float64)
        self.sigma = np.zeros(num_proteins, dtype=np.float64)

        # Parse configuration dictionary
        self._parse_config()

    def _get_nested(self, config_dict: dict, keys: list, default=None):
        """
        Safely traverse nested dictionaries and lists using a key/index path.

        Parameters
        ----------
        config_dict : dict
            Root configuration dictionary to traverse.
        keys : list of (str or int)
            Sequence of dictionary keys and/or list indices describing the
            lookup path.
        default : any, optional
            Fallback value returned if any key or index along the path is
            missing or out of bounds (default: None).

        Returns
        -------
        any
            The resolved nested value, or default if traversal fails.
        """
        current = config_dict
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            elif isinstance(current, list) and isinstance(key, int) and 0 <= key < len(current):
                current = current[key]
            else:
                return default
        return current

    def _parse_config(self):
        """
        Extract and convert model-specific parameters from isotherm_config
        based on self.model_name.

        Raises
        ------
        ValueError
            If self.model_name is unrecognized, or if an unsupported resin type
            is supplied for Briskot, SMA-pH, or SMA models.

        -------------------------------------------------------------------------
        HOW TO EXTEND _PARSE_CONFIG:
        - Add an 'elif self.model_name == "<new_model_string>":' branch.
        - Set self.type_id = self.MODEL_<NEW_MODEL>.
        - Use np.atleast_1d(np.array(..., dtype=np.float64)) for 1D protein vectors.
        - Use float(...) for scalars.
        - Provide sensible fallbacks in params.get("key", default) where applicable.
        -------------------------------------------------------------------------
        """
        params = self.isotherm_config.get("params", self.isotherm_config)
        resin_cfg = self.resin_params if self.resin_params is not None else self.full_config.get("resin", {})

        if self.model_name == "langmuir_ph":
            print("Initializing Langmuir isotherm...")
            self.type_id = self.MODEL_LANGMUIR_PH
            self.K_vec = np.array(params.get("K_vec"), dtype=np.float64)
            self.q_vec = np.array(params.get("q_vec"), dtype=np.float64)
            self.k_LDF = np.array(params.get("k_LDF"), dtype=np.float64)

        elif self.model_name == "hahn_ph":
            print("Initializing Hahn isotherm...")
            self.type_id = self.MODEL_HAHN_PH
            self.qm = np.atleast_1d(np.array(params.get("qm"), dtype=np.float64))
            self.b = np.atleast_1d(np.array(params.get("b"), dtype=np.float64))
            self.Km = np.atleast_1d(np.array(params.get("Km"), dtype=np.float64))
            self.gamma = np.atleast_1d(np.array(params.get("gamma"), dtype=np.float64))
            self.beta = np.atleast_1d(np.array(params.get("beta"), dtype=np.float64))
            self.k_LDF = np.array(params.get("k_LDF"), dtype=np.float64)

        elif self.model_name == "colloidal_ph":
            print("Initializing Colloidal isotherm...")
            self.type_id = self.MODEL_COLLOIDAL_PH
            self.a_radius = np.atleast_1d(np.array(params.get("a"), dtype=np.float64))
            self.phi = float(params.get("phi", 1.6e8))
            self.kappa = np.atleast_1d(np.array(params.get("kappa", 1.0 / 4.5e-9), dtype=np.float64))
            self.K_vec = np.array(params.get("K_vec"), dtype=np.float64)
            self.B_vec = np.array(params.get("B_vec"), dtype=np.float64)
            self.k_LDF = np.array(params.get("k_LDF"), dtype=np.float64)

        elif self.model_name in ["colloidal_briskot_ph", "briskot_ph"]:
            print("Initializing Briskot isotherm...")
            self.type_id = self.MODEL_BRISKOT_PH
            self.a_radius = np.atleast_1d(np.array(params.get("a"), dtype=np.float64))
            self.A_s0 = float(params.get("A_s0", 0.46))  # 1/nm (paper units; used to compute Gamma below)
            self.A_si = np.atleast_1d(np.array(params.get("A_si", 0.24), dtype=np.float64))  # 1/nm (paper units)
            self.T = float(self.full_config.get("temperature", params.get("T", 298.15)))
            self.Z_ref = np.atleast_1d(np.array(params.get("Z_ref"), dtype=np.float64))

            # Extract Ionic Capacity (mM = mol/m^3 in paper units) and pKa of resin functional group (pKL)
            # Note: site["capacity"] in resin_params is in M (mol/L); multiply by 1000 for mM
            sites = self._get_nested(resin_cfg, ["IEX_settings", "sites"], [])
            if sites:
                ionic_capacity = sum(float(s["capacity"]) for s in sites) * 1000.0
                pKa_val = sites[0].get("pka", sites[0].get("pKa", params.get("pKL", 2.3)))
            else:
                ionic_capacity = float(resin_cfg.get("ionic_capacity", params.get("ionic_capacity", 860.0)))
                pKa_val = params.get("pKL", 2.3)

            self.Gamma = ionic_capacity / (self.A_s0 * 1e-9)  # (M / m^2)
            self.pKL = float(pKa_val)

            # Determine resin charge zeta_L (0 for CEX, 1 for AEX)
            if "CEX" in self.resin_type:
                self.zeta = 0.0
            elif "AEX" in self.resin_type:
                self.zeta = 1.0
            else:
                raise ValueError(f"Unrecognized Resin_type '{self.resin_type}' for this isotherm. Expected 'CEX' or 'AEX'.")

            # Equation 39 parameters parsed as two separate independent fitting parameters
            self.log10_Delta_i = np.atleast_1d(np.array(params.get("log10_Delta_i"), dtype=np.float64))
            self.Delta_i = np.atleast_1d(np.array(params.get("Delta_i", params.get("Delta_1_i")), dtype=np.float64))

            self.k_LDF = np.array(params.get("k_LDF"), dtype=np.float64)

        # Seelinger et al. 2022 J. Chrom A pH-dependent SMA isotherm
        elif self.model_name in ["sma_ph"]:
            self.type_id = self.MODEL_SMA_PH
            print("Initializing pH-dependent SMA isotherm...")

            # Fitted protein- and salt-resin interaction parameters for the SMA isotherm
            self.Delta_G0i = np.atleast_1d(np.array(params.get("Delta_G0i"), dtype=np.float64))  # Fitted protein - resin interaction parameter
            self.Delta_G0s = float(params.get("Delta_G0s"))  # Fitted salt - resin interaction parameter

            # Protein characteristic charges at reference pH = 0 (fitted from experimental data)
            self.nu0 = np.atleast_1d(np.array(params.get("nu0"), dtype=np.float64))

            # Number of amino acids interacting with the resin surface (fitted from experiments)
            self.N_carb = np.atleast_1d(np.array(params.get("N_carb"), dtype=np.float64))
            self.N_amine = np.atleast_1d(np.array(params.get("N_amine"), dtype=np.float64))
            self.N_his = np.atleast_1d(np.array(params.get("N_his"), dtype=np.float64))
            self.N_nterm = np.atleast_1d(np.array(params.get("N_nterm"), dtype=np.float64))
            self.N_tyr = np.atleast_1d(np.array(params.get("N_tyr"), dtype=np.float64))

            # Linear driving force rate constant
            self.k_LDF = np.array(params.get("k_LDF"), dtype=np.float64)

            # Warning for unsupported resin types
            if self.resin_type not in ["CEX", "AEX"]:
                raise ValueError(f"Unsupported resin_type '{self.resin_type}' for the pH-dependent SMA isotherm. Expected 'CEX' or 'AEX'.")

        # Protein Chromatography, Carta & Jungbauer, 2020
        elif self.model_name in ["sma"]:
            self.type_id = self.MODEL_SMA
            print("Initializing SMA isotherm...")

            # SMA equilibrium, characteristic charge, and steric factor parameters
            self.K_sma = np.atleast_1d(np.array(params.get("K_sma"), dtype=np.float64))
            self.nu = np.atleast_1d(np.array(params.get("nu"), dtype=np.float64))
            self.sigma = np.atleast_1d(np.array(params.get("sigma"), dtype=np.float64))

            # Linear driving force rate constant
            self.k_LDF = np.array(params.get("k_LDF"), dtype=np.float64)

            # Warning for unsupported resin types
            if self.resin_type not in ["CEX", "AEX"]:
                raise ValueError(f"Unsupported resin_type '{self.resin_type}' for the SMA isotherm. Expected 'CEX' or 'AEX'.")

        else:
            raise ValueError(f"Unsupported isotherm model selection: '{self.model_name}'")

    def get_jit_args(self):
        """
        Package all isotherm parameters into a fixed-order tuple ready to be
        unpacked directly into Numba JIT-compiled isotherm kernels.

        Returns
        -------
        jit_args : tuple of 31 elements
            Ordered parameter tuple:
            (type_id, K_vec, q_vec, B_vec, a_radius, phi, kappa, qm, b, Km,
             gamma, beta, A_si, T, Z_ref, log10_Delta_i, Delta_i, Gamma, zeta,
             pKL, Delta_G0i, Delta_G0s, nu0, N_carb, N_amine, N_his, N_nterm,
             N_tyr, K_sma, nu, sigma).
            Note: self.k_LDF and self.A_s0 are not part of this tuple.

        -------------------------------------------------------------------------
        HOW TO EXTEND GET_JIT_ARGS:
        - All JIT-compiled residual dispatcher functions expect a unified,
          fixed-structure tuple.
        - When adding new parameters for future models (e.g., MMCIIC),
          append the new attributes to the end of this returned tuple.
        - Ensure the order of items in this tuple matches the signature expected
          by your Numba JIT residual wrapper/dispatcher.
        -------------------------------------------------------------------------
        """
        return (
            self.type_id,
            self.K_vec,
            self.q_vec,
            self.B_vec,
            self.a_radius,
            self.phi,
            self.kappa,
            self.qm,
            self.b,
            self.Km,
            self.gamma,
            self.beta,
            self.A_si,
            self.T,
            self.Z_ref,
            self.log10_Delta_i,
            self.Delta_i,
            self.Gamma,
            self.zeta,
            self.pKL,
            self.Delta_G0i,
            self.Delta_G0s,
            self.nu0,
            self.N_carb,
            self.N_amine,
            self.N_his,
            self.N_nterm,
            self.N_tyr,
            self.K_sma,
            self.nu,
            self.sigma,
        )
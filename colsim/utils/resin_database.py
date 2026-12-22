# resin_database.py
"""
resin_database.py
-----------------
A lookup table for common chromatography resins.

This file separates chemical and physical resin data from simulation logic.
The pKa values included in this library were experimentally determined in the
Vecchiarello Lab at the University of Virginia in 2026 according to the method
in Pabst & Carta (2007), J. Chrom. A.

Usage
-----
    from utils.resin_database import get_resin
    data = get_resin("Capto DEAE")

Resin Entry Schema & Unit Conventions
-------------------------------------
Each entry in RESINS maps a canonical resin key to a dictionary with:
- full_name            : str, display name of the commercial resin
- resin_type           : str, exchange mode ("CEX" or "AEX"; mixed-mode CEX/AEX
                         resins map to "CEX" or "AEX" for the electrostatic solver)
- particle_dia_microns : float, mean bead diameter in micrometers (um)
- porosity_intra       : float or None, intraparticle pore porosity (dimensionless
                         void fraction; None falls back to chroma_config.py)
- sites                : list of dict, ionizable ligand site definitions, each
                         containing:
                         - name     : str, site identifier
                         - pka      : float, acid dissociation constant (dimensionless)
                         - capacity : float, total ionic site capacity in M
                                      (mol/L particle volume)
"""


def _normalize_key(name):
    """
    Normalize a resin identifier for flexible dictionary lookup.

    Strips leading/trailing whitespace, converts to lowercase, and collapses
    underscores, hyphens, and repeated spaces into single spaces.

    Parameters
    ----------
    name : str
        Raw resin name or key (e.g., "Capto_DEAE", "Capto-DEAE", "capto deae").

    Returns
    -------
    normalized : str
        Canonical lowercase space-separated lookup key.
    """
    return " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())


RESINS = {
    # --- Weak Cation Exchange Resins (CEX) ---
    "CM_Sepharose_FF": {
        # Cytiva
        "full_name": "CM Sepharose FF",
        "resin_type": "CEX",
        "particle_dia_microns": 90.0,
        "porosity_intra": 0.84,
        "sites": [
            {"name": "Carboxyl", "pka": 5.12, "capacity": 0.100}  # Mfg: 0.100 - 0.120 M
        ],
    },

    # --- Mixed-Mode Weak Cation Exchange Resins (MMCEX -> solver type 'CEX') ---
    "Nuvia_cPrime": {
        # Bio-Rad
        "full_name": "Nuvia cPrime",
        "resin_type": "CEX",
        "particle_dia_microns": 70.0,
        "porosity_intra": None,  # Not yet measured; falls back to chroma_config.py
        "sites": [
            {"name": "Weak_CEX", "pka": 5.51, "capacity": 0.123}  # Mfg capacity: 0.103 - 0.143 M
        ],
    },
    "Capto_MMC": {
        # Cytiva
        "full_name": "Capto MMC",
        "resin_type": "CEX",
        "particle_dia_microns": 75.0,
        "porosity_intra": None,
        "sites": [
            {"name": "Weak_CEX", "pka": 5.65, "capacity": 0.080}  # Mfg capacity: 0.070 - 0.090 M
        ],
    },
    "Toyopearl_MX-Trp-650M": {
        # Tosoh
        "full_name": "Toyopearl MX-Trp-650M",
        "resin_type": "CEX",
        "particle_dia_microns": 75.0,  # Mfg: 50 - 100 um
        "porosity_intra": None,
        "sites": [
            {"name": "Weak_CEX", "pka": 4.93, "capacity": 0.110}  # Mfg capacity: 0.080 - 0.150 M
        ],
    },

    # # --- Weak Anion Exchange Resins (AEX) ---
    # "Capto_DEAE": {
    #     # Cytiva
    #     "full_name": "Capto DEAE",
    #     "resin_type": "AEX",
    #     "particle_dia_microns": 90.0,
    #     "porosity_intra": None,
    #     "sites": [
    #         {"name": "DEAE", "pka": 10.5, "capacity": 0.320}  # pKa not measured yet; Mfg capacity: 0.290 - 0.350 M
    #     ],
    # },
    # "Poros_50D": {
    #     # ThermoFisher
    #     "full_name": "Poros 50D",
    #     "resin_type": "AEX",
    #     "particle_dia_microns": 60.0,  # Estimated; not reported by manufacturer
    #     "porosity_intra": None,
    #     "sites": [
    #         {"name": "DEAE", "pka": 10.5, "capacity": 0.010}  # pKa not measured yet
    #     ],
    # },

    # # --- Mixed-Mode Weak Anion Exchange Resins (MMAEX -> solver type 'AEX') ---
    # "Nuvia_wPrime_2A": {
    #     # Bio-Rad
    #     "full_name": "Nuvia wPrime 2A",
    #     "resin_type": "AEX",
    #     "particle_dia_microns": 50.0,
    #     "porosity_intra": None,
    #     "sites": [
    #         {"name": "Weak_AEX", "pka": 10.5, "capacity": 0.075}  # Mfg capacity: 0.060 - 0.090 M
    #     ],
    # },

}

# Pre-build normalized lookup map so matching is case-, space-, and hyphen-insensitive
_RESIN_LOOKUP = {_normalize_key(k): v for k, v in RESINS.items()}


def get_resin(name, allow_missing=False):
    """
    Retrieve resin properties by name (case-, space-, underscore-, and
    hyphen-insensitive).

    Parameters
    ----------
    name : str
        Resin identifier (e.g., "Capto DEAE", "CM_Sepharose_FF",
        "Toyopearl MX-Trp-650M").
    allow_missing : bool, optional
        If True, returns None instead of raising ValueError when name is
        empty or not found in RESINS (default: False).

    Returns
    -------
    resin_data : dict or None
        Dictionary of resin properties from RESINS (see module docstring for
        schema and units), or None if not found and allow_missing is True.

    Raises
    ------
    ValueError
        If allow_missing is False and name is empty or does not match any
        entry in RESINS.

    Notes
    -----
    Returns a direct reference to the stored dictionary; callers that mutate
    the returned dictionary should wrap it with copy.deepcopy().
    """
    if not name:
        if allow_missing:
            return None
        raise ValueError("Resin name cannot be empty.")

    key = _normalize_key(name)
    if key in _RESIN_LOOKUP:
        return _RESIN_LOOKUP[key]

    if allow_missing:
        return None

    available = ", ".join(sorted(RESINS.keys()))
    raise ValueError(f"Resin '{name}' not found. Available: {available}")
# buffer_database.py
"""
buffer_database.py
------------------
A lookup table for common chromatography buffers.
This file separates chemical data from simulation logic.

Reference Conditions
--------------------
All pka values represent thermodynamic (zero ionic strength, I = 0)
dissociation constants at 25 deg C. Ionic-strength adjustments (Davies
equation) are applied downstream by buffer_calculator.MultiBufferCalculator.

Schema for Adding New Buffers
-----------------------------
Add a lowercase key to BUFFERS mapping to a dictionary with:

- "pka" : list of float
    Thermodynamic pKa values (listed ascending by convention; sorted
    internally by the speciation calculator).
- "base_charge" : int
    Formal charge of the fully deprotonated form of the buffer. The
    speciation solver computes all protonation-state charges as
    z_i = base_charge + i for i = 0, 1, ..., len(pka), so the fully
    protonated charge is base_charge + len(pka).
- "full_name" : str
    Display-formatted buffer name used in console logs and plots.

Usage
-----
    from utils.buffer_database import get_buffer
    data = get_buffer("acetate")
"""

BUFFERS = {
    # --- ACIDS (Anionic Buffers) ---
    # These buffers start neutral (0) when fully protonated and become
    # progressively more negative as pH increases (0 -> -1 -> -2 -> ...).
    "acetate": {
        "pka": [4.76],
        "base_charge": -1,  # 0 -> -1
        "full_name": "Acetate",
    },
    "carbonate": {
        "pka": [6.35, 10.33],
        "base_charge": -2,  # 0 -> -1 -> -2
        "full_name": "Carbonate",
    },
    "citrate": {
        "pka": [3.13, 4.76, 6.40],
        "base_charge": -3,  # 0 -> -1 -> -2 -> -3
        "full_name": "Citrate",
    },
    "formate": {
        "pka": [3.75],
        "base_charge": -1,  # 0 -> -1
        "full_name": "Formate",
    },
    "hepes": {
        "pka": [7.48],
        "base_charge": -1,  # Zwitterionic (0) -> Anionic (-1); omits low pKa1 (~3.0)
        "full_name": "HEPES",
    },
    "mes": {
        "pka": [6.21],
        "base_charge": -1,  # Zwitterionic (0) -> Anionic (-1)
        "full_name": "MES",
    },
    "phosphate": {
        "pka": [2.15, 7.21, 12.33],
        "base_charge": -3,  # 0 -> -1 -> -2 -> -3
        "full_name": "Phosphate",
    },
    "succinate": {
        "pka": [4.21, 5.64],
        "base_charge": -2,  # 0 -> -1 -> -2
        "full_name": "Succinate",
    },
    # Add additional acidic buffers here (use lowercase dictionary keys)

    # --- BASES & ZWITTERIONS (Cationic / Amphoteric Buffers) ---
    # These buffers start positively charged when fully protonated and become
    # neutral or negative as pH increases (fully protonated charge = base_charge + len(pka)).
    "tris": {
        "pka": [8.06],
        "base_charge": 0,   # +1 -> 0
        "full_name": "Tris",
    },
    "bis-tris": {
        "pka": [6.46],
        "base_charge": 0,   # +1 -> 0
        "full_name": "Bis-Tris",
    },
    "histidine": {
        "pka": [1.82, 6.00, 9.17],
        "base_charge": -1,  # +2 -> +1 -> 0 (zwitterion) -> -1
        "full_name": "Histidine",
    },
    "glycine": {
        "pka": [2.35, 9.78],
        "base_charge": -1,  # +1 -> 0 (zwitterion) -> -1
        "full_name": "Glycine",
    },
    # Add additional basic/zwitterionic buffers here (use lowercase dictionary keys)
}


def get_buffer(name):
    """
    Retrieve buffer chemical properties by name (case- and whitespace-insensitive).

    Parameters
    ----------
    name : str
        Name of the buffer to look up (e.g., "Acetate", "TRIS", "bis-tris").

    Returns
    -------
    dict
        Buffer properties dictionary with keys "pka" (list of float),
        "base_charge" (int), and "full_name" (str).

    Raises
    ------
    ValueError
        If name does not match any entry in BUFFERS.
    """
    key = name.lower().strip()
    if key in BUFFERS:
        return BUFFERS[key]
    else:
        # Provide a helpful error message listing valid options
        available = ", ".join(sorted(BUFFERS.keys()))
        raise ValueError(f"Buffer '{name}' not found. Available: {available}")
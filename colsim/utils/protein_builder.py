# protein_builder.py
"""
protein_builder.py
------------------
Protein titration and net-charge calculator built from residue-level pKa CSV
tables.

This module defines ProteinBuilder, which loads exposed/titratable residue
pKa predictions from a CSV file (such as PROPKA or structure-based pKa
analysis outputs), partitions residues into acidic and basic groups, and
provides Henderson-Hasselbalch net-charge and isoelectric-point (pI)
calculations.

Residue Classification & Charge Model
-------------------------------------
- Acidic residues (charge 0 when protonated, -1 when deprotonated):
      ASP, GLU, TYR, C- (C-terminus)
      z_acidic = sum( -1 / (1 + 10^(pKa - pH)) )
- Basic residues (charge +1 when protonated, 0 when deprotonated):
      LYS, ARG, HIS, N+ (N-terminus)
      z_basic  = sum( +1 / (1 + 10^(pH - pKa)) )

CSV Input Convention
--------------------
The input CSV must contain at least 5 columns (with a header row):
- Column 0 (index 0) : Residue name/code (e.g., "ASP", "GLU", "HIS", "LYS",
                       "ARG", "TYR", "N+", "C-").
- Column 4 (index 4) : Predicted or assigned residue pKa value (float).

Unit Conventions
----------------
- pH, pKa, pI : dimensionless (base-10 log scale)
- Net charge  : elementary charges per protein molecule (e / molecule, or
                equivalents per mole of protein)
"""

import os
import numpy as np
import pandas as pd


class ProteinBuilder:
    """
    Represents a titratable protein constructed from a residue-level pKa CSV.

    Parses residue identities and pKa values on initialization, separates them
    into acidic and basic arrays, and evaluates net molecular charge and
    isoelectric point (pI) across solution pH.

    Attributes
    ----------
    residues : np.ndarray of str, shape (n_residues,)
        Trimmed, uppercase residue identifiers extracted from column 0 of the
        input CSV.
    pkas : np.ndarray of float, shape (n_residues,)
        Residue pKa values extracted from column 4 of the input CSV.
    acidic_pkas : np.ndarray of float
        pKa values for acidic residues (ASP, GLU, TYR, C-).
    basic_pkas : np.ndarray of float
        pKa values for basic residues (LYS, ARG, HIS, N+).
    """

    def __init__(self, csv_path):
        """
        Load residue pKa data from a CSV file and partition into acidic and
        basic residue arrays.

        Parameters
        ----------
        csv_path : str or os.PathLike
            Path to the residue-level pKa CSV file. Column 0 must hold residue
            names and column 4 must hold numeric pKa values.

        Raises
        ------
        FileNotFoundError
            If csv_path does not exist on disk.
        """
        # Force it to be a 1D numpy array so the math always works

        # 1. Check if the file exists and halt if it doesn't
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Protein pKa file not found at: {csv_path}")

        print("\nFound protein pKa file, loading data...")
        df = pd.read_csv(csv_path)

        # 2. Extract columns and immediately convert them to NumPy arrays
        # to ensure downstream math compatibility
        self.residues = df.iloc[:, 0].to_numpy()  # column 1 (0-indexed: col 0)
        self.pkas = df.iloc[:, 4].to_numpy()      # column 5 (0-indexed: col 4)

        # Ensure they are numpy arrays
        self.pkas = np.array(self.pkas)

        # Sort into Acidic and Basic arrays immediately
        acidic_residues = ['ASP', 'GLU', 'TYR', 'C-']  # C- is C-terminus
        basic_residues = ['LYS', 'ARG', 'HIS', 'N+']   # N+ is N-terminus

        if self.residues is not None and len(self.residues) > 0:
            self.residues = np.char.strip(np.char.upper(self.residues.astype(str)))
            acidic_mask = np.isin(self.residues, acidic_residues)
            basic_mask = np.isin(self.residues, basic_residues)

            self.acidic_pkas = self.pkas[acidic_mask]
            self.basic_pkas = self.pkas[basic_mask]
        else:
            # Fallback if no residue names are provided
            self.acidic_pkas = self.pkas[self.pkas < 7.0]
            self.basic_pkas = self.pkas[self.pkas >= 7.0]

        # print(f"protein_builder.py acidic pKa list: {self.acidic_pkas}")
        # print(f"protein_builder.py basic pKa list: {self.basic_pkas}")

    def calculate_charge_at_pH(self, pH):
        """
        Calculate the net formal charge of the protein at a given pH using
        the Henderson-Hasselbalch equation.

        Parameters
        ----------
        pH : float
            Solution pH at which to evaluate residue protonation states.

        Returns
        -------
        charge : float
            Net protein charge in elementary charges per molecule (negative
            above pI, positive below pI). NaN entries in acidic_pkas or
            basic_pkas are ignored.
        """
        z_acidic = 0.0
        z_basic = 0.0

        for pka in self.acidic_pkas:
            if not np.isnan(pka):
                z_acidic -= 1.0 / (1.0 + 10.0**(pka - pH))

        for pka in self.basic_pkas:
            if not np.isnan(pka):
                z_basic += 1.0 / (1.0 + 10.0**(pH - pka))

        charge = z_acidic + z_basic

        # print(f"At pH {pH:.2f}, protein net charge = {charge:.4f} (Acidic: {z_acidic:.4f}, Basic: {z_basic:.4f})")
        return charge

    def calculate_isoelectric_point(self, pH_range=(0.0, 14.0), tol=1e-6):
        """
        Calculate the isoelectric point (pI) of the protein via bisection.

        Finds the pH within pH_range where calculate_charge_at_pH(pH) == 0,
        exploiting the monotonic decrease of protein net charge with increasing
        pH. Prints a non-fatal warning if the pI cannot be bracketed within
        pH_range.

        Parameters
        ----------
        pH_range : tuple of (float, float), optional
            Lower and upper pH search bounds (default: (0.0, 14.0)).
        tol : float, optional
            Bisection interval convergence tolerance in pH units
            (default: 1e-6).

        Returns
        -------
        pI : float
            Estimated isoelectric point (pH of zero net charge). Returns 7.0
            with a warning if no titratable charge is present, or clamps to
            an endpoint of pH_range with a warning if the charge does not cross
            zero within the search interval.
        """
        low, high = pH_range
        charge_low = self.calculate_charge_at_pH(low)
        charge_high = self.calculate_charge_at_pH(high)

        if charge_low == 0.0 and charge_high == 0.0:
            print(
                f"WARNING: Protein has zero net charge across pH {low:.1f}-{high:.1f} "
                f"(no titratable residues found); defaulting pI to 7.0."
            )
            return 7.0
        elif charge_low <= 0.0:
            print(
                f"WARNING: Protein net charge is already <= 0 ({charge_low:.3f}) at pH {low:.1f}. "
                f"Isoelectric point lies at or below pH {low:.1f}; clamping pI to {low:.2f}."
            )
            return float(low)
        elif charge_high >= 0.0:
            print(
                f"WARNING: Protein net charge is still >= 0 ({charge_high:.3f}) at pH {high:.1f}. "
                f"Isoelectric point lies at or above pH {high:.1f}; clamping pI to {high:.2f}."
            )
            return float(high)

        while high - low > tol:
            mid = (low + high) / 2.0
            charge = self.calculate_charge_at_pH(mid)
            if charge > 0:
                low = mid
            else:
                high = mid
        pI = (low + high) / 2.0
        # print(f"Calculated protein isoelectric point (pI): {pI:.4f}")
        return pI


if __name__ == '__main__':
    # This is the 'colsim' folder
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Go up one level to 'Python-chromatography-model-base-full'
    base_dir = os.path.dirname(script_dir)

    # Now build the path starting from base_dir
    target_dir = os.path.join(
        base_dir,
        "pka", "results", "protein_pka_analysis",
        # "Blank_protein"
        "NISTmAb_from_mmcif_rsasa_20%"
        # "2ESK_relaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000_rsasa_20%"
    )

    csv_file_path = os.path.join(
        target_dir,
        # "Basic_protein_basic_residues.csv"
        "NISTmAb_from_mmcif_pka_exposed_residues.csv"
        # "2ESK_relaxed_rank_001_alphafold2_multimer_v3_model_3_seed_000_pka_exposed_residues.csv"
    )

    # Pass the path into the builder
    mAb_A = ProteinBuilder(csv_path=csv_file_path)

    charge = mAb_A.calculate_charge_at_pH(7.0)

    pI = mAb_A.calculate_isoelectric_point()

    print("Residues Array:", mAb_A.residues)
    print("pKas Array:", mAb_A.pkas)
    print(f"The mAb charge at pH = 7.0: {charge}")
    print(f"The pI of the mAb is: {pI}")
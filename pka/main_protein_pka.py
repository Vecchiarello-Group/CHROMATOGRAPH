#%%
from .utils.pka_from_pdb import residues_pka_from_pdb
from .utils.sasa_from_pdb import residues_sasa_calculation
from .utils.plotting_exposed_residues import plot_exposed_residues
from .utils.pka_exposed_titratables_residues import obtain_pka_exposed_titratables_residues
from .utils.checking_pdb_format import get_pdb
import os

class Protein_pKa_Analysis:
    """
    Class to analyze a protein structure from a PDB file.
    Can calculate SASA, pKa, and visualize residues based on SASA.
    """
    
    def __init__(
                self,
                input_file_path,
                output_dir="results/protein_pka_analysis",
                probe_radius=1.4,
                ph_value=7.0,
                clean_pdb=False,
                relative_sasa_threshold=0.2
                ):
        """
        Initialize the protein analysis object.

        Parameters
        ----------
        pdb_file : str
            Path to the PDB file.
        output_dir : str, optional
            Folder to save outputs (default: "results").∏
        probe_radius : float, optional
            Probe radius for SASA calculation (default: 1.4 Å).
        ph_value : float, optional
            pH for pKa calculations (default: 7.0).
        """
        # ----------------------------
        # 1. Info PDB
        # ----------------------------
        self.pdb_file_path = get_pdb(
                                    input_file_path,
                                     clean_pdb=clean_pdb
                                     )
        self.pdb_name = os.path.splitext(os.path.basename(self.pdb_file_path))[0]
        
        # ----------------------------
        # 2. SASA threshold
        # ----------------------------
        self.relative_sasa_threshold = relative_sasa_threshold

        # Convertir 0.2 → 20%, 0.15 → 15%
        percent_value = int(relative_sasa_threshold * 100)
        threshold_str = f"{percent_value}%"

        # ----------------------------
        # 3. Results directory
        # ----------------------------
        # results/<PDB>_rsasa_#%/
        self.base_output_dir = output_dir
        self.output_dir = os.path.join(output_dir, f"{self.pdb_name}_rsasa_{threshold_str}")

        # Crear el directorio
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.probe_radius = probe_radius
        self.ph_value = ph_value
        self.relative_sasa_threshold = relative_sasa_threshold
        self.sasa_df = None
        self.pka_df = None

    def get_residues_pka_from_pdb(self):
        """Calculate pKa values and store results in self.pka_df."""
        self.pka_df = residues_pka_from_pdb(self.pdb_file_path,self.output_dir)
        return self.pka_df
        
    def get_residues_sasa_calculation(self):
        """Calculate SASA and store results in self.sasa_df."""
        self.sasa_df = residues_sasa_calculation(self.pdb_file_path, self.probe_radius, self.output_dir)
        return self.sasa_df
        
    def get_plot_exposed_residues(self, csv_file=None):
            """Visualize protein with residues exposed colored based on SASA."""
            plot_exposed_residues(csv_file, self.pdb_file_path, self.output_dir)
    def get_pka_exposed_residues(self, plot=False, return_csv_path=False):
        """
        Calculate pKa, SASA and generate exposed titratable + terminus table.

        Parameters
        ----------
        plot : bool, optional
            Generate plot of exposed residues.
        return_csv_path : bool, optional
            If True, return the path to the generated CSV file.

        Returns
        -------
        str or None
            Path to the CSV file if return_csv_path=True, otherwise None.
        """

        # --- Calculate pKa and SASA ---
        df_full_residues_pka = self.get_residues_pka_from_pdb()
        df_residues_sasa = self.get_residues_sasa_calculation()

        # --- Filter exposed residues ---
        df_residues_exposed = obtain_pka_exposed_titratables_residues(
            df_pka=df_full_residues_pka,
            df_sasa=df_residues_sasa,
            relative_sasa_threshold=self.relative_sasa_threshold
        )

        # --- Save CSV ---
        output_csv = os.path.join(
            self.output_dir,
            f"{self.pdb_name}_pka_exposed_residues.csv"
        )
        df_residues_exposed.to_csv(output_csv, index=False)

        print(f"💾 Saved: {output_csv}")

        # --- Optional plot ---
        if plot:
            self.get_plot_exposed_residues(csv_file=output_csv)

        if return_csv_path:
            return output_csv






# %%

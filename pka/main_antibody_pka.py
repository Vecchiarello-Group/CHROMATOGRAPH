import os
import pandas as pd
from .utils.colab_fold_antibody_runner import AntibodyPredictionRunner
from .utils.get_antibody_splitting import split_antibody_sequences
from .main_protein_pka import Protein_pKa_Analysis
from .utils.get_antibody_pka import process_antibody_fab_fc_csvs 

class Antibody_pKa_Analysis:
    """
    Pipeline to predict antibody structure and analyze exposed pKa residues.

    Methods
    -------
    run_prediction()
        Splits antibody sequence and runs ColabFold predictions for Fab and Hinge+Fc.
    run_pka_analysis(relative_sasa_threshold=0.2, plot=True)
        Performs pKa analysis on predicted PDBs, post-processes CSVs, and merges into a single antibody CSV.
    """

    def __init__(
                self,
                input_file,
                job_name,
                hinge_start=None,
                hinge_end=None,
                plotting=True,
                num_relax=1,
                clean_pdb=False
                ):
        
        self.input_file = input_file
        self.job_name = job_name
        self.hinge_start = hinge_start
        self.hinge_end = hinge_end
        self.plotting = plotting
        self.num_relax = num_relax
        self.clean_pdb = clean_pdb

        # Result placeholders
        self.fab_path = None
        self.hinge_fc_path = None
        self.best_structures = None
        self.pka_results = None
        self.final_csv = None

    def run_prediction(self):
        """
        Splits antibody sequences and runs ColabFold predictions for Fab and Hinge+Fc fragments.

        Returns
        -------
        dict
            Dictionary with best PDB paths:
            {
                "Fab": {query_name: pdb_path},
                "Hinge_Fc": {query_name: pdb_path}
            }
        """

        # --- Run ColabFold predictions ---
        print("🔹 Running ColabFold predictions...")
        runner = AntibodyPredictionRunner(
                                            input_file_antibody=self.input_file,
                                            job_name=self.job_name,
                                            hinge_start=self.hinge_start,
                                            hinge_end=self.hinge_end,
                                            plotting_best_prediction=self.plotting,
                                            num_relax=self.num_relax
                                        )
        
        self.best_structures = runner.run_prediction()
        
        print("🔹 Prediction finished.")
        return self.best_structures

    def run_pka_analysis(
                        self,
                        relative_sasa_threshold=0.2,
                        ):
        """
        Runs pKa analysis on predicted PDBs and processes Fab/Hinge+Fc CSVs.

        Returns
        -------
        str
            Path to merged antibody CSV with exposed residues.
        """
        if self.best_structures is None:
            raise RuntimeError("You must run `run_prediction()` before pKa analysis.")

        print("🔹 Running pKa analysis on predicted structures...")
        results = {}

        # --- Run pKa analysis for each fragment ---
        for fragment_name, fragment_results in self.best_structures.items():
            results[fragment_name] = {}
            for query, pdb_path in fragment_results.items():
                print(f"\n🔹 Protein Structure Prediction of {query}")
                print(f"🔹 PDB path: {pdb_path}")

                protein = Protein_pKa_Analysis(
                                                input_file_path=str(pdb_path),
                                                relative_sasa_threshold=relative_sasa_threshold,
                                                output_dir=f"results/protein_pka_analysis/{self.job_name}",
                                                clean_pdb=self.clean_pdb
                                            )
                csv_path = protein.get_pka_exposed_residues(
                                                            plot=self.plotting,
                                                            return_csv_path=True
                                                            )
                results[fragment_name][query] = csv_path

        self.pka_results = results

        # --- Post-process Fab/Fc CSVs and merge to obtain Full Antibody ---
        self.final_csv = process_antibody_fab_fc_csvs(
                                                        self.pka_results,
                                                        self.job_name
                                                        )
        
        print(f"\n💾 Final antibody CSV: {self.final_csv}")
        
        return self.final_csv

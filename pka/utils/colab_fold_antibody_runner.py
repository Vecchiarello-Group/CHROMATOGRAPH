import os
from .colab_fold_config import ColabFoldConfig
from .colab_fold_runner import colab_fold_runner
from .get_best_pdbs import get_best_pdbs
from .get_antibody_splitting import split_antibody_sequences  


class AntibodyPredictionRunner:
    """
    Automates antibody structure prediction using ColabFold for Fab and Hinge+Fc fragments.

    This class accepts an input antibody sequence file (FASTA or CSV), optionally takes
    hinge positions, splits the sequence into Fab and Hinge+Fc regions, and runs
    ColabFold predictions for each fragment.

    Attributes:
        input_file_antibody (str): Path to the initial antibody input file (FASTA or CSV) with Heavy and Light chains.
        job_name (str): Base name for ColabFold jobs.
        hinge_start (int, optional): Start position of hinge region in heavy chain.
        hinge_end (int, optional): End position of hinge region in heavy chain.
        plotting_best_prediction (bool): Whether to enable plotting of predicted structures.
        num_relax (int): Number of relaxation iterations to run.
        fab_path (str): Path to the generated Fab FASTA file (relative to 'files/' folder).
        hinge_fc_path (str): Path to the generated Hinge+Fc FASTA file (relative to 'files/' folder).
    """

    def __init__(
        self,
        input_file_antibody,        # initial heavy+light input file (FASTA or CSV)
        job_name,                   # base job name
        hinge_start=None,           # optional hinge start (1-based)
        hinge_end=None,             # optional hinge end (1-based)
        plotting_best_prediction=True,  # optional, enable plotting
        num_relax=1                 # optional, run relaxation
    ):
        """
        Initializes the AntibodyPredictionRunner.

        Splits the input antibody sequence file into Fab and Hinge+Fc regions.

        Args:
            input_file_antibody (str): Path to FASTA or CSV file containing heavy and light chains.
            job_name (str): Base name for the prediction job.
            hinge_start (int, optional): 1-based start of hinge (default None; will be estimated if not provided).
            hinge_end (int, optional): 1-based end of hinge (default None; will be estimated if not provided).
            plotting_best_prediction (bool, optional): Whether to enable plotting of predicted structures (default True).
            num_relax (int, optional): Number of relaxation iterations for ColabFold (default 1).
        """
        self.input_file_antibody = input_file_antibody
        self.job_name = job_name
        self.hinge_start = hinge_start
        self.hinge_end = hinge_end
        self.plotting_best_prediction = plotting_best_prediction
        self.num_relax = num_relax

        # Split input file into Fab and Hinge+Fc sequences
        print("🔹 Splitting antibody sequences into Fab and Hinge+Fc...")
        self.fab_path, self.hinge_fc_path = split_antibody_sequences(
                                                                    input_file=self.input_file_antibody,
                                                                    hinge_start=self.hinge_start,
                                                                    hinge_end=self.hinge_end
                                                                )

    def _prepare_config(self, fragment_name, input_file_fab_or_fc):
        """
        Prepare a ColabFoldConfig object for a given fragment.

        Args:
            fragment_name (str): Name of the fragment ('Fab' or 'Hinge_Fc').
            input_file_fab_or_fc (str): Path to the FASTA file of the fragment.

        Returns:
            ColabFoldConfig: Configured ColabFold job object.
        """
        job_fragment_name = f"{fragment_name}_{self.job_name}"
        config = ColabFoldConfig(job_fragment_name, input_file_fab_or_fc)
        config.update(
                    is_complex=True,
                    plotting_best_prediction=self.plotting_best_prediction,
                    num_relax=self.num_relax,
                    pair_mode='unpaired_paired',
                    model_type='alphafold2_multimer_v3',
                    num_recycles=48,
                    relax_max_iterations=self.num_relax,
                    msa_mode='mmseqs2_uniref_env'
                )
        return config

    def run_prediction(self):
        """
        Run ColabFold predictions for both Fab and Hinge+Fc fragments.

        Returns:
            dict: Dictionary containing best PDB file paths for each fragment:
                - 'Fab': list of best PDB paths for Fab fragment.
                - 'Hinge_Fc': list of best PDB paths for Hinge+Fc fragment.
        """
        results = {}

        # --- Fab ---
        print("🔹 Running Fab prediction...")
        fab_config = self._prepare_config("Fab", self.fab_path)
        fab_result = colab_fold_runner(fab_config)
        fab_best = get_best_pdbs(fab_result)
        results["Fab"] = fab_best

        # --- Hinge_Fc ---
        print("🔹 Running Hinge_Fc prediction...")
        hinge_fc_config = self._prepare_config("Hinge_Fc", self.hinge_fc_path)
        hinge_fc_result = colab_fold_runner(hinge_fc_config)
        hinge_fc_best = get_best_pdbs(hinge_fc_result)
        results["Hinge_Fc"] = hinge_fc_best

        return results

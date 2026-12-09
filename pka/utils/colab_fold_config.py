# ============================================================
# Configuration class for ColabFold batch runner
# ============================================================

class ColabFoldConfig:
    """
    ColabFold configuration. job_name and file_name must always be passed.
    All other parameters have default values, which can be overridden.
    
    Notes
    -----------------
    ColabFold:
        Mirdita M, Schütze K, Moriwaki Y, Heo L, Ovchinnikov S, Steinegger M. 
        "ColabFold - Making protein folding accessible to all." 
        Nature Methods (2022). doi:10.1038/s41592-022-01488-1

    AlphaFold:
        Jumper et al. "Highly accurate protein structure prediction with AlphaFold."
        Nature (2021). doi:10.1038/s41586-021-03819-2

    AlphaFold-multimer:
        Evans et al. "Protein complex prediction with AlphaFold-Multimer."
        BioRxiv (2022). doi:10.1101/2021.10.04.463034v2
    """
    def __init__(self, job_name: str, file_name: str, **kwargs):
        # ============================================================
        # Job name, used to create output directory
        # ============================================================
        self.job_name = job_name
        
        # ============================================================
        # Input settings
        # ============================================================
        # Input file name located in 'files' folder
        self.file_name = file_name
        
        # True = multimer prediction, False = monomer
        self.is_complex = kwargs.get("is_complex", False)
        
        # Use templates from a directory
        self.use_templates = kwargs.get("use_templates", False)
        # Directory name located in 'files' folder (or None)
        self.name_directory_with_template = kwargs.get("name_directory_with_template", None)   #'NISTmAb_pdb_template'
        
        # ============================================================
        # MSA (Multiple Sequence Alignment) and relaxation settings
        # ============================================================
        # 0 = no relaxation, 1 = relax top-ranked model, 5 = relax all 5 predicted models
        self.num_relax = kwargs.get("num_relax", 0)
        
        # MSA mode: "mmseqs2_uniref_env", "mmseqs2_uniref", "single_sequence", "custom"
        self.msa_mode = kwargs.get("msa_mode", "mmseqs2_uniref_env")
        
        # Pairing mode for multimers: "unpaired_paired", "paired", "unpaired"
        self.pair_mode = kwargs.get("pair_mode", "unpaired")
        
        # ============================================================
        # Model settings
        # ============================================================
        # Model type: "alphafold2_ptm", "alphafold2_multimer_v1/v2/v3", "deepfold_v1", "alphafold2"
        self.model_type = kwargs.get("model_type", "alphafold2_multimer_v3")
        
        # Number of recycling steps (int, e.g., 20)
        self.num_recycles = kwargs.get("num_recycles", 20)
        
        # Early stop tolerance for recycling (float, 0.0=no early stop)
        self.recycle_early_stop_tolerance = kwargs.get("recycle_early_stop_tolerance", 0.5)
        
        # Maximum AMBER relax iterations (int)
        self.relax_max_iterations = kwargs.get("relax_max_iterations", 200)
        
        # Pairing strategy: "greedy" or "complete"
        self.pairing_strategy = kwargs.get("pairing_strategy", "greedy")
        
        # Calculate extra pairwise pTM/iPTM scores (bool)
        self.calc_extra_ptm = kwargs.get("calc_extra_ptm", False)
        
        # ============================================================
        # Sampling / uncertainty
        # ============================================================
        # Maximum number of sequences in MSA (None = auto)
        self.max_msa = kwargs.get("max_msa", None)
        
        # Number of seeds for prediction (int)
        self.num_seeds = kwargs.get("num_seeds", 1)
        
        # Enable dropout during inference (bool)
        self.use_dropout = kwargs.get("use_dropout", False)
        
        # Stop at score (int)
        self.stop_at_score = kwargs.get("stop_at_score", 100)
        
        # Rank models automatically (str)
        self.rank_by = kwargs.get("rank_by", "auto")
        
        # ============================================================
        # Save / output options
        # ============================================================
        # Plot only the best prediction ranked by ColabFold
        self.plotting_best_prediction = kwargs.get("plotting_best_prediction", True)
        self.save_all = kwargs.get("save_all", False)
        self.save_recycles = kwargs.get("save_recycles", False)
        
        # PNG image resolution
        self.dpi = kwargs.get("dpi", 200)
        
        self.keep_existing_results = kwargs.get("keep_existing_results", False)
        
        self.user_agent = kwargs.get("user_agent", "testing@example.com")
        
    def update(self, **kwargs):
        """
        Permite actualizar cualquier parámetro después de crear la instancia.
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise AttributeError(f"ColabFoldConfig has no attribute '{key}'")

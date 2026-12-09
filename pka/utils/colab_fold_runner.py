import time
# ============================================================
# ColabFold / AlphaFold2 Configuration
# ============================================================
import os
from colabfold.batch import run
from pathlib import Path
from colabfold.download import download_alphafold_params
import pandas as pd
import jax
from Bio import SeqIO
from .get_best_pdbs import get_best_pdbs
from .plotting_pdb import plotting_pdb

def colab_fold_runner(colab_fold_config):
    """
    Runs ColabFold using an instance of ColabFoldConfig.
    
    Notes / Citations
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
    if not hasattr(colab_fold_config, "job_name") or not hasattr(colab_fold_config, "file_name"):
        raise ValueError("colab_fold_config must be an instance of ColabFoldConfig with job_name and file_name defined")

    start_time = time.time()
    # ============================================================
    # ColabFold / AlphaFold2 Configuration
    # ============================================================
    # Define root results folder
    root_output_dir = "results/colab_fold_results"

    # Check existence and create if it does not exist
    if not os.path.exists(root_output_dir):
        os.makedirs(root_output_dir, exist_ok=True)
        print(f"🔹 Created root results folder: {root_output_dir}")
    else:
        print(f"🔹 Root results folder already exists: {root_output_dir}")

    # Now create the job-specific folder
    output_dir = os.path.join(root_output_dir, colab_fold_config.job_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"🔹 Job-specific results folder: {output_dir}")

    # Input file can be CSV or FASTA
    input_file = f"{colab_fold_config.file_name}"
    if colab_fold_config.name_directory_with_template is not None:
        custom_template_path = f'{colab_fold_config.name_directory_with_template}'
    else:
        custom_template_path = colab_fold_config.name_directory_with_template

    # ============================================================
    # Read sequences
    # ============================================================
    sequences = []
    ext = input_file.lower().split(".")[-1]

    if ext == "csv":
        # Read CSV with header if exists; otherwise use header=None
        df = pd.read_csv(input_file, header=0)
        for _, row in df.iterrows():
            seq_id = str(row.iloc[0])  # First column
            seq = str(row.iloc[1]).replace(" ", "").replace("\n", "")  # Second column
            sequences.append((seq_id, seq))

    elif ext in ["fasta", "fa"]:
        for record in SeqIO.parse(input_file, "fasta"):
            seq_id = str(record.id)
            seq = str(record.seq).replace(" ", "").replace("\n", "")
            sequences.append((seq_id, seq))

    else:
        raise ValueError("Unsupported input format. Use CSV or FASTA.")
    # ============================================================
    # Prepare queries for ColabFold
    # Each query: (job_name, sequence_or_sequences, a3m_lines, other_molecules)
    # ============================================================
    
    if colab_fold_config.is_complex:
        # Multimer: join all sequence IDs for job name, sequences in a list
        job_id = "_".join([seq_id for seq_id, _ in sequences])
        protein_seqs = [seq for _, seq in sequences]
        queries = [(job_id, protein_seqs, None, None)]

        print(f"\n-Step 1: Reading complex with {len(protein_seqs)} chains")

        chain_labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

        for i, (seq_id, seq) in enumerate(sequences):
            chain_id = chain_labels[i]
            print(
                f"  Chain {chain_id} | {seq_id} | {len(seq)} residues"
            )

    else:
        # Monomer: one query per sequence
        queries = [(seq_id, seq, None, None) for seq_id, seq in sequences]

        print(f"\n-Step 1: Reading {len(queries)} monomeric sequences:")
        for seq_id, seq, _, _ in queries:
            print(f"  {seq_id} | {len(seq)} residues")

    # ============================================================
    # MSA (Multiple Sequence Alignment) and relaxation settings
    # ============================================================
    use_amber = colab_fold_config.num_relax > 0
    if "mmseqs2" in colab_fold_config.msa_mode:
        a3m_file = os.path.join(colab_fold_config.job_name, f"{colab_fold_config.job_name}.a3m")

    # ============================================================
    # Convert 'auto' options to explicit values
    # ============================================================
    num_recycles = None if colab_fold_config.num_recycles== "auto" else int(colab_fold_config.num_recycles)
    recycle_early_stop_tolerance = None if colab_fold_config.recycle_early_stop_tolerance == "auto" else float(colab_fold_config.recycle_early_stop_tolerance)
    max_msa = None if colab_fold_config.max_msa == "auto" else colab_fold_config.max_msa

    # ============================================================
    # Download AlphaFold parameters
    # ============================================================

    data_dir = Path.home() / ".cache/colabfold/params"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("\n-Step 2: Downloading AlphaFold parameters...")
    download_alphafold_params(colab_fold_config.model_type, data_dir)
    print("Parameters ready.\n")

    # ============================================================
    # GPU detection (JAX)
    # ============================================================

    devices = jax.devices()
    gpu_devices = [d for d in devices if d.platform == "gpu"]

    if gpu_devices:
        print("\n-Step 3: GPU detected (JAX). Running on GPU...")
        print("Devices:", gpu_devices)
    else:
        print("\n-Step 3: No GPU detected. Running on CPU...")
        print("Devices:", devices)

    # ============================================================
    # Prepare arguments for ColabFold batch run
    # ============================================================

    run_kwargs = {
        "queries": queries,
        "result_dir": output_dir,
        "use_templates":colab_fold_config.use_templates,
        "custom_template_path":custom_template_path,
        "is_complex": colab_fold_config.is_complex,
        "msa_mode": colab_fold_config.msa_mode,
        "pair_mode": colab_fold_config.pair_mode,
        "model_type": colab_fold_config.model_type,
        "num_recycles": num_recycles,
        "recycle_early_stop_tolerance": recycle_early_stop_tolerance,
        "relax_max_iterations": colab_fold_config.relax_max_iterations,
        "pairing_strategy": colab_fold_config.pairing_strategy,
        "calc_extra_ptm": colab_fold_config.calc_extra_ptm,
        "max_msa": max_msa,
        "num_seeds": colab_fold_config.num_seeds,
        "use_dropout": colab_fold_config.use_dropout,
        "stop_at_score": colab_fold_config.stop_at_score,
        "rank_by":colab_fold_config.rank_by,
        "save_all": colab_fold_config.save_all,
        "save_recycles": colab_fold_config.save_recycles,
        "keep_existing_results": colab_fold_config.keep_existing_results,
        "dpi": colab_fold_config.dpi,
        "num_relax": colab_fold_config.num_relax,
        "use_amber": use_amber,
        "user_agent":colab_fold_config.user_agent
    }

    # ============================================================
    # Run prediction
    # ============================================================

    print("\n-Step 4: Running prediction...")
    results = run(
                    **run_kwargs,
                    data_dir=data_dir,
                    num_models=5  # Number of models to predict
                )

    print("\n-Step 5: Prediction completed.")
    print("Results saved in:", output_dir)

    # ============================================================
    # Print total execution time
    # ============================================================

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")


    if colab_fold_config.plotting_best_prediction:
        print("\n-Step 6 (optional): Plotting best structure predictions...")
        best_predictions_pbds = get_best_pdbs(output_dir)
        for query, pdb_path in best_predictions_pbds.items():
            print(f"\nProtein Structure Prediction of {query}")
            print(f"PDB path: {pdb_path}")
            plotting_pdb(pdb_path)
    
    return output_dir

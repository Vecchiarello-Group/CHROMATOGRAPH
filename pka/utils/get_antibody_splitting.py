import os
import pandas as pd
from mAbLab import Mab

def split_antibody_sequences(
    input_file,
    hinge_start=None,
    hinge_end=None,
    out_dir=None,
    fab_out="Fab.fasta",
    hinge_fc_out="Hinge_Fc.fasta"
):
    """
    Split antibody sequences (FASTA or CSV) into Fab and Hinge+Fc regions.
    If hinge_start and hinge_end are not provided, estimate hinge with mAbLab.
    hinge_start and hinge_end are 1-based (first AA = 1)

    CSV format: columns "ID" and "Sequence"
    FASTA format: >header line + sequence lines

    Returns:
        tuple: (fab_rel_path, hinge_fc_rel_path) relative to 'files/' folder
    
    Notes
    -----
    - mAbLab citation:
        Paul Nobrega. "mAbLab: Python library for analyzing mAb characteristics by domain: 
        VL, VC, VH, CH1, CH2, CH3, Fab, LC, HC, Fc, Hinge." (2025, October 25). 
        https://github.com/PaulNobrega/mAbLab
        
    """
    # -----------------------------
    # Prepend "files/" if input_file is just a filename
    # -----------------------------
    if not os.path.isabs(input_file) and not os.path.exists(input_file):
        input_file = os.path.join("files", input_file)
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")

    # -----------------------------
    # Define output directory
    # -----------------------------
    if out_dir is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        parent_dir = "files"
        counter = 1
        while True:
            out_dir = os.path.join(parent_dir, f"{base_name}_split_{counter}")
            if not os.path.exists(out_dir):
                break
            counter += 1
    os.makedirs(out_dir, exist_ok=True)

    fab_path = os.path.join(out_dir, fab_out)
    hinge_fc_path = os.path.join(out_dir, hinge_fc_out)

    # -----------------------------
    # Read sequences
    # -----------------------------
    sequences = {}
    ext = os.path.splitext(input_file)[1].lower()
    if ext in [".fasta", ".fa"]:
        current_id = None
        with open(input_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    current_id = line
                    sequences[current_id] = ""
                else:
                    sequences[current_id] += line
    elif ext == ".csv":
        df = pd.read_csv(input_file)
        if "ID" not in df.columns or "Sequence" not in df.columns:
            raise ValueError("CSV must have columns: 'ID' and 'Sequence'")
        for _, row in df.iterrows():
            sequences[str(row["ID"])] = str(row["Sequence"])
    else:
        raise ValueError("Unsupported file type. Only FASTA (.fasta, .fa) or CSV (.csv) allowed.")

    if len(sequences) != 2:
        raise ValueError("File must contain exactly one heavy and one light chain")

    # -----------------------------
    # Identify heavy and light chains automatically
    # -----------------------------
    heavy_id = light_id = None
    for seq_id in sequences:
        id_upper = seq_id.upper()
        if "HEAVY" in id_upper or "|HC" in id_upper or "IGH" in id_upper:
            heavy_id = seq_id
        elif "LIGHT" in id_upper or "|LC" in id_upper or "IGK" in id_upper or "IGL" in id_upper:
            light_id = seq_id

    # Fallback by length if not detected
    if heavy_id is None or light_id is None:
        headers = list(sequences.keys())
        seqs = list(sequences.values())
        if len(seqs[0]) > len(seqs[1]):
            heavy_id, light_id = headers[0], headers[1]
        else:
            heavy_id, light_id = headers[1], headers[0]

    heavy_seq = sequences[heavy_id]
    light_seq = sequences[light_id]

    # -----------------------------
    # Estimate hinge if not provided
    # -----------------------------
    if hinge_start is None:
        mab = Mab(hc1_aa_sequence=heavy_seq)
        hinge_seq_mab = mab.hc1.hinge.sequence
        print("🔹 Hinge sequence estimation with mAbLab:", hinge_seq_mab)
        print("🔹 Hinge length:", len(hinge_seq_mab))

        hinge_start_py = heavy_seq.find(hinge_seq_mab)
        if hinge_start_py == -1:
            raise ValueError("🔹 Hinge sequence from mAbLab not found in heavy chain")

        hinge_start = hinge_start_py + 1
        hinge_end = hinge_start + len(hinge_seq_mab) - 1
        print(f"🔹 Estimated hinge_start: {hinge_start}, hinge_end: {hinge_end}")
    else:
        print(f"🔹 Using provided hinge_start: {hinge_start}, hinge_end: {hinge_end}")

    # -----------------------------
    # Sanity checks
    # -----------------------------
    if hinge_start < 1 or hinge_end > len(heavy_seq):
        raise ValueError("🔹 Hinge indices are out of heavy chain range")
    if hinge_start >= hinge_end:
        raise ValueError("🔹 hinge_start must be smaller than hinge_end")

    # -----------------------------
    # Convert to Python indexing
    # -----------------------------
    hinge_start_py = hinge_start - 1  # 1-based → 0-based

    # -----------------------------
    # Split sequences
    # -----------------------------
    heavy_fab = heavy_seq[:hinge_start_py]
    hinge_fc = heavy_seq[hinge_start_py:]

    # -----------------------------
    # Write Fab FASTA
    # -----------------------------
    with open(fab_path, "w") as f:
        f.write(f">{heavy_id}_Fab\n")
        f.write(heavy_fab + "\n")
        f.write(f">{light_id}\n")
        f.write(light_seq + "\n")

    # -----------------------------
    # Write Hinge + Fc FASTA
    # -----------------------------
    with open(hinge_fc_path, "w") as f:
        f.write(f">{heavy_id}_Hinge_Fc_chainA\n")
        f.write(hinge_fc + "\n")
        f.write(f">{heavy_id}_Hinge_Fc_chainB\n")
        f.write(hinge_fc + "\n")


    print(f"🔹 Fab and Hinge+Fc sequences written to {out_dir}")

    # -----------------------------
    # Return relative paths to 'files/' folder
    # -----------------------------
    # base_folder = "files"
    # fab_rel_path = os.path.relpath(fab_path, start=base_folder)
    # hinge_fc_rel_path = os.path.relpath(hinge_fc_path, start=base_folder)

    return fab_path, hinge_fc_path

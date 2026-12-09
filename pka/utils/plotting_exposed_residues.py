import pandas as pd
import py3Dmol
import os

import pandas as pd
import py3Dmol
import os

def plot_exposed_residues(csv_file, pdb_path, output_dir):
    """
    Visualize protein residues with SASA-based coloring and terminal distinction.
    - Titratables (already filtered in CSV) -> green
    - Terminal residues -> distinct green
    
    Notes
    ----------------
    This function uses 3Dmol.js via py3Dmol for molecular visualization:
    Nicholas Rego and David Koes, "3Dmol.js: molecular visualization with WebGL,"
    Bioinformatics (2015) 31 (8): 1322-1324, doi:10.1093/bioinformatics/btu829
    """
    # --- Load CSV with titratables already filtered by SASA ---
    df_titratables = pd.read_csv(csv_file)
    # --- Load PDB ---
    pdb_file_name = os.path.basename(pdb_path)
    
    with open(pdb_path, "r") as f:
        pdb_data = f.readlines()
        
    # --- Detect N- and C-terminal residues automatically ---
    terminal_residues = []
    chain_residues = {}
    
    for line in pdb_data:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            chain = line[21]
            resi = int(line[22:26].strip())
            if chain not in chain_residues:
                chain_residues[chain] = []
            chain_residues[chain].append(resi)
    
    for chain, residues in chain_residues.items():
        n_term = min(residues)
        c_term = max(residues)
        terminal_residues.append({"Chain": chain, "Position": n_term, "Type": "N-terminal"})
        terminal_residues.append({"Chain": chain, "Position": c_term, "Type": "C-terminal"})
    
    df_terminals = pd.DataFrame(terminal_residues)
    
    # --- 3D Viewer ---
    view = py3Dmol.view(width=900, height=600)
    view.addModel("".join(pdb_data), "pdb")
    view.setBackgroundColor("white")
    view.setStyle({"cartoon": {"color": "pink"}})
    view.addSurface(py3Dmol.MS, {"opacity": 0.6, "color": "lightblue"})
    view.zoomTo()
    view.center()
    view.render()
    # --- Plot titratables ---
    for _, row in df_titratables.iterrows():
        view.addStyle(
            {"chain": row["Chain"], "resi": int(row["Position"]), "atom": "CA"},
            {"sphere": {"color": "green", "radius": 2}}
        )
    
    # --- Plot terminals with distinct green ---
    for _, row in df_terminals.iterrows():
        view.addStyle(
            {"chain": row["Chain"], "resi": int(row["Position"]), "atom": "CA"},
            {"sphere": {"color": "yellow", "radius": 2}}
        )
    
    # --- Save HTML in same directory as input PDB ---
    pdb_name = os.path.splitext(os.path.basename(pdb_path))[0]
    output_html_path = os.path.join(output_dir, f"{pdb_name}_exposed_residues.html")

    # Generar HTML interactivo
    html_content = view._make_html()  # devuelve HTML como string
    with open(output_html_path, "w") as f:
        f.write(html_content)

    print(f"🔹 Image saved as HTML to: {output_html_path}")

    # Mostrar en notebook (opcional)
    return view.show()


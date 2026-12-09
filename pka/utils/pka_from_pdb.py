#%%
import os
import sys
import io
import pandas as pd
from propka.lib import loadOptions, protein_precheck
from propka.input import read_parameter_file, read_molecule_file
from propka.parameters import Parameters
from propka.molecular_container import MolecularContainer
from propka.output import get_summary_section
import logging

# -----------------------------
# Configuration
# -----------------------------
# Function to process one PDB file
def residues_pka_from_pdb(pdb_file_path, output_dir):
    """
    Process a PDB file to calculate residue pKa values using PROPKA 
    and return the results as a pandas DataFrame. 
    
    This function also saves the results to a CSV file in the 'results' folder 
    and writes the PROPKA .pka file.
    
    Parameters
    ----------
    pdb_file_path : str
        Path (relative to 'PDBs/' folder) to the PDB file to be processed.
    
    Returns
    -------
    pd.DataFrame or None
        DataFrame containing the following columns:
            - "Residue": Residue name (e.g., ALA, ARG)
            - "Position": Residue number in the PDB
            - "Chain": Chain identifier
            - "pKa": Calculated pKa value
            - "model_pKa": Model pKa (if available)
            - "ligand_atom_type": Type of ligand atom (if applicable)
        Returns None if no valid data was found.
    
    Side Effects
    ------------
    - Creates a folder 'results/' if it does not exist.
    - Writes the PROPKA .pka file to 'results/'.
    - Writes a CSV summary file to 'results/'.
    
    Notes
    -----
    - PROPKA Citation:
        -   Olsson, M. H. M., Sondergaard, C. R., Rostkowski, M., & Jensen, J. H.
            PROPKA3: consistent treatment of internal and surface residues in 
            empirical pKa predictions. J. Chem. Theory Comput. 2011, 7(2), 525–537.
            doi:10.1021/ct100578z
        -   Sondergaard, C. R., Olsson, M. H. M., Rostkowski, M., & Jensen, J. H.
            Improved Treatment of Ligands and Coupling Effects in Empirical 
            Calculation and Rationalization of pKa Values.
            J. Chem. Theory Comput. 2011, 7(7), 2284–2295.
            doi:10.1021/ct200133y
            
    - Requires PROPKA and related helper functions:
    `loadOptions`, `read_parameter_file`, `MolecularContainer`,
    `read_molecule_file`, `protein_precheck`, `get_summary_section`.
    - Assumes default pH of 7.0.
    - Prints progress and status messages to stdout.
    """
    
    
    pdb_file_path = pdb_file_path
    pdb_file = os.path.basename(pdb_file_path)
    
    output_dir = output_dir  # Folder to save outputs
    ph_value = 7.0            # pH
    os.makedirs(output_dir, exist_ok=True)
    print(f"🔹 Processing {pdb_file_path} to obtain pKa's...")
    
    # Prepare PROPKA options
    optargs = [f"--pH={ph_value}", "--log-level=ERROR", "--protonate-all", pdb_file_path]
    options = loadOptions(optargs)
    parameters = read_parameter_file(options.parameters, Parameters())
    
    # Load molecule
    protein_container = MolecularContainer(parameters, options)
    
    logging.getLogger("propka.group").setLevel(logging.ERROR) 
    
    protein_container = read_molecule_file(pdb_file_path, protein_container)
    
    # Calculate pKa
    protein_container.calculate_pka() #aca warnings de un pdb con residuos desconocidos por ejemplo
    # Save pKa file
    protein_container.write_pka(filename=os.path.join(output_dir, f"{pdb_file[:-4]}.pka"))
    
    # Extract summary section
    summary_section = get_summary_section(protein_container, conformation="AVR", parameters=parameters)
    
    # Parse summary into DataFrame
    data = []
    for line in summary_section.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            group = parts[0]
            residue = parts[1]
            chain = parts[2]
            try:
                pka = float(parts[3])
            except ValueError:
                continue  # skip headers
            try:
                model_pka = float(parts[4]) if len(parts) > 4 else None
            except ValueError:
                model_pka = None
            ligand_type = parts[5] if len(parts) > 5 else ""
            data.append([group, residue, chain, pka, model_pka, ligand_type])
    
    if not data:
        print(f"⚠️ No valid data found for {pdb_file_path}")
        return None
    
    df = pd.DataFrame(data, columns=["Residue", "Position", "Chain", "pKa", "model_pKa", "ligand_atom_type"])
    df.to_csv(os.path.join(output_dir, f"{pdb_file[:-4]}_pka_summary.csv"), index=False)
    
    print(f"💾 pKa results saved to: {pdb_file[:-4]}.csv")
    print('--------------------------------------')
    
    return df




# %%

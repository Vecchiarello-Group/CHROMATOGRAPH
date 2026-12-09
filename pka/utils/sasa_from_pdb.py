#%%
import os
import freesasa
import pandas as pd

def residues_sasa_calculation(pdb_file_path, probe_radius, output_dir):
    """
    Calculate the solvent-accessible surface area (SASA) of a protein from a PDB file.
    
    This function computes the SASA per residue using FreeSASA and saves the results 
    as a CSV file in the specified output directory. It also prints a summary of 
    total and average SASA.
    
    Parameters
    ----------
    pdb_file : str
        Path to the PDB file containing the protein structure.
    probe_radius : float, optional
        Radius of the probe in Ångströms to simulate the solvent (default is 1.4 Å, 
        approximate radius of a water molecule).
    output_dir : str, optional
        Directory where the CSV file will be saved (default is "results").
    
    Returns
    -------
    pd.DataFrame
        A pandas DataFrame with the following columns:
            - "Residue": Residue name (e.g., ALA, ARG)
            - "Position": Residue number in the PDB
            - "Chain": Chain identifier
            - "Total_SASA": Total SASA per residue (Å²)
            - "RelativeTotal": SASA relative to the maximum possible for that residue
    
    Side Effects
    ------------
    - Creates the `output_dir` folder if it does not exist.
    - Saves a CSV file named `<PDB_name>_SASA.csv` in `output_dir`.
    - Prints summary statistics to stdout:
        - Total SASA of the protein
        - Average SASA per residue
        - Number of residues analyzed
    
    Notes
    -----
    - Requires the `freesasa` Python package to be installed.
    - FreeSASA citation:
        Mitternacht S. FreeSASA: An open source C library for solvent accessible
        surface area calculations. F1000Research 2016, 5:189.
        https://doi.org/10.12688/f1000research.7931.1
    - Residues are sorted by Residue name, Chain, Position, and Total_SASA in the CSV.
    - The probe radius can be adjusted to simulate different solvent sizes.
    """
    
    pdb_file_path = pdb_file_path
    pdb_file = os.path.basename(pdb_file_path)
    
    output_dir = output_dir   # Folder to save outputs
    os.makedirs(output_dir, exist_ok=True)
    print(f"🔹 Processing {pdb_file} to obtain residues SASA...")   
    
    csv_file_name = os.path.join(output_dir, f"{pdb_file[:-4]}_SASA.csv")
    
    # === 1. Load PDB structure with FreeSASA ===
    structure = freesasa.Structure(pdb_file_path)
    parameters = freesasa.Parameters({"probe-radius": probe_radius})
    result = freesasa.calc(structure, parameters)
    areas = result.residueAreas()  # Dictionary: chain -> residue -> ResidueArea object
    
    # === 2. Loop over all chains and residues ===
    data = []
    for chain_id, residues in areas.items():
        for res_num, res_info in residues.items():
            data.append({
                "Residue": res_info.residueType,
                "Position": str(res_num),
                "Chain": chain_id,
                "Total_SASA": round(res_info.total, 3),
                "RelativeTotal": round(res_info.relativeTotal, 3)
            })
                
    df = pd.DataFrame(data)
    df = df.sort_values(["Residue", "Chain", "Position", "Total_SASA"])
    
    # === 3. Show summary ===
    total_area = result.totalArea()
    print(f"-Total SASA of {pdb_file[:-4]}: {total_area:.3f} Å²")
    print(f"-Average per residue: {df['Total_SASA'].mean():.3f} Å²")
    print(f"-Number of residues analyzed: {len(df)}")
    
    # === 4. Save CSV automatically ===
    df.to_csv(csv_file_name, index=False)
    print(f"💾 Residues SASA results saved to: {csv_file_name}")
    print('--------------------------------------')
    
    
    return df




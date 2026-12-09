import pandas as pd

def obtain_pka_exposed_titratables_residues(df_pka, df_sasa, relative_sasa_threshold):
    """
    Combine pKa + SASA, filter titratable residues and terminus, and return a clean DataFrame.
    
    Parameters
    ----------
    df_pka : pd.DataFrame
        DataFrame with PROPKA results.
    df_sasa : pd.DataFrame
        DataFrame with SASA results.
    relative_sasa_threshold : float
        Threshold for exposed residues.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with titratable residues and terminus, including SASA and pKa.
    """
    
    df_full_residues_pka = df_pka.copy()
    df_full_residues_pka = df_full_residues_pka.drop(columns=["model_pKa", "ligand_atom_type"])
    df_full_residues_pka["Position"] = df_full_residues_pka["Position"].astype(str)
    
    # Full SASA from FreeSASA
    df_residues_sasa = df_sasa.copy()
    df_residues_sasa["Position"] = df_residues_sasa["Position"].astype(str)
    
    # Protein residues with Relative SASA >= threshold
    df_exposed_residues_sasa = df_residues_sasa[df_residues_sasa["RelativeTotal"] >= relative_sasa_threshold]
    
    aa_titratables = ["ASP", "ARG", "GLU", "HIS", "LYS"]
    #aa_titratables = ["ASP", "GLU"]
    #aa_estandar = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
    
    # Filter titratable amino acids
    titratables_mask = df_full_residues_pka["Residue"].isin(aa_titratables)
    df_protein_titratables_masked = df_full_residues_pka[titratables_mask]
    
    # Merge exposed + pKa
    df_titratables_and_exposed = pd.merge(
                                        df_protein_titratables_masked[["Residue", "Position", "Chain", "pKa"]],
                                        df_exposed_residues_sasa[["Residue", "Position", "Chain", "RelativeTotal"]],
                                        on=["Residue", "Position", "Chain"],
                                        how="inner"
                                    )
    
    # Rearrange columns
    df_titratables_and_exposed = df_titratables_and_exposed[["Residue", "Position", "Chain", "RelativeTotal", "pKa"]]
    
    # Add terminus residues
    terminus = ["N+", "C-"]
    terminus_mask = df_full_residues_pka["Residue"].isin(terminus)
    df_terminus_masked = df_full_residues_pka[terminus_mask].copy()
    df_terminus_masked["RelativeTotal"] = "N/A"
    
    # Combine titratables + terminus
    df_titratable_aa_and_terminus = (
                                    pd.concat([df_titratables_and_exposed, df_terminus_masked])
                                    .rename(columns={"RelativeTotal": "Relative_SASA_Percent"})
                                    )
    
    return df_titratable_aa_and_terminus

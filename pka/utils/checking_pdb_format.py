

import os
from Bio.PDB import MMCIFParser, PDBIO
from pdbfixer import PDBFixer
from openmm.app import PDBFile


def get_pdb(input_path,
            output_path=None,
            pH=7.0,
            clean_pdb=False): 
    """
    Takes a PDB or mmCIF file and optionally cleans it.

    Parameters
    ----------
    input_path : str
        Input PDB or mmCIF file.
    output_path : str or None
        Output PDB path. If None, a default name is used.
    pH : float
        pH used for adding hydrogens (if enabled).
    clean : bool
        If True, clean the structure using PDBFixer.
        If False (default), only convert mmCIF to PDB (no modification).
    
    Notes
    -----
    - Requires the `pdbfixer` package.
    - PDBFixer citation:
        OpenMM / PDBFixer. "PDBFixer fixes problems in PDB files." (n.d.)
        Retrieved February 19, 2026, from https://github.com/openmm/pdbfixer/tree/master
        
    License
    -------
    - Portions copyright (c) 2013-2025 Stanford University and the Authors.
    - PDBFixer is licensed under the MIT License. 
      See https://github.com/openmm/pdbfixer/blob/master/LICENSE for details.
   
    """

    # --- Ensure PDB format ---
    pdb_path = get_pdb_format(input_path)

    # --- If cleaning is disabled ---
    if not clean_pdb:
        if output_path is not None and output_path != pdb_path:
            with open(pdb_path, "r") as fin, open(output_path, "w") as fout:
                fout.write(fin.read())
            print(f"🔹 PDB copied (no cleaning) to {output_path}")
            return output_path

        print("🔹 Cleaning disabled: returning original PDB")
        return pdb_path

    # --- Define output name if not provided ---
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(pdb_path))[0]
        output_path = os.path.join(
            os.path.dirname(pdb_path),
            base_name + "_clean.pdb"
        )

    print(
    f"🧼 Cleaning enabled: structure will be processed with PDBFixer "
    f"(missing atoms/residues fixed, heterogens removed, hydrogens added at pH {pH})."
    )

    # --- Load with PDBFixer ---
    fixer = PDBFixer(filename=pdb_path)

    # Remove heterogens (water, ligands, glycans, etc.)
    fixer.removeHeterogens(False)

    # Optional steps (explicitly opt-in)
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(pH)


    # --- Write cleaned PDB ---
    PDBFile.writeFile(
        fixer.topology,
        fixer.positions,
        open(output_path, "w")
    )

    print(f"🔹 Clean PDB saved to {output_path}")
    return output_path



def get_pdb_format(input_path):
    """
    Check the format of the input file and convert to PDB if necessary.
    Accepts full paths like 'files/abc.pdb' or 'files/abc.mmcif'.
    Returns the path to a PDB file.

    Notes
    ----------------
    This function relies on Biopython for parsing and converting structures:
    Peter J. A. Cock, Tiago Antao, Jeffrey T. Chang, Brad A. Chapman, Cymon J. Cox, 
    Andrew Dalke, Iddo Friedberg, Thomas Hamelryck, Frank Kauff, Bartek Wilczynski, 
    Michiel J. L. de Hoon, "Biopython: freely available Python tools for computational 
    molecular biology and bioinformatics," Bioinformatics, Volume 25, Issue 11, June 2009, 
    Pages 1422–1423, https://doi.org/10.1093/bioinformatics/btp163
    """
    input_path = os.path.abspath(input_path)
    file_dir, file_name = os.path.split(input_path)
    file_ext = os.path.splitext(file_name)[1].lower()
    
    if file_ext == ".pdb":
        return input_path  # Already in PDB format
    elif file_ext == ".mmcif":
        parser = MMCIFParser()
        structure = parser.get_structure(file_name, input_path)
        pdb_file_name = os.path.splitext(file_name)[0] + "_from_mmcif.pdb"
        pdb_file_path = os.path.join(file_dir, pdb_file_name)
        io = PDBIO()
        io.set_structure(structure)
        io.save(pdb_file_path)
        print(f"🔹 Converted {file_name} -> {pdb_file_name}")
        return pdb_file_path
    else:
        raise ValueError(f"Unsupported file type: {file_name}")
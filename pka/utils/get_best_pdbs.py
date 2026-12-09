import os
from pathlib import Path

def get_best_pdbs(result_dir):
    """
    Devuelve un diccionario con el mejor PDB (rank_001) de cada query en result_dir.
    Primero intenta obtener 'relaxed', si no existe, busca 'unrelaxed'. #TODO poner en ingles
    """
    result_dir = Path(result_dir)
    best_pdbs = {}

    # Obtener todos los archivos pdb
    all_pdbs = list(result_dir.glob("**/*.pdb"))

    # Diccionario temporal por query
    query_files = {}

    for f in all_pdbs:
        fname = f.name
        if "rank_001" not in fname:
            continue

        # Extraer query_name
        query_name = fname.split("_relaxed")[0].split("_unrelaxed")[0]

        # Guardar archivo en dict temporal
        if query_name not in query_files:
            query_files[query_name] = {"relaxed": None, "unrelaxed": None}

        if "_relaxed_" in fname:
            query_files[query_name]["relaxed"] = f
        elif "_unrelaxed_" in fname:
            query_files[query_name]["unrelaxed"] = f

    # Seleccionar relaxed si existe, sino unrelaxed
    for query, files in query_files.items():
        if files["relaxed"]:
            best_pdbs[query] = files["relaxed"]
        elif files["unrelaxed"]:
            best_pdbs[query] = files["unrelaxed"]

    return best_pdbs
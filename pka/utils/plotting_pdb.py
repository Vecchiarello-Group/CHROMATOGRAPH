import py3Dmol
import os

def plotting_pdb(
    pdb_path,
    cartoon_color='spectrum',
    surface=True,
    highlight_residues=None,
    highlight_color='red',
    sphere_radius=0.5,
    width=700,
    height=500
):
    """
    Visualize a PDB file in 3D using py3Dmol, with surface and spheres.
    
    Parameters
    ----------
    pdb_path : str
        Path to the PDB file.
    cartoon_color : str
        Color for the cartoon representation ('spectrum', 'chain', 'amino', etc.)
    surface : bool
        If True, draw the molecular surface.
    highlight_residues : list[int] or list[str]
        List of residue numbers to highlight with spheres.
    highlight_color : str
        Color of the spheres for highlighted residues.
    sphere_radius : float
        Radius of the spheres.
    width, height : int
        Size of the viewer in pixels.
    
    Notes
    ----------------
    This function uses 3Dmol.js via py3Dmol for molecular visualization:
    Nicholas Rego and David Koes, "3Dmol.js: molecular visualization with WebGL,"
    Bioinformatics (2015) 31 (8): 1322-1324, doi:10.1093/bioinformatics/btu829
    """
    # Read the PDB
    with open(pdb_path, 'r') as f:
        pdb_data = f.read()

    # Create the viewer
    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_data, 'pdb')

    # General cartoon representation
    view.setStyle({'cartoon': {'color': cartoon_color}})

    # Molecular surface
    if surface:
        view.addSurface(py3Dmol.VDW, {'opacity':0.5, 'color':'white'})

    # Highlight specific residues with spheres
    if highlight_residues is not None:
        for resi in highlight_residues:
            view.addStyle({'resi':[str(resi)]}, {'sphere': {'radius':sphere_radius, 'color':highlight_color}})

    # Zoom and show
    view.zoomTo()
    view.center()
    view.render()
    view.show()
    
    # Save interactive HTML in the same directory as the PDB
    output_dir = os.path.dirname(pdb_path)
    pdb_name = os.path.splitext(os.path.basename(pdb_path))[0]
    html_path = os.path.join(output_dir, f"{pdb_name}_3Dview.html")

    # Generate interactive HTML
    html_content = view._make_html()
    with open(html_path, "w") as f:
        f.write(html_content)

    print(f"🔹 HTML saved to: {html_path}")
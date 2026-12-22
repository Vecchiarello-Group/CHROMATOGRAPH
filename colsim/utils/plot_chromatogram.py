# plot_chromatogram.py

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import os
import numpy as np
import pandas as pd
# import traceback

# UPDATE: Changed from 'TkAgg' (GUI) to 'Agg' (Headless) for multiprocessing.
# If worker processes try to open GUI windows, it will crash or freeze the parallel run.
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.close('all')

# Default figure size
fig_size = (12, 6)

def plot_simulation_results(solution, sim, run_id="default"):
    """
    Main plotting function. Generates visualizations for the simulation.
    Includes logic for 3 Y-axes (Protein, Salt, pH).
    
    For reference, the structure of the state and derivative vectors is as follows:
    y = [q_all, cp_all, cm_all, log_comp_all]
    yd = [dq_all_dt, dcp_all_dt, dcm_all_dt]
    """
    print("\nSuccessfully entered plot_simulation_results!", flush=True)
    plt.rcParams.update({'font.size': 14})

    # Delete this? I have never had any NaN issues.
    print(f"🚀 DEBUG: Any NaNs in time? {np.isnan(solution.t).any()}", flush=True)
    print(f"🚀 DEBUG: Any NaNs in y? {np.isnan(solution.y).any()}", flush=True)
    print(f"🚀 DEBUG: Any Infs in y? {np.isinf(solution.y).any()}", flush=True)

    # --- Unpack solution for convenience ---
    nax, nrad = sim.nax, sim.nrad
    
    # n_ions is the total of ALL modifiers. We use n_buffers to find where buffers start.
    n_ions_total = sim.n_ions
    n_buffers = getattr(sim, 'n_buffers', 1) 
    n_salts = n_ions_total - n_buffers
    
    n_proteins = sim.n_proteins
    n_species = sim.n_species

    MW_gmol = sim.MW
    displacer_index = sim.displacer_index
    n_components = sim.ph_solver.n_components # Grab the dynamic number of components
    
    # Extract State Vectors
    q_size  = sim.q_size
    cp_size = sim.cp_size
    cm_size = sim.cm_size
    
    q_soln = solution.y[0:q_size, :]
    #cp_soln = solution.y[q_size:q_size + cp_size, :]
    cm_soln = solution.y[q_size + cp_size : q_size + cp_size + cm_size, :]
    log_comp_soln = solution.y[q_size + cp_size + cm_size:, : ]

    # Reshape for easier slicing: (Axial, Radial/Species, Time)
    q_soln_3d = q_soln.reshape((nax, nrad, n_species, len(solution.t)), order='F')
    # cp_soln_3d = # We don't use it, so don't extract it.
    cm_soln_3d = cm_soln.reshape((nax, n_species, len(solution.t)), order='F')
    log_comp_soln_3d = log_comp_soln.reshape((nax, nrad, n_components, len(solution.t)), order='F') # UPDATE: dynamic component size
    
    # --- CRASH PREVENTION: Neutralize Silent Numerical Explosions ---
    # Python can hold up to 1e308, but Matplotlib's C++ backend crashes > 1e38
    # Sometimes stiff ODE solvers output massive spikes during failures. We clip to avoid plotting crashes.
    max_safe_val = 1e10 # A generous ceiling (10 billion mM is plenty!)
    
    if np.max(np.abs(cm_soln_3d)) > max_safe_val:
        print(f"[{run_id}] ⚠️ WARNING: Mobile phase explosion! Max: {np.max(cm_soln_3d):.2e}. Clipping.", flush=True)
        cm_soln_3d = np.clip(cm_soln_3d, -max_safe_val, max_safe_val)
        
    if np.max(np.abs(q_soln_3d)) > max_safe_val:
        print(f"[{run_id}] ⚠️ WARNING: Stationary phase explosion! Max: {np.max(q_soln_3d):.2e}. Clipping.", flush=True)
        q_soln_3d = np.clip(q_soln_3d, -max_safe_val, max_safe_val)
    # ----------------------------------------------------------------
    
    # X-Axis Vectors
    time_points = np.asarray(solution.t)
    volume_points = time_points * sim.flow_rate / 60.0 / sim.col_vol # Convert to CV

    # --- 1. Chromatogram (CV) ---
    fig1, ax1 = plt.subplots(figsize=fig_size)

    buffer_name = getattr(sim, 'buffer_full_name', 'Simulation')
    fig1.suptitle(f'Chromatogram: {buffer_name}', fontsize=18)

    # Generate dynamic colormaps (avoiding 0 and 1 so they aren't too faint/white)
    blue_shades = cm.Blues(np.linspace(0.5, 0.9, max(1, n_buffers)))
    green_shades = cm.Greens(np.linspace(0.4, 0.9, max(1, n_proteins)))

    # AXIS 1 (Left): Protein
    ax1.set_xlabel('Column Volume (CV)')
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Plot Proteins (Dynamic Shades of Green)

    # Plot proteins individually (possible because the simulation tracks them separately)
    if sim.protein_plot_units == "mg/ml":
        ax1.set_ylabel('Protein Conc. (mg/mL)')
        # Set y-limit based on actual protein data to prevent zero-range scaling bugs
        ax1.set_ylim(0, max(1e-6, 1.10 * np.max(cm_soln_3d[-1, n_ions_total:, :])))

        # Plot the proteins individually
        for i in range(n_proteins):
            prot_idx = n_ions_total + i
            
            try:
                prot_name = sim.proteins[i].name
            except (AttributeError, IndexError):
                prot_name = f'mAb {i+1}'
            ax1.plot(volume_points, cm_soln_3d[-1, prot_idx, :], 
                    color=green_shades[i],
                    linewidth=2.5, label=prot_name)

    # Plot combined protein absorbance trace (what the UV detector sees)
    elif sim.protein_plot_units == "au":
        ax1.set_ylabel('Absorbance (AU)')

        prot_conc = cm_soln_3d[-1, n_ions_total:n_ions_total+n_proteins, :] # Extract protein concentrations (mg/ml)
        prot_abs = np.minimum(sim.ext_coeffs[:, np.newaxis] * prot_conc, sim.UV_saturation_limit) # Convert concentrations to absorbance values using extinction coefficients (AU = sum(ext_coeff * conc))
        total_abs = np.minimum(np.sum(prot_abs, axis=0), sim.UV_saturation_limit) # Clip output to UV saturation
        ax1.set_ylim(0, min(max(1e-6, 1.10 * np.max(total_abs)), 1.05 * sim.UV_saturation_limit)) # Clip to UV saturation limit
        ax1.plot(volume_points, total_abs, 
                color='green',
                linewidth=2.5, label=f'Absorbance (AU)'
                )

        # Plot the proteins individually for reference (fainter lines)
        for i in range(n_proteins):
            prot_idx = n_ions_total + i

            try:
                prot_name = sim.proteins[i].name
            except (AttributeError, IndexError):
                prot_name = f'mAb {i+1}'

            ax1.plot(volume_points, prot_abs[i, :],
                     color=green_shades[i],
                     linewidth=1.5, alpha=0.6, label=f'{prot_name} (AU)'
                     )
    
    else:
        raise ValueError(f"[{run_id}] ⚠️ ERROR: Unknown protein_plot_units '{sim.protein_plot_units}'. Must be 'mg/ml' or 'AU'.")
    
    # AXIS 2 (Right): Salt & Buffer
    ax2 = ax1.twinx()
    ax2.set_ylabel('Salt / Buffer (mM)', color='black')

    # Extract Salts and Buffers (Convert M to mM)
    outlet_modifiers = cm_soln_3d[-1, :n_ions_total, :] * 1000 
    
    # Plot Na+
    ax2.plot(volume_points, outlet_modifiers[0, :], color='black', alpha=0.6, linestyle='-.', label='Na+')

    # Plot Cl- if present
    if n_salts > 1:
        ax2.plot(volume_points, outlet_modifiers[1, :], color='black', alpha=0.6, linestyle='--', label='Cl-')
        
    # Plot Buffers dynamically (Dynamic Shades of Blue)
    unique_buffers = getattr(sim, 'unique_buffers', [f'Buffer {k+1}' for k in range(n_buffers)])
    for k in range(n_buffers):
        buf_idx = n_salts + k
        try:
            buf_label = unique_buffers[k]
        except IndexError:
            buf_label = f'Buffer {k+1}'
            
        ax2.plot(volume_points, outlet_modifiers[buf_idx, :], 
                 color=blue_shades[k], 
                 linewidth=2, 
                 label=buf_label)

    # Set y-axis limits safely (handles NaNs/Infs/all-zeros and adds 5% headroom)
    finite_vals = outlet_modifiers[np.isfinite(outlet_modifiers)]
    y_max = np.max(finite_vals) if finite_vals.size > 0 else 0.0
    ax2.set_ylim(0, y_max * 1.05 if y_max > 0 else 1.0)
    
    # AXIS 3 (Right + Offset): pH
    ax3 = ax1.twinx()
    
    # Move the third axis slightly to the right to avoid overlapping labels
    ax3.spines["right"].set_position(("axes", 1.12)) 
    ax3.set_frame_on(True)
    ax3.patch.set_visible(False) 
    
    # Style Axis 3
    ax3.set_ylabel('pH', color='tab:red')
    ax3.tick_params(axis='y', colors='tab:red')
    ax3.set_ylim(2, 12) 
    
    # Plot pH
    total_na = cm_soln_3d[-1, 0, :]
    total_cl = cm_soln_3d[-1, 1, :] if n_salts > 1 else np.zeros_like(total_na)
    total_buf = cm_soln_3d[-1, n_salts:n_ions_total, :] 
    total_prot = cm_soln_3d[-1, n_ions_total:, :]
    
    ph, ionic_strength = sim.mobile_ph_solver.solve(total_na, total_cl, total_buf, total_prot, MW_gmol)

    # Ensure pH array doesn't contain hidden NaNs from the external solver
    if not np.isfinite(ph).all():
        print(f"[{run_id}] ⚠️ WARNING: pH array contains NaN/Inf. Sanitizing for plot.", flush=True)
        ph = np.nan_to_num(ph, nan=7.0, posinf=14.0, neginf=0.0)

    # Clean up NaNs in Ionic Strength just in case
    if not np.isfinite(ionic_strength).all():
        ionic_strength = np.nan_to_num(ionic_strength, nan=0.0)

    # Plot pH on ax3
    ax3.plot(volume_points, ph, color='tab:red', linewidth=2.5, label='pH')
    
    # Plot Ionic Strength on ax2 (Multiply by 1000 to match the mM scale of ax2!)
    ax2.plot(volume_points, ionic_strength * 1000, color='tab:purple', linewidth=2.0, linestyle=':', label='Ionic Strength (mM)')
    
    # --- Unified Legend ---
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    
    # Attach directly to fig1 instead of ax1
    # bbox_to_anchor=(0.5, 0.0) anchors the top of the legend to the bottom-center of the figure
    fig1.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3, 
                loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    
    # Make room at the bottom of the figure so the legend doesn't overlap the X-axis label
    fig1.subplots_adjust(bottom=0.2)
    
    # Added bbox_inches='tight' to prevent the offset pH spine and legend from being cut off
    fig1.savefig(f'chromatogram_{run_id}.png', dpi=300, bbox_inches='tight')
    print(f"\n[{run_id}] Chromatogram Plot saved!", flush=True)
    plt.close(fig1)

    # --- 1B. Plot adsorbed salt, buffer, and protein concentrations at top of column ---

    fig2, (ax_d, ax_b, ax_p) = plt.subplots(1, 3, figsize=(12, 5))

    fig2.suptitle('Adsorbed Species Profiles (Top of Column)', fontsize=18)

    # Safely get the total resin capacity to establish the Y-axis scale limit
    total_capacity = np.sum(sim.resin_capacities)

    # --- Left Panel: Displacer ---
    ax_d.set_title('Adsorbed Displacer', fontsize=14)
    ax_d.set_xlabel('Bead radius (um)')
    ax_d.set_ylabel('Concentration (mmol/L particle)')
    ax_d.grid(True, linestyle='--', alpha=0.5)
    ax_d.set_ylim(0, 1.05 * total_capacity * 1e3) 

    # --- Center Panel: Buffer ---
    ax_b.set_title('Adsorbed Buffer(s)', fontsize=14)
    ax_b.set_xlabel('Bead radius (um)')
    ax_b.grid(True, linestyle='--', alpha=0.5)
    ax_b.set_ylim(0, 1.05 * total_capacity * 1e3) 

    # --- Right Panel: Protein ---
    ax_p.set_title('Adsorbed Protein', fontsize=14)
    ax_p.set_xlabel('Bead radius (um)')
    ax_p.grid(True, linestyle='--', alpha=0.5)
    ax_p.autoscale(enable=True, axis='y')

    # Spatial array (Convert cm to microns)
    # The actual physical locations of the FVM cell centers (Convert cm to microns)
    rad_points = (np.arange(sim.nrad) + 0.5) * sim.delta_r * 1e4

    # --- Setup exact color mapping for the colorbar ---
    cmap = plt.cm.viridis
    # Normalize the colormap to the exact start and end of your time_points array
    norm = mcolors.Normalize(vmin=time_points[0], vmax=time_points[-1])

    # Extract Data (Convert M to mM for salts)
    # [Radial position, axial position, species, time]
    adsorbed_displacer = q_soln_3d[0, :, displacer_index, :] * 1000 
    
    # Sum up all buffer species for the buffer plot to keep it readable
    adsorbed_buffer = np.sum(q_soln_3d[0, :, n_salts:n_ions_total, :], axis=1) * 1000                                
    adsorbed_protein = np.sum(q_soln_3d[0, :, n_ions_total:, :], axis=1)

    # Calculate a dynamic stride to plot exactly 100 lines (or fewer)
    num_lines_to_plot = 100
    stride = max(1, len(time_points) // num_lines_to_plot)

    # Plot lines on their respective axes
    for ti in range(0, len(time_points), stride):
        current_time = time_points[ti]
        line_color = cmap(norm(current_time)) # Map the specific time to its color
        
        ax_d.plot(rad_points, adsorbed_displacer[:, ti], color=line_color, alpha=0.4)
        ax_b.plot(rad_points, adsorbed_buffer[:, ti], color=line_color, alpha=0.4)
        ax_p.plot(rad_points, adsorbed_protein[:, ti], color=line_color, alpha=0.4)

    # --- Add a colorbar ---
    # Create the colorbar object based on our colormap and normalizer
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([]) # Required boilerplate for Matplotlib to render the bar

    # Attach it to the figure, spanning all three axes to balance the UI
    cbar = fig2.colorbar(sm, ax=[ax_d, ax_b, ax_p], aspect=30, shrink=0.85)
    cbar.set_label('Simulation Time (s)', fontsize=12)

    # UPDATE: Save dynamically instead of showing
    fig2.savefig(f'adsorbed_profiles_{run_id}.png', dpi=300, bbox_inches='tight') 
    plt.close(fig2)
    
    # --- 1C. Plot Pore-Phase pH 2D Heatmap (Axial vs Radial) ---
    fig3, ax_ph = plt.subplots(figsize=fig_size)
    
    # We will plot a snapshot at the final time step. 
    # You can change `-1` to any time index to see different points in the simulation.
    fig3.suptitle(f'Pore Phase pH Spatial Profile (Final Time): {buffer_name}', fontsize=18)

    # Extract log[H+] (Index 0 is H+) and calculate pH
    # Safely get the final time step or the 250th time step depending on length
    t_idx = 250 if len(solution.t) > 250 else -1
    log_h_pore = log_comp_soln_3d[:, :, 0, t_idx] 
    ph_pore_2d = -log_h_pore

    # Create spatial grids for the X and Y axes
    z_points = (np.arange(nax) + 0.5) * sim.delta_z  # Axial positions (cm)
    # rad_points is already defined above in microns
    
    # Meshgrid creates the 2D coordinate matrices required for pcolormesh
    Z, R = np.meshgrid(z_points, rad_points, indexing='ij')
    '''

    # Plot 2D heatmap. 'viridis_r' gives yellow for low (acidic) and purple for high (basic)
    # vmin and vmax lock the color scale so it doesn't auto-scale weirdly
    c = ax_ph.pcolormesh(Z, R, ph_pore_2d, cmap='viridis_r', shading='auto', vmin=2, vmax=12)
    
    ax_ph.set_xlabel('Axial distance (cm)')
    ax_ph.set_ylabel('Radial distance (um)')
    
    # Add colorbar
    cbar3 = fig3.colorbar(c, ax=ax_ph)
    cbar3.set_label('Pore pH', fontsize=12)

    # BULLETPROOF AXIS SPREADER 
    for ax in fig3.axes:
        ymin, ymax = ax.get_ylim()
        if not np.isfinite(ymin) or not np.isfinite(ymax) or abs(ymax - ymin) < 1e-8:
            mid = ymin if np.isfinite(ymin) else 0.0
            ax.set_ylim(mid - 0.1, mid + 0.1)
            
        xmin, xmax = ax.get_xlim()
        if not np.isfinite(xmin) or not np.isfinite(xmax) or abs(xmax - xmin) < 1e-8:
            mid = xmin if np.isfinite(xmin) else 0.0
            ax.set_xlim(mid - 0.1, mid + 0.1)

    # Save the figure
    fig3.savefig(f'pore_pH_2D_{run_id}.png', dpi=300, bbox_inches='tight')
    print(f"[{run_id}] 2D Pore pH Plot saved!", flush=True)
    plt.close(fig3)

    
    # --- 1D. Plot Pore-Phase pH 2D Heatmap (Time vs Radial) at Outlet ---
    fig4, ax_ph_t = plt.subplots(figsize=fig_size)
    
    # Slicing at the column outlet (index -1 for axial). 
    fig4.suptitle(f'Outlet Pore Phase pH Profile (CV vs Radial): {buffer_name}', fontsize=18)

    # Extract log[H+] at the outlet: 
    log_h_outlet = log_comp_soln_3d[-1, :, 0, :] 
    ph_outlet_time_2d = -log_h_outlet # Shape: (nrad, len(time_points))

    # Plot 2D heatmap
    c2 = ax_ph_t.pcolormesh(volume_points, rad_points, ph_outlet_time_2d, 
                            cmap='viridis_r', shading='auto', vmin=2, vmax=12)
    
    ax_ph_t.set_xlabel('CV')
    ax_ph_t.set_ylabel('Radial distance (um)')
    
    # Add colorbar
    cbar4 = fig4.colorbar(c2, ax=ax_ph_t)
    cbar4.set_label('Pore pH', fontsize=12)

    # BULLETPROOF AXIS SPREADER 
    for ax in fig4.axes:
        ymin, ymax = ax.get_ylim()
        if not np.isfinite(ymin) or not np.isfinite(ymax) or abs(ymax - ymin) < 1e-8:
            mid = ymin if np.isfinite(ymin) else 0.0
            ax.set_ylim(mid - 0.1, mid + 0.1)
            
        xmin, xmax = ax.get_xlim()
        if not np.isfinite(xmin) or not np.isfinite(xmax) or abs(xmax - xmin) < 1e-8:
            mid = xmin if np.isfinite(xmin) else 0.0
            ax.set_xlim(mid - 0.1, mid + 0.1)

    # Save the figure
    fig4.savefig(f'pore_pH_CV_Radial_{run_id}.png', dpi=300, bbox_inches='tight')
    print(f"[{run_id}] CVs vs Radial Pore pH Plot saved!", flush=True)
    plt.close(fig4)
    '''
    # --'''- 1E. Plot Pore-Phase pH 2D Heatmap (Axial vs Volume) ---
    fig5, ax_ph_ax_v = plt.subplots(figsize=fig_size)
    
    # Slicing at the outermost radial node (index -1)
    fig5.suptitle(f'Axial Pore Phase pH Profile (Volume vs Axial): {buffer_name}', fontsize=18)

    # Extract log[H+] across the column
    log_h_axial = log_comp_soln_3d[:, -1, 0, :] 
    ph_axial_vol_2d = -log_h_axial # Shape: (nax, len(volume_points))

    # Plot 2D heatmap
    c3 = ax_ph_ax_v.pcolormesh(volume_points, z_points, ph_axial_vol_2d, 
                               cmap='viridis_r', shading='auto', vmin=3, vmax=11)
    
    ax_ph_ax_v.set_xlabel('Column Volume (CV)')
    ax_ph_ax_v.set_ylabel('Axial distance (cm)')
    
    # Add colorbar
    cbar5 = fig5.colorbar(c3, ax=ax_ph_ax_v)
    cbar5.set_label('Pore pH (Bead Surface)', fontsize=12)

    # BULLETPROOF AXIS SPREADER 
    for ax in fig5.axes:
        ymin, ymax = ax.get_ylim()
        if not np.isfinite(ymin) or not np.isfinite(ymax) or abs(ymax - ymin) < 1e-8:
            mid = ymin if np.isfinite(ymin) else 0.0
            ax.set_ylim(mid - 0.1, mid + 0.1)
            
        xmin, xmax = ax.get_xlim()
        if not np.isfinite(xmin) or not np.isfinite(xmax) or abs(xmax - xmin) < 1e-8:
            mid = xmin if np.isfinite(xmin) else 0.0
            ax.set_xlim(mid - 0.1, mid + 0.1)

    # Save the figure
    fig5.savefig(f'pore_pH_Volume_Axial_{run_id}.png', dpi=300, bbox_inches='tight')
    print(f"[{run_id}] Volume vs Axial Pore pH Plot saved!", flush=True)
    plt.close(fig5)

    
    # --- 2. Solver Performance (Optional) ---
    if hasattr(sim, 'internal_t') and len(sim.internal_t) > 1:
        internal_times = sim.internal_t
        step_sizes = np.diff(internal_times)
        # internal_CVs = sim.

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(internal_times[:-1], step_sizes, '.', markersize=2, color='purple')
        ax.set_yscale('log')
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Step Size (s)")
        ax.set_title(f"SUNDIALS IDA Step Sizes (Total Steps: {len(internal_times)})")
        ax.grid(True, alpha=0.5)
        
        fig.savefig(f'solver_steps_{run_id}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    
    # --- 3. EXPORT TO EXCEL ---
    """
    Main Excel export function. Generates a spreadsheet containing all simulation parameters from config.py and the simulation results.
    """
    print(f"[{run_id}] --- Exporting Data ---", flush=True)
    
    # 1. Prepare the Results Data
    data = {
        'Time [s]': time_points,
        'Volume [CV]': volume_points,
        'pH': ph,
        'Na+ [mM]': outlet_modifiers[0, :]
    }
    
    if n_salts > 1:
        data['Cl- [mM]'] = outlet_modifiers[1, :]
        
    for k in range(n_buffers):
        buf_idx = n_salts + k
        try:
            buf_label = unique_buffers[k]
        except IndexError:
            buf_label = f'Buffer {k+1}'
        data[f'{buf_label} [mM]'] = outlet_modifiers[buf_idx, :]

    for i in range(n_proteins):
        prot_idx = n_ions_total + i
        try:
            prot_name = sim.proteins[i].name
        except (AttributeError, IndexError):
            prot_name = f'Protein {i+1}'
        data[f'{prot_name} [mg/mL]'] = cm_soln_3d[-1, prot_idx, :]

    results_df = pd.DataFrame(data)

    # 2. Prepare the Configuration Data
    try:
        # Safely locate config.py dynamically based on where this script is saved
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # First, check if config.py is in the same folder as plot_chromatogram.py
        config_path = os.path.join(current_dir, 'chroma_config.py')
        
        # If not, check one directory up (the parent folder)
        if not os.path.exists(config_path):
            config_path = os.path.join(os.path.dirname(current_dir), 'chroma_config.py')
            
        # Read the raw Python file using the absolute path
        with open(config_path, 'r', encoding='utf-8') as f:
            config_lines = f.readlines()
        
        # Find where the actual config starts (skipping imports/docstrings)
        start_idx = 0
        for i, line in enumerate(config_lines):
            if line.startswith("BASE_PKA_DIR"):
                start_idx = i
                break
        
        # Strip trailing newlines and create a single-column DataFrame
        clean_config = [line.strip('\n') for line in config_lines[start_idx:]]
        config_df = pd.DataFrame({"Configuration Settings": clean_config})
        
    except Exception as e:
        print(f"⚠️ Could not read config.py for export ({e})", flush=True)
        config_df = pd.DataFrame({"Configuration Settings": [f"Error loading config: {e}"]})

    # 3. Write to Excel with Multiple Tabs
    # UPDATE: Apply dynamic filename based on run_id
    excel_filename = f'simulation_results_{run_id}.xlsx'
    csv_filename = f'simulation_results_{run_id}.csv'

    try:
        # Use ExcelWriter to handle multiple sheets
        with pd.ExcelWriter(excel_filename) as writer:
            # Write config to the first tab
            config_df.to_excel(writer, sheet_name='Config', index=False)
            
            # Write results to the second tab
            results_df.to_excel(writer, sheet_name='Results', index=False)
            
        print(f"[{run_id}] ✅ Saved to {excel_filename} (with 'Config' and 'Results' tabs)\n", flush=True)
        
    except Exception as e:
        print(f"[{run_id}] ⚠️ Could not save Excel ({e}). Saving purely data to CSV instead...", flush=True)
        # Fallback to CSV if Excel engine fails
        results_df.to_csv(csv_filename, index=False)
        print(f"[{run_id}] ✅ Saved results only to {csv_filename}\n")
        
    # UPDATE: Close all remaining matplotlib figures to prevent memory leaks in the workers
    plt.close('all')
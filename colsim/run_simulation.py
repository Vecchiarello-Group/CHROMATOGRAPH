"""
run_simulation.py
-----------------
Top-level execution entry point for running a 1D/pseudo-2D General Rate Model
ion-exchange chromatography simulation.

Workflow
--------
1. Imports simulation configuration dictionaries from `chroma_config.py`:
   - `COLUMN_PARAMS`           : Column geometry, discretization (`nax`, `nrad`),
                                 axial dispersion, and film mass transfer.
   - `RESIN_PARAMS`            : Resin name/type (`CEX` or `AEX`), porosities
                                 (`Ep`, `Ee`), and ligand site properties.
   - `BUFFER_PARAMS`           : Buffer species definitions, salt concentrations,
                                 and inlet pH gradient setpoints.
   - `PROTEIN_PARAMS`          : Protein molecular weights, concentrations,
                                 diffusivities, and residue pKa CSV paths.
   - `ACTIVE_ISOTHERM_CONFIG`  : Selected adsorption isotherm model and fit
                                 parameters.
   - `OPERATING_PARAMS`        : Volumetric flow rate, load volume/duration,
                                 wash/elution schedule, and total run time.
   - `SOLVER_PARAMS`           : SUNDIALS IDA tolerances, step limits, and
                                 output time grid settings.
2. Instantiates `ChromatographySimulation` with those parameter dictionaries.
3. Provides an optional section for per-run parameter overrides prior to
   model preparation.
4. Calls `sim.run()` to execute simulation preparation, equilibration, DAE
   time integration, mass-balance verification, and chromatogram plotting.

Usage
-----
Run directly from the project root directory:

    python run_simulation.py
"""

from utils.chromatography_model import ChromatographySimulation
import chroma_config as cfg

# 1. Initialize Simulation using settings from chroma_config.py
# This keeps your main script clean and readable.
sim = ChromatographySimulation(
    col_params=cfg.COLUMN_PARAMS,
    resin_params=cfg.RESIN_PARAMS,
    buf_params=cfg.BUFFER_PARAMS,
    prot_params=cfg.PROTEIN_PARAMS,
    isotherm_params=cfg.ACTIVE_ISOTHERM_CONFIG,
    op_params=cfg.OPERATING_PARAMS,
    skid_params=cfg.SKID_PARAMS,
    solv_params=cfg.SOLVER_PARAMS,
)

# 2. (Optional) Override specific settings here before calling sim.run().
# This is useful for quick "what-if" scenarios without editing chroma_config.py.

# Example: Override to run a faster flow rate (mL/min)
# sim.flow_rate = 0.5

# Example: Override to test a different Buffer A inlet pH
# sim.buf_params["ph_inlet_A"] = 6.0

# 3. Run the simulation
# This triggers preparation, initial equilibration, IDA solving, mass balance
# checks, and plotting.
sim.run()
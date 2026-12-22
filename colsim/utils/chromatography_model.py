"""
chromatography_model.py
-----------------------
Core simulation engine for 1D chromatography column dynamics with pore diffusion
and coupled buffer/protein equilibria.

This module defines ChromatographySimulation, which orchestrates:
1. Unpacking user configuration dictionaries (column, resin, buffers, proteins,
   isotherm, operating strategy, and solver settings).
2. Deriving physical/discretized parameters via utils.prepare_simulation.
3. Initializing consistent DAE state vectors, per-variable tolerances, algebraic
   variable masks, inequality constraints, and the sparse Jacobian pattern.
4. Integrating the resulting index-1 Differential-Algebraic Equation (DAE)
   system using SUNDIALS IDA via scikit-sundae (sksundae).
5. Running post-processing mass balance verification and chromatogram plotting.

Unit Conventions
----------------
- Lengths / column dimensions : cm
- Flow rate                   : mL/min
- Phase volumes               : Column Volumes (CV)
- Time                        : s
- Ion / buffer concentrations : M (mol/L)
- Protein concentrations      : mg/mL
"""

# IMPORTANT: Must remain the first import so Windows Conda paths and thread
# environment variables are configured before NumPy/SUNDIALS initialize.
import utils.system_config as system_config  # Configures Windows Conda environments for the chromatography simulation
import cProfile, pstats
import numpy as np
import sksundae as sun
from types import SimpleNamespace

# Custom imports
from utils.initial_conditions import (
    initialize_state_vector,
    initialize_atol_vector,
    test_initialization,
    get_dae_masks,
)
from utils.prepare_simulation import prepare_simulation
from utils.pdes_DAE import column_dae_residuals
from utils.plot_chromatogram import plot_simulation_results
from utils.sanity_check import perform_mass_balance_check
from utils.sparse_jac_DAE import build_jac_sparsity


class ChromatographySimulation:
    """
    End-to-end driver for a single chromatography column simulation.

    Lifecycle
    ---------
    1. Instantiate with configuration dictionaries (typically imported from
       chroma_config.py or chroma_config_auto.py).
    2. Call run() to compute derived physics, solve the DAE system, check
       mass conservation, and generate result plots.

    Notes
    -----
    Derived physical properties (e.g., cross-sectional area, interstitial
    velocity, total duration t_final, buffer/resin lookup tables, and
    discretization matrices) are attached dynamically to self inside
    utils.prepare_simulation.prepare_simulation() when run() is called.
    """

    def __init__(
        self,
        col_params,
        resin_params,
        buf_params,
        prot_params,
        isotherm_params,
        op_params,
        skid_params,
        solv_params,
    ):
        """
        Initialize the simulation engine with configuration dictionaries.

        This unpacks the user configuration but does not yet calculate derived
        physics or resolve database lookups (handled during run() by
        prepare_simulation).

        Unit Conventions
        ----------------
        - Lengths in cm
        - Flow rate in mL/min
        - Phase volumes in Column Volumes (CV)
        - Ion concentrations in M
        - Protein concentrations in mg/mL

        Parameters
        ----------
        col_params : dict
            Column geometry settings with keys "length" (cm), "diameter" (cm),
            and "porosity_extra" (extraparticle void fraction, dimensionless).
        resin_params : dict
            Resin identity and physical/binding-site settings (e.g.,
            "resin_name", "resin_type", "particle_dia_microns",
            "porosity_intra", "IEX_settings"). Stored raw and resolved against
            resin_database.py in prepare_simulation.
        buf_params : dict
            Mobile phase chemistry for "Load" (Buffer A) and "Elute" (Buffer B),
            each specifying "pH", "salt_mM", and "buffer_species".
        prot_params : dict
            Feed and protein species configuration, including "protein_binding"
            (bool), "cf_total" (mg/mL), and "species" (list of per-protein
            parameter dicts).
        isotherm_params : dict
            Active isotherm configuration dictionary (typically
            ACTIVE_ISOTHERM_CONFIG) containing "model" and "params".
        op_params : dict
            Chromatography method/recipe: "flow_rate" (mL/min),
            "gradient_type" ("linear" or "step"), "volumes"
            (equilibrate/load/wash in CV), and either "linear_settings" or
            "step_settings".
        skid_params: dict
            AKTA skid configuration dictionary containing extra column
            dead volume (ml) (measured with zero volume connector) and
            UV detector saturation limit.
        solv_params : dict
            Numerical discretization and SUNDIALS/IDA settings: "nrad", "nax",
            "discretization" ("WENO5" or "BFD"), "rtol", "ion_atol",
            "protein_atol", "log_comp_atol", and "Davies_eqn"
            ("Enabled"/"Disabled").
        """
        # --- Unpack Column Params ---
        self.L = col_params["length"]
        self.d = col_params["diameter"]
        self.Ee = col_params["porosity_extra"]

        # Store raw resin config; resolved & unpacked in prepare_simulation.py
        self.resin_params = resin_params

        # Store AKTA skid config
        self.system_dead_volume = skid_params["system_dead_volume"]
        self.UV_saturation_limit = skid_params["UV_saturation_limit"]
        self.protein_plot_units = skid_params.get("protein_plot_units", "mg/ml").lower()

        # --- Unpack Operating Params ---
        self.flow_rate = op_params["flow_rate"]
        self.gradient_type = op_params["gradient_type"]

        # Unpack core phases used in all methods (in Column Volumes)
        self.equilibration_volume = op_params["volumes"]["equilibrate"]
        self.load_volume = op_params["volumes"]["load"]
        self.wash_volume = op_params["volumes"]["wash"]

        # Conditionally unpack gradient settings based on type
        if self.gradient_type == "linear":
            self.linear_settings = op_params.get("linear_settings", {})

        elif self.gradient_type == "step":
            self.step_settings = op_params.get("step_settings", [])

        # --- Unpack Solver Params ---
        self.nrad = solv_params["nrad"]
        self.nax = solv_params["nax"]
        self.discretization = solv_params["discretization"]
        self.rtol = solv_params["rtol"]
        self.ion_atol = solv_params["ion_atol"]
        self.protein_atol = solv_params["protein_atol"]
        self.log_comp_atol = solv_params["log_comp_atol"]
        self.Davies = solv_params.get("Davies_eqn", "enabled").lower() == "enabled"
        self.enable_profiling = solv_params.get("enable_profiling", False)

        # Store raw chemistry, protein, and isotherm configs for prepare_simulation()
        self.buf_params = buf_params
        self.prot_params = prot_params
        self.protein_binding = prot_params.get("protein_binding", True)
        self.isotherm_params = isotherm_params

        # Internal tracking for printing simulation progress inside residual evaluations
        self._last_print_time = 0.0
        self._highest_t_reached = 0.0
        self._print_interval = 100.0

    def run(self, run_id="default_run"):
        """
        Execute the full chromatography simulation workflow.

        Prepares derived parameters and initial conditions, integrates the
        sparse DAE system using SUNDAE/IDA, optionally prints runtime profiling
        stats, checks overall mass balance, and generates output plots.

        Parameters
        ----------
        run_id : str, optional
            Identifier label used in console logs, mass-balance summaries,
            and output plot titles/filenames (default: "default_run").
        enable_profiling : bool, optional
            If True, profile the setup and solve phases with cProfile and
            print the top 20 cumulative-time bottlenecks (default: False).

        Returns
        -------
        solution : types.SimpleNamespace
            Container holding the solver trajectory with attributes:

            - t : np.ndarray, shape (n_steps,)
                Internal time points (s) taken by the IDA solver from 0 to
                self.t_final.
            - y : np.ndarray, shape (n_states, n_steps)
                State matrix transposed to match scipy.integrate layout,
                stacked as [q_all, cp_all, cm_all, log_comp_all].

        Raises
        ------
        RuntimeError
            If test_initialization() reports that the initial DAE residuals
            are not consistent within tolerance.

        References
        ----------
        SUNDAE IDA API documentation:
        https://scikit-sundae.readthedocs.io/en/stable/api/sksundae/ida/
        """
        # Optionally enable cProfile to capture cumulative timing bottlenecks across the run
        profiler = None
        if self.enable_profiling:
            profiler = cProfile.Profile()
            profiler.enable()

        # ------------------------------------------------------------
        # 1. Run setup logic
        # ------------------------------------------------------------
        # Resolves resin/buffer databases, builds spatial grids, and attaches
        # derived physical parameters (including self.t_final) onto self.
        prepare_simulation(self)

        # --- Multi-Buffer Print ---
        buffer_names = self.unique_buffers
        buffer_sys_name = " + ".join(buffer_names)

        print(f"\n--- Starting Simulation: {buffer_sys_name} ({self.resin_type}) ---")
        print(f"Gradient: {self.gradient_type}, Flow: {self.flow_rate} ml/min")

        # ------------------------------------------------------------
        # 2. Progress tracking
        # ------------------------------------------------------------
        self._highest_t_reached = 0.0
        self._print_interval = 100.0  # s

        """
        State vector layout (length N_states):

        y  = [q_all, cp_all, cm_all, log_comp_all]
             - q_all        : adsorbed protein concentrations (differential)
             - cp_all       : pore-phase concentrations (differential)
             - cm_all       : mobile-phase concentrations (differential)
             - log_comp_all : log10 equilibrium/speciation variables (algebraic)

        yd = time derivative vector dy/dt (same length as y; entries for
             algebraic indices in log_comp_all are ignored by IDA).
        """

        # ------------------------------------------------------------
        # 3. Initial conditions
        # ------------------------------------------------------------
        y0 = initialize_state_vector(self)
        yd0 = np.zeros_like(y0)

        # Verify initial DAE residuals are within tolerance before launching IDA;
        # aborts early if the equilibrium/IC initialization is inconsistent.
        if not test_initialization(self, y0, yd0):
            raise RuntimeError("Initial DAE residual check failed")

        # Build per-state absolute tolerances matching the state vector layout
        atol_vector = initialize_atol_vector(self)

        assert len(atol_vector) == len(y0), (
            f"atol vector length ({len(atol_vector)}) "
            f"must match y0 length ({len(y0)})!"
        )

        # ------------------------------------------------------------
        # 4. Define SUNDAE residual wrapper
        # ------------------------------------------------------------
        def sundae_residual(t, y, yp, res):
            """Evaluate DAE residual F(t, y, y') = 0 in-place for SUNDAE/IDA."""
            res[:] = column_dae_residuals(t, y, yp, self)
            return 0  # Return 0 to indicate success to SUNDAE.

        # ------------------------------------------------------------
        # 5. Determine algebraic variables
        # ------------------------------------------------------------
        # algebraic_idx : indices of purely algebraic variables (no dy/dt term)
        # constraints   : per-state SUNDIALS constraint codes
        #                 (-2: <0, -1: <=0, 0: unconstrained, +1: >=0, +2: >0)
        algebraic_idx, constraints = get_dae_masks(self)

        # ------------------------------------------------------------
        # 6. Translate inequality constraints
        # ------------------------------------------------------------
        constraints = np.asarray(constraints)

        # Specifies indices 'i' in the 'y' state variable array for which
        # inequality constraints should be applied (non-zero entries).
        constraints_idx = np.flatnonzero(constraints)
        # Array of equal length specifying the constraint type code at each index.
        constraints_type = constraints[constraints_idx].astype(int)

        # ------------------------------------------------------------
        # 7. Build Jacobian sparsity pattern
        # ------------------------------------------------------------
        # Precomputing the exact sparse structure lets IDA color and evaluate
        # finite-difference Jacobians in O(bandwidth) residual calls instead of O(N).
        sparsity = build_jac_sparsity(self)

        assert sparsity.shape == (len(y0), len(y0)), (
            f"Jacobian sparsity shape {sparsity.shape} does not match "
            f"system size {(len(y0), len(y0))}"
        )

        # ------------------------------------------------------------
        # 8. Create SUNDAE IDA solver
        # ------------------------------------------------------------
        solver = sun.ida.IDA(
            sundae_residual,

            # DAE structure (algebraic vs differential)
            algebraic_idx=algebraic_idx,

            # Optional: calculate initial consistent time derivatives (yp0) prior to t=0 step
            # calc_initcond='yp0',

            # Sparse Jacobian using SuperLU_MT direct sparse linear solver
            linsolver="sparse",
            sparsity=sparsity,

            # Let SUNDAE construct the sparse numerical Jacobian via graph coloring
            jacfn=None,

            # Integration tolerances
            rtol=self.rtol,
            atol=atol_vector,

            # Solver limits
            max_num_steps=10000,

            # Constraint handling
            constraints_idx=constraints_idx,
            constraints_type=constraints_type,

            # Thread count for SuperLU_MT (set nthreads=-1 to use all available CPU threads,
            # though multithreading is typically slower for narrow 1D column Jacobians)
            # nthreads=-1,
            nthreads=1,  # Use a single CPU thread for SuperLU -- this performs best unless using an extremely large grid
        )

        # ------------------------------------------------------------
        # 9. Solve
        # ------------------------------------------------------------
        # Pass a 2-element span [t0, t_final] so soln.t returns the solver's
        # exact adaptive internal time steps without extra interpolation points.
        t_span = [0.0, self.t_final]
        # t_eval = np.linspace(0.0, self.t_final, 1000)

        print(
            f"\nSolving DAEs using SUNDAE/IDA "
            f"(t_final={self.t_final:.1f}s)..."
        )

        soln = solver.solve(t_span, y0, yd0)  # Previously used fixed t_eval grid

        # ------------------------------------------------------------
        # 10. Solver statistics
        # ------------------------------------------------------------
        print("\n--- Solver Summary ---")

        # SUNDAE's result object contains solver status, step counts, and stats.
        print(soln)

        # ------------------------------------------------------------
        # 11. Profiling
        # ------------------------------------------------------------
        if profiler is not None:
            profiler.disable()
            stats = pstats.Stats(profiler).sort_stats("cumtime")

            print("\n--- Top Bottlenecks ---")
            stats.print_stats(12)

        # ------------------------------------------------------------
        # 12. Post-processing
        # ------------------------------------------------------------
        print(f"\n--- [{run_id}] Simulation finished, moving on to plotting ---")

        self.internal_t = soln.t

        # Transpose soln.y from SUNDAE's (n_steps, n_states) to (n_states, n_steps)
        # for compatibility with downstream mass-balance and plotting routines.
        solution = SimpleNamespace(
            t=soln.t,
            y=soln.y.T,
        )

        perform_mass_balance_check(solution, self, run_id=run_id)
        plot_simulation_results(solution, self, run_id=run_id)

        print(f"\n--- [{run_id}] Post-processing complete ---")

        return solution
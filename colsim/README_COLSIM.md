# ChromaPH — Column Simulation (`colsim`)

`colsim` models pH-dependent ion-exchange chromatography by coupling packed-bed convection, intraparticle pore diffusion, dynamic buffer and resin titration, and equilibrium protein adsorption inside a differential-algebraic equation (DAE) solver (**SUNDIALS IDA**).

> **Repository Documentation**
>
> - **Installation & Conda Environment:** See the root `README.md` for package setup and creating the `chromaph_env` Conda environment.
> - **Protein pKa Predictor:** See the `pka/README.md` for generating exposed-residue protein pKa CSV files used by `colsim`.
> - **Column Simulation (this guide):** Quick-start usage and configuration reference for `colsim`.

---

## Quick Start

1. **Activate the Conda environment** (or select `chromaph_env` as your interpreter in VS Code):

   ```bash
   conda activate chromaph_env
   ```
2. **Edit your simulation parameters** in `colsim/chroma_config.py`.
3. **Run the simulation from the project root directory** (so relative paths such as `BASE_PKA_DIR` resolve correctly):

   ```bash
   python colsim/run_simulation.py
   ```

   *(In VS Code, you can also open `colsim/run_simulation.py` and click **Run ▶**.)*

> **First-run note:** On your very first run, expect a ~60-second pause while Numba compiles the physics kernels into native machine code (>10× faster than pure Python). Subsequent runs reuse the cached binaries and start immediately.

---

## Configuration Overview (`colsim/chroma_config.py`)

All simulation settings are defined as Python dictionaries inside `colsim/chroma_config.py`:

| Section / Dictionary                     | Purpose                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BASE_PKA_DIR`                         | Base path to protein pKa CSV outputs (default: `pka/results/protein_pka_analysis`).                                                                                                                                                                                                                                                                                  |
| `COLUMN_PARAMS`                        | Packed-bed `length` (cm), `diameter` (cm), and extraparticle void fraction `porosity_extra` ($\varepsilon_c$).                                                                                                                                                                                                                                                 |
| `RESIN_PARAMS`                         | Auto-load a resin from `resin_database.py` via `resin_name` (case/space-insensitive), or set `"Custom"` to specify `resin_type` (`"CEX"` / `"AEX"`), `particle_dia_microns` ($\mu\text{m}$), `porosity_intra` ($\varepsilon_p$), and `IEX_settings["sites"]` (name, local pKa, and capacity in $\text{M}$).                                    |
| `BUFFER_PARAMS`                        | Two-buffer compositions for `Load` (Buffer A) and `Elute` (Buffer B): `pH`, `salt_mM` (NaCl), and `buffer_species` (`name`, `conc_mM`). `Load` and `Elute` do **not** need matching buffer lists or order; absent species are initialized at a trace baseline.                                                                                 |
| `PROTEIN_PARAMS`                       | `protein_binding` (`True`/`False`), `cf_total` ($\text{mg/mL}$), and `species` list (`name`, `fraction`, `mw_kDa`, `diffusion_coeff` in $\text{cm}^2/\text{s}$, `extinction_coeff` in $(\text{mg/mL})^{-1}\cdot\text{cm}^{-1}$, and `pka_csv`).                                                                                            |
| `ISOTHERM_TYPE` & `ISOTHERM_LIBRARY` | Select one of the supported models (`SMA`, `LANGMUIR_PH`, `HAHN_PH`, `COLLOIDAL_PH`, `COLLOIDAL_BRISKOT_PH`, `SMA_PH`). Per-protein lists must match the length and order of `PROTEIN_PARAMS["species"]`.                                                                                                                                                |
| `OPERATING_PARAMS`                     | `flow_rate` ($\text{mL/min}$), `gradient_type` (`"linear"` or `"step"`), core `volumes` (`equilibrate`, `load`, `wash` in CV), and `linear_settings` or `step_settings`.                                                                                                                                                                         |
| `SKID_PARAMS`                          | `system_dead_volume` ($\text{mL}$), `UV_saturation_limit` ($\text{AU}$), and `protein_plot_units` (`"mg/ml"` or `"AU"`).                                                                                                                                                                                                                                 |
| `SOLVER_PARAMS`                        | Grid resolution (`nax`, `nrad`), `discretization` (`"WENO5"` or `"BFD"`), IDA tolerances (`rtol`, `ion_atol`, `protein_atol`, `log_comp_atol`), `Davies_eqn` (`"Enabled"` / `"Disabled"`, using a safeguarded 1D Newton-bisection solver with smooth $I_{\max} = 1.0\text{ M}$ saturation), and `enable_profiling` (`True` / `False`). |

For full parameter descriptions, literature citations, and troubleshooting notes, refer to the **ChromaPH Column Simulation User Manual & Configuration Reference** (`261222 ChromaPH_User_Manual_Reference_Guide.docx`).

---

## Pre-Run Checklist

- **Protein mass fractions** across `PROTEIN_PARAMS["species"]` must sum to `1.0`.
- **Isotherm list lengths** in the active `ISOTHERM_LIBRARY` entry must match the number and order of proteins in `PROTEIN_PARAMS["species"]`.
- **Resin selection:** Setting `resin_name` to a database entry overrides custom `resin_type`, `particle_dia_microns`, and `IEX_settings` (`porosity_intra` is kept as a fallback if missing from the database). Use `"Custom"` to apply all custom fields.
- **UV absorbance plotting:** If `SKID_PARAMS["protein_plot_units"]` is set to `"AU"`, ensure every protein species defines a valid `extinction_coeff`.
- **Types & keys:** Use Python booleans (`True`/`False`) for `protein_binding` and `enable_profiling`. `ISOTHERM_TYPE` is matched case-insensitively against `ISOTHERM_LIBRARY`.
- **Key unit conventions:** Column `length`/`diameter` in $\text{cm}$; resin `capacity` in $\text{M}$ ($\text{meq/mL resin}$); `qm`/`q_vec` in $\text{mol/L particle}$; protein radius `a` in $\text{m}$ for `COLLOIDAL_PH` vs. $\text{nm}$ for `COLLOIDAL_BRISKOT_PH`; `system_dead_volume` in $\text{mL}$.

---

## Outputs & Diagnostics

During a run, `colsim` prints progress and verification summaries to the terminal and writes outputs to the working directory:

- **Initialization Summary:** Resin source (database vs. custom), active buffers, loaded protein pKa files, calculated pI and load-pH charges, and the $t = 0$ equilibrated state (concentrations, Donnan potential/ratio, adsorbed counterions).
- **Initialization Consistency Test:** Verifies that DAE residuals are consistent at $t = 0$ (typically $< 10^{-6}$) before launching integration.
- **Progress Report & Solver Summary:** Elapsed simulation time, percent completion, solver status (`nfev`, `njev`), and optional `cProfile` bottleneck breakdown when `enable_profiling = True`.
- **Mass Balance Check:** Percent recovery for every ion, buffer, and protein species.
- **Plots & Excel Export:** Saves the chromatogram plot (in `mg/mL` or total UV `AU`, subject to `UV_saturation_limit`), axial pore pH plot, and an Excel workbook with `Config` and `Results` tabs.

---

## Current Limitations & Planned Features

- Protein A (`"ProA"`) resin modeling is not yet implemented.
- Three-or-more-buffer recipes and combined linear/step gradients are planned.

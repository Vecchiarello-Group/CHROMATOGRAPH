# ChromaPH – Installation Guide

**CHROMA**tography and **PH**-dependent simulation framework

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=Vecchiarello-Group.CHROMATOGRAPH)
![Version](https://img.shields.io/badge/Version-1.0.0-blue.svg)
![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![LocalColabFold](https://img.shields.io/badge/LocalColabFold-1.5.5-orange.svg)
![AlphaFold](https://img.shields.io/badge/AlphaFold-Structure%20Prediction-red.svg)
![PROPKA](https://img.shields.io/badge/PROPKA-pKa%20Prediction-purple.svg)
![FreeSASA](https://img.shields.io/badge/FreeSASA-SASA-yellow.svg)
![mAbLab](https://img.shields.io/badge/mAbLab-Antibodies-blueviolet.svg)
![AntPack](https://img.shields.io/badge/AntPack-0.3.6.1-orange.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-green.svg)
![scikit-sundae](https://img.shields.io/badge/scikit--sundae-Solvers-blue.svg)
![Numba](https://img.shields.io/badge/Numba-JIT-brightgreen.svg)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900.svg)

ChromaPH is an open-source Python framework for chromatography modeling,
pH-dependent simulations, protein and antibody structure prediction,
and residue-specific pKa estimation.

This guide describes how to install LocalColabFold, configure the required
Python environment, and install ChromaPH and its dependencies.

## Prerequisites

Before starting the installation, ensure that the following tools are available:

- Linux operating system (recommended).
- NVIDIA GPU with compatible drivers (recommended for structure prediction).
- Conda or Miniforge.
- Git and wget.
- Internet connection.


## Quick Installation (Recommended – Linux + NVIDIA GPU)

The easiest way to install ChromaPH and its dependencies is to use the
provided automated installation script.

### 1. Download and Run the Installation Script

Download the provided `installation_linux.sh` script from this repository
and run:

```bash
bash installation_linux.sh
```

The script automatically:

- Downloads and installs LocalColabFold v1.5.5.
- Clones the LocalColabFold Conda environment.
- Creates a new environment named `chromaph_env`.
- Installs all additional Python dependencies.
- Installs ChromaPH from its public GitHub repository.

**Note:** This step may take several minutes, depending on the
internet connection and system configuration.

### 2. Activate the Environment

```bash
conda activate chromaph_env
```

### 3. Verify the Installation

```bash
pip show ChromaPH
```

The `chromaph_env` environment is now ready to use.

---

## macOS Users

LocalColabFold can also be installed on macOS. However, NVIDIA CUDA
acceleration is not available, and CPU-based structure predictions
may be significantly slower.

For a small test sequence (~58 amino acids), structure prediction may
take approximately 30 minutes, depending on the hardware.

This option is useful for testing the workflow before setting up a
full Linux environment with NVIDIA GPU support.

Manual LocalColabFold installation instructions for macOS are available at:

[LocalColabFold v1.5.5 Installation Guide](https://github.com/YoshitakaMo/localcolabfold/blob/main/v1.5.5_old_installers/README.md)

After installing LocalColabFold, follow the environment configuration
and dependency installation steps below, adapting the environment
path to your local installation.

**Note:** Full compatibility of ChromaPH and its dependencies with macOS
has not been validated.

---

## Manual Installation (Linux)

The following instructions are intended for Linux users who prefer
to install and configure the environment manually.

### 1. Download the LocalColabFold Installer

```bash
wget -O install_colabbatch_linux.sh [https://github.com/danielgarzonotero/localcolabfold/raw/main/v1.5.5_old_installers/install_colabbatch_linux.sh](https://github.com/danielgarzonotero/localcolabfold/raw/main/v1.5.5_old_installers/install_colabbatch_linux.sh)
```

### 2. Make the Installer Executable and Run It

```bash
chmod +x install_colabbatch_linux.sh
bash install_colabbatch_linux.sh
```

**Note:** This step may take several minutes, depending on the
internet connection and system configuration.

### 3. Clone the LocalColabFold Conda Environment

Define the path to the original LocalColabFold environment.

```bash
ENV_PATH="$(pwd)/localcolabfold/colabfold-conda"
```

Clone the environment into a new Conda environment named `chromaph_env`.

```bash
conda create --name chromaph_env --clone "$ENV_PATH" -y
```

### 4. Activate the New Environment

```bash
conda activate chromaph_env
```

### 5. Install Additional Dependencies

Upgrade pip:

```bash
pip install --upgrade pip
```

Install the required Python packages:

```bash
pip install ipykernel
pip install --upgrade propka
pip install freesasa
pip install scikit-learn
pip install mAbLab --no-deps
pip install antpack==0.3.6.1
pip install python-Levenshtein
pip install scikit-sundae
pip install numba
```

### 6. Install ChromaPH

Install ChromaPH directly from the public GitHub repository.

```bash
pip install git+[https://github.com/Vecchiarello-Group/CHROMATOGRAPH.git](https://github.com/Vecchiarello-Group/CHROMATOGRAPH.git)
```

No authentication or GitHub access token is required.

### 7. Verify the Installation

```bash
pip show ChromaPH
```

Optionally, check for dependency conflicts:

```bash
pip check
```

**Done:** The `chromaph_env` environment is ready to use.

---

## Using ChromaPH

Activate the environment before running any scripts, tutorials,
or simulations:

```bash
conda activate chromaph_env
```

To register the environment as a Jupyter kernel, run:

```bash
python -m ipykernel install --user --name chromaph_env --display-name "Python (ChromaPH)"
```

Select **Python (ChromaPH)** as the kernel when running the
provided Jupyter notebooks.

To deactivate the environment:

```bash
conda deactivate
```

---

## pKa Prediction and Structure Modeling Tutorial

For detailed instructions on using the pKa prediction module,
please refer to the following Jupyter notebook:

[![Tutorial](https://img.shields.io/badge/Tutorial-testing__pka.ipynb-F37626?logo=jupyter)](testing_pka.ipynb)

### [testing_pka.ipynb](testing_pka.ipynb)

The pKa prediction module estimates the pKa values of solvent-exposed
titratable residues in proteins and antibodies by integrating structural
information, solvent accessibility calculations, and residue-specific
pKa predictions.

The tutorial provides step-by-step instructions and practical examples
for the following workflows:

### 1. pKa Prediction from Existing Protein and Antibody Structures

- Loading molecular structures in PDB or mmCIF formats.
- Calculating solvent-accessible surface areas (SASA) using FreeSASA.
- Identifying solvent-exposed titratable residues.
- Estimating residue-specific pKa values using PROPKA.
- Processing and analyzing the resulting pKa predictions.

### 2. Protein Structure Prediction and pKa Estimation

- Predicting protein structures from amino acid sequences using
  LocalColabFold.
- Processing the predicted protein structures.
- Identifying solvent-exposed titratable residues.
- Estimating the pKa values of the identified residues.

### 3. Antibody Structure Prediction and pKa Estimation

- Predicting antibody structures using LocalColabFold.
- Processing the predicted antibody structures.
- Identifying solvent-exposed titratable residues.
- Estimating the pKa values of the identified residues.

These workflows enable users to estimate the pKa values of solvent-exposed
titratable residues using either experimentally determined or
computationally predicted molecular structures.

Before running the tutorial, ensure that ChromaPH and its dependencies
are installed and selected.

---

## Column Simulation Module (`colsim`)

For detailed configuration instructions and documentation for the column
simulation module, please refer to the dedicated module README:

[![Documentation](https://img.shields.io/badge/Docs-README__COLSIM.md-1B365D?logo=markdown)](colsim/README_COLSIM.md)
[![Notebook](https://img.shields.io/badge/Notebook-setup__simulation.ipynb-F37626?logo=jupyter)](colsim/setup_simulation.ipynb)

### [colsim/README_COLSIM.md](colsim/README_COLSIM.md)

The `colsim` module models pH-dependent ion-exchange chromatography by
coupling packed-bed convection (`WENO5` or `BFD`), intraparticle pore
diffusion, dynamic buffer and resin titration (with optional Davies
activity correction), and equilibrium protein adsorption inside the
SUNDIALS IDA differential-algebraic equation (DAE) solver.

The module README covers:

### 1. Configuring a Simulation (`colsim/chroma_config.py`)

- Defining column geometry (`COLUMN_PARAMS`), resin library selection or
  custom `CEX`/`AEX` functional groups (`RESIN_PARAMS`), and two-buffer
  mobile phase chemistry (`BUFFER_PARAMS`, with `Load` and `Elute`
  accepting different buffer species and order).
- Linking exposed-residue protein pKa CSV files generated by the pKa
  prediction workflow via `BASE_PKA_DIR` and `PROTEIN_PARAMS` (including
  optional `extinction_coeff` values for UV absorbance plotting).
- Choosing an adsorption isotherm from the six supported models: `SMA`,
  `LANGMUIR_PH`, `HAHN_PH`, `COLLOIDAL_PH`, `COLLOIDAL_BRISKOT_PH`, and
  `SMA_PH`.
- Setting linear or step gradient recipes (`OPERATING_PARAMS`),
  pre-column dead volume and UV display settings (`SKID_PARAMS`), and
  integrator tolerances, Davies activity correction, and profiling
  (`SOLVER_PARAMS`).

### 2. Running a Simulation (`colsim/run_simulation.py`)

From the project root directory with `chromaph_env` activated, run:

```bash
conda activate chromaph_env
python colsim/run_simulation.py
```

**Note:** On the first run, expect an approximately 60-second pause
while Numba compiles the solver kernels. Subsequent runs start
immediately using cached binaries.

### 3. Expected Outputs and Diagnostics

- Terminal initialization summary, `t = 0` DAE consistency check,
  solver statistics (plus optional `cProfile` breakdown), and species
  mass balance recoveries.
- Exported chromatogram plot (`mg/mL` or total UV `AU`), axial pore pH
  plot, and Excel workbook containing `Config` and `Results` tabs.

**Current Scope:** `colsim` supports two-buffer (`Load`/`Elute`) linear
and step gradients on `CEX` and `AEX` resins. Protein A (`ProA`),
three-or-more-buffer/combined gradients, and the `MMCICC_PH` isotherm
are planned for future releases.

---

## Authors

ChromaPH was developed at the University of Virginia as part of
a research initiative supported by the National Institute for
Innovation in Manufacturing Biopharmaceuticals (NIIMBL).

- **Seth Kriz** — eda3cm@virginia.edu
- **Daniel Garzon Otero** — vvd9fd@virginia.edu
- **Nick Vecchiarello** — qzv7pp@virginia.edu
- **Camille Bilodeau** — cur5wz@virginia.edu

## License

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

ChromaPH is distributed under the GNU Affero General Public License
v3.0 (AGPL-3.0).

See the [LICENSE](LICENSE) file for the full license text.

## Support

For questions, bug reports, or feature requests, please open an issue
in the [GitHub repository](https://github.com/Vecchiarello-Group/CHROMATOGRAPH/issues).

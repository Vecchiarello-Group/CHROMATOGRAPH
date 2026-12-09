# ChromaPH – Installation Guide

**CHROMA**tography and **PH**-dependent simulation framework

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

### 3. Activate the Environment

```bash
conda activate chromaph_env
```

### 4. Verify the Installation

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

---

## Manual Installation (Linux)

The following instructions are intended for Linux users who prefer
to install and configure the environment manually.

### 1. Download the LocalColabFold Installer

```bash
wget -O install_colabbatch_linux.sh https://github.com/danielgarzonotero/localcolabfold/raw/main/v1.5.5_old_installers/install_colabbatch_linux.sh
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
pip install git+https://github.com/Vecchiarello-Group/CHROMATOGRAPH.git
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

## Authors

ChromaPH was developed at the University of Virginia as part of
a research initiative supported by the National Institute for
Innovation in Manufacturing Biopharmaceuticals (NIIMBL).

- **Seth Kriz** — eda3cm@virginia.edu
- **Daniel Garzon Otero** — vvd9fd@virginia.edu
- **Nick Vecchiarello** — qzv7pp@virginia.edu
- **Camille Bilodeau** — cur5wz@virginia.edu


## License

ChromaPH is distributed under the GNU Affero General Public License
v3.0 (AGPL-3.0).

See the [LICENSE](LICENSE) file for the full license text.

## Support

For questions, bug reports, or feature requests, please open an issue
in the [GitHub repository](https://github.com/Vecchiarello-Group/CHROMATOGRAPH/issues).
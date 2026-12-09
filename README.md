# Installation Guide

This README explains how to install LocalColabFold and set up the required environment.

## Quick Installation (Recommended – Linux + NVIDIA GPU)

The easiest way to install everything on Linux with GPU support.

### Run the provided script for automatic installation.

```sh
bash installation_linux.sh
```

This script installs LocalColabFold, clones the conda environment, and installs all extra dependencies.

### macOS Users

Warning for macOS users: GPUs are not supported, so predictions will be slower. For a small test sequence (~58 amino acids), it may take ~30 minutes. Still useful for testing the workflow before setting up a full Linux + GPU environment.

# Manual instructions for macOS are provided at:

https://github.com/YoshitakaMo/localcolabfold/blob/main/v1.5.5_old_installers/README.md

# Manual Installation (Linux)

Step-by-step manual installation for Linux users who do not want to use the automated script.

## 1. Download the LocalColabFold Installer

Download the installer script from GitHub.

```sh
wget -O install_colabbatch_linux.sh https://github.com/danielgarzonotero/localcolabfold/raw/main/v1.5.5_old_installers/install_colabbatch_linux.sh
```

## 2. Make it Executable and Run It

Make the installer script executable and execute it.

```sh
chmod +x install_colabbatch_linux.sh
```

```sh
bash install_colabbatch_linux.sh
```

## Note: This step may take ~5 minutes.

## 3. Clone the LocalColabFold Conda Environment

After installation, clone the provided conda environment into a new one.

```sh
ENV_PATH="$(pwd)/localcolabfold/colabfold-conda"
```

```sh
conda create --name niimbl_env --clone "$ENV_PATH" -y
```

## 4. Activate the New Environment

Activate the cloned environment.

```sh
conda activate niimbl_env
```

## 5. Install Additional Dependencies

Install required Python packages.

```sh
pip install ipykernel
```

```sh
pip install --upgrade propka
```

```sh
pip install freesasa
```

```sh
pip install scikit-learn
```

```sh
pip install mAbLab
```

```sh
conda install -y -c conda-forge pdbfixer
```

**Done**: The environment is ready to use.

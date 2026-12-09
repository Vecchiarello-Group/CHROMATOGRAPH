#!/bin/bash
# setup_chromaph.sh
# This script installs LocalColabFold, clones the environment, and installs ChromaPH

set -e
set -o pipefail

echo "=== Step 1: Download the LocalColabFold installer ==="
wget -O install_colabbatch_linux.sh https://github.com/danielgarzonotero/localcolabfold/raw/main/v1.5.5_old_installers/install_colabbatch_linux.sh

echo "=== Step 2: Make it executable and run the installer ==="
echo "(This step may take ~5 minutes, please be patient...)"
chmod +x install_colabbatch_linux.sh
bash install_colabbatch_linux.sh

# Define the original environment path and new environment name
ENV_PATH="$(pwd)/localcolabfold/colabfold-conda"
ENV_NAME="chromaph_env"

echo "=== Step 3: Clone the env into a new conda environment ==="
conda create --name "$ENV_NAME" --clone "$ENV_PATH" -y

echo "=== Step 4: Activate the new environment ==="
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "=== Step 5: Install additional packages ==="

echo "Installing/upgrading pip..."
pip install --upgrade pip

echo "Installing ipykernel..."
pip install ipykernel

echo "Upgrading propka..."
pip install --upgrade propka

echo "Installing freesasa..."
pip install freesasa

echo "Installing scikit-learn..."
pip install scikit-learn

echo "Installing mAbLab..."
pip install mAbLab --no-deps

echo "Installing antpack..."
pip install antpack==0.3.6.1

echo "Installing python-Levenshtein..."
pip install python-Levenshtein

echo "Installing scikit-sundae..."
pip install scikit-sundae

echo "Installing numba..."
pip install numba

echo "=== Step 6: Install ChromaPH ==="
pip install git+https://github.com/Vecchiarello-Group/CHROMATOGRAPH.git

echo "=== Done: '$ENV_NAME' environment is ready ==="
echo "To use it: conda activate $ENV_NAME"
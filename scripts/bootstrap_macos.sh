#!/usr/bin/env bash
# Bootstrap script for macOS - sets up the ClearCut project
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== ClearCut bootstrap ==="

# Check Python version
if ! command -v python3.11 &>/dev/null; then
    if command -v python3 &>/dev/null; then
        PYTHON_CMD="python3"
        echo "Warning: python3.11 not found, using python3 instead"
    else
        echo "Error: Python 3.11+ required"
        exit 1
    fi
else
    PYTHON_CMD="python3.11"
fi

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    "$PYTHON_CMD" -m venv .venv
fi

source .venv/bin/activate

# Upgrade pip and core tools
echo "Upgrading pip..."
python -m pip install --upgrade pip setuptools wheel

# Install core dependencies
echo "Installing core dependencies..."
pip install pillow numpy pandas pyyaml rich typer "rembg[cpu]" scikit-image

# Install ML dependencies (behind feature flag)
if [ "${INSTALL_ML_DEPS:-1}" = "1" ]; then
    echo "Installing ML dependencies (PyTorch, transformers)..."
    pip install torch torchvision transformers
fi

# Create data directories
echo "Creating data directories..."
mkdir -p data/input data/output/{selected,per_engine,reports,contact_sheets} data/cache data/logs

# Verify installation
echo "Verifying installation..."
python -c "import rembg; print('rembg OK')"
python -c "import PIL; print('Pillow OK')"
python -c "import numpy; print('numpy OK')"

echo ""
echo "=== Bootstrap complete ==="
echo "Activate environment: source .venv/bin/activate"
echo "Run pipeline: python -m clearcut.cli run --input ./data/input --output ./data/output"

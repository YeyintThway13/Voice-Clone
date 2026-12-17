#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "========================================================"
echo "  VoxCPM2 Local Voice Studio - macOS 1-Click Launcher"
echo "========================================================"
echo ""

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/4] Checking for uv (Python manager)..."
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

    if ! command -v uv >/dev/null 2>&1; then
        echo "Installing uv automatically..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi

    if ! command -v uv >/dev/null 2>&1; then
        echo "ERROR: Could not install uv automatically."
        echo "Install it manually from https://docs.astral.sh/uv/ and re-run."
        read -n 1 -s -r -p "Press any key to close..."
        exit 1
    fi

    echo "[2/4] Creating Python 3.12 virtual environment..."
    uv venv --python 3.12 .venv

    echo "[3/4] Installing PyTorch (Apple Silicon MPS / CPU)..."
    uv pip install --python .venv/bin/python torch torchaudio

    echo "[4/4] Installing VoxCPM2 and Studio dependencies..."
    uv pip install --python .venv/bin/python -r requirements.txt

    echo ""
    echo "Setup complete! First generation will download VoxCPM2 weights (~5 GB) once."
    echo ""
fi

export VOXCPM_OPEN_BROWSER=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "Starting VoxCPM2 Studio at http://127.0.0.1:7860 ..."
echo "Keep this window open while using the app. Press Ctrl+C to stop."
echo ""
set +e
.venv/bin/python app.py
EXIT_CODE=$?
if [ "$EXIT_CODE" -ne 0 ]; then
    echo ""
    echo "========================================================"
    echo "  Server exited with code $EXIT_CODE."
    if [ "$EXIT_CODE" -eq 137 ]; then
        echo "  macOS killed the process (out of memory / SIGKILL)."
        echo "  Try closing heavy apps or running with: VOXCPM_DEVICE=cpu"
    fi
    echo "========================================================"
    read -n 1 -s -r -p "Press any key to close..."
fi

#!/bin/bash
# =============================================================================
# setup.sh — Pre-Fall Detection System Environment Setup
# =============================================================================
# Run this script on your Jetson Nano Orin after flashing JetPack 5.1.x
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# Author: Pre-Fall Detection System
# =============================================================================

set -euo pipefail

# ── Colour output ─────────────────────────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Colour

log_info()    { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warning() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── Config ────────────────────────────────────────────────────────────────────
PYTHON_VERSION="3.8"
VENV_DIR="venv"
MODELS_DIR="models"
LOGS_DIR="logs"
DATA_DIR="data/training_sequences"

log_info "========================================================"
log_info "  Pre-Fall Detection System — Environment Setup"
log_info "========================================================"

# ── System packages ───────────────────────────────────────────────────────────
log_info "Installing system dependencies …"
sudo apt-get update -qq
sudo apt-get install -y \
    python3-pip \
    python3-venv \
    libopencv-dev \
    python3-opencv \
    v4l-utils \
    cmake \
    git \
    curl

# ── Python virtual environment ────────────────────────────────────────────────
log_info "Creating Python virtual environment at ./${VENV_DIR}/ …"
python3 -m venv "${VENV_DIR}"
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

# Upgrade pip inside venv
pip install --upgrade pip wheel setuptools

# ── Python dependencies ───────────────────────────────────────────────────────
log_info "Installing Python dependencies from requirements.txt …"

# On Jetson, prefer ONNX Runtime GPU build from NVIDIA
if uname -m | grep -q "aarch64"; then
    log_info "Detected ARM64 (Jetson) — using Jetson-optimised packages."

    # Install OpenCV Python bindings (system-linked, avoids rebuild)
    pip install numpy>=1.24.0

    # Try to install Jetson-optimised onnxruntime-gpu
    ONNXRT_WHEEL="onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl"
    ONNXRT_URL="https://nvidia.box.com/shared/static/iizg3ggrtdkqawkmebbfixo7sce6j364.whl"
    log_warning "Attempting to download onnxruntime-gpu for Jetson …"
    curl -L -o "/tmp/${ONNXRT_WHEEL}" "${ONNXRT_URL}" && \
        pip install "/tmp/${ONNXRT_WHEEL}" || \
        log_warning "onnxruntime-gpu download failed — will use CPU version."

    # Install remaining requirements (skip onnxruntime if GPU version already installed)
    pip install mediapipe>=0.10.0 || log_warning "mediapipe install failed; try --extra-index-url"
else
    log_info "Detected x86_64 (Development machine) — standard install."
fi

pip install -r requirements.txt || log_warning "Some packages may have failed; check output above."

# ── Directory structure ───────────────────────────────────────────────────────
log_info "Creating project directories …"
mkdir -p "${MODELS_DIR}"
mkdir -p "${LOGS_DIR}"
mkdir -p "${DATA_DIR}"

# ── DroidCam check ────────────────────────────────────────────────────────────
log_info "Checking DroidCam availability …"
if command -v adb &>/dev/null; then
    log_info "ADB found — DroidCam USB mode available."
else
    log_warning "ADB not found. DroidCam USB mode requires: sudo apt install adb"
fi

# ── Camera connectivity test ──────────────────────────────────────────────────
log_info "Testing camera stream connectivity …"
python3 - <<'EOF'
import sys, subprocess
try:
    import cv2
    # Quick test — open camera at index 0 or override via env
    source = __import__('os').environ.get('CAMERA_SOURCE', '0')
    try:
        source = int(source)
    except ValueError:
        pass
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        ret, frame = cap.read()
        print(f"Camera OK — frame shape: {frame.shape if ret else 'None'}")
        cap.release()
    else:
        print("WARNING: Camera not accessible with current source.")
except ImportError:
    print("WARNING: opencv-python not importable yet.")
EOF

# ── Verify MediaPipe Tasks API ────────────────────────────────────────────────
log_info "Downloading MediaPipe Tasks API model …"
curl -sL -o "${MODELS_DIR}/pose_landmarker_lite.task" "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
log_info "Verifying MediaPipe Tasks API …"
python3 - <<'EOF'
try:
    from mediapipe.tasks import python as mptasks
    print("MediaPipe Tasks API: OK")
except Exception as e:
    print(f"MediaPipe warning: {e}")
EOF

# ── Print summary ─────────────────────────────────────────────────────────────
log_info "========================================================"
log_info "  Setup complete!"
log_info "========================================================"
echo ""
echo "  Next steps:"
echo ""
echo "  1. Install DroidCam on your Android phone"
echo "     → https://www.dev47apps.com/"
echo ""
echo "  2. Edit config.yaml and set your phone's IP:"
echo "     camera:"
echo "       mode: wifi_http"
echo "       phone_ip: \"192.168.x.x\"   ← change this"
echo ""
echo "  3. Activate venv and run:"
echo "     source venv/bin/activate"
echo "     cd src && python main.py"
echo ""
echo "  4. To test without a phone (use webcam):"
echo "     python src/main.py --source 0"
echo ""
echo "  5. To test on a video file:"
echo "     python src/main.py --source /path/to/video.mp4"
echo ""
echo "  6. To run headless (no display):"
echo "     python src/main.py --no-display"
echo ""

# ============================================================
# Windows Setup Script for Pre-Fall Detection System
# Run in PowerShell (as regular user, no admin needed)
# Usage: .\setup.ps1
# ============================================================

param(
    [string]$PythonCmd = "python"
)

$ErrorActionPreference = "Stop"

function Write-Info    { param($msg) Write-Host "[INFO]  $msg" -ForegroundColor Green }
function Write-Warn    { param($msg) Write-Host "[WARN]  $msg" -ForegroundColor Yellow }
function Write-Fail    { param($msg) Write-Host "[ERROR] $msg" -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Pre-Fall Detection System -- Windows Setup    " -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

# ── Check Python ──────────────────────────────────────────────────────────────
Write-Info "Checking Python version ..."
try {
    $pyver = & $PythonCmd --version 2>&1
    Write-Info "Found: $pyver"
} catch {
    Write-Fail "Python not found. Install Python 3.8+ from https://python.org"
}

# ── Create virtual environment ────────────────────────────────────────────────
$VenvDir = "venv"
if (Test-Path "$VenvDir\Scripts\python.exe") {
    Write-Info "Virtual environment already exists at .\$VenvDir\"
} else {
    Write-Info "Creating Python virtual environment ..."
    & $PythonCmd -m venv $VenvDir
    Write-Info "Virtual environment created."
}

# ── Activate venv ─────────────────────────────────────────────────────────────
$VenvPython = ".\$VenvDir\Scripts\python.exe"
$VenvPip    = ".\$VenvDir\Scripts\pip.exe"

Write-Info "Upgrading pip ..."
& $VenvPython -m pip install --upgrade pip wheel setuptools --quiet

# ── Install dependencies ──────────────────────────────────────────────────────
Write-Info "Installing Python dependencies (this may take 2-5 minutes) ..."
& $VenvPip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Warn "Some packages may have failed. Check the output above."
} else {
    Write-Info "All dependencies installed successfully."
}

# ── Create project directories ────────────────────────────────────────────────
Write-Info "Creating project directories ..."
@("models", "logs", "data\training_sequences") | ForEach-Object {
    if (-not (Test-Path $_)) {
        New-Item -ItemType Directory -Path $_ -Force | Out-Null
        Write-Info "Created: $_"
    }
}

# ── Verify key packages ───────────────────────────────────────────────────────
Write-Info "Verifying installed packages ..."

$checks = @(
    @{ module = "cv2";       name = "OpenCV"    },
    @{ module = "mediapipe"; name = "MediaPipe" },
    @{ module = "numpy";     name = "NumPy"     },
    @{ module = "yaml";      name = "PyYAML"    },
    @{ module = "sklearn";   name = "scikit-learn" }
)

foreach ($check in $checks) {
    $result = & $VenvPython -c "import $($check.module); print('OK')" 2>&1
    if ($result -eq "OK") {
        Write-Host "  [OK] $($check.name)" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $($check.name) -- $result" -ForegroundColor Yellow
    }
}

# ── Test webcam (optional) ────────────────────────────────────────────────────
Write-Info "Testing local webcam (camera index 0) ..."
$camTest = & $VenvPython -c @"
import cv2
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW = faster on Windows
if cap.isOpened():
    ret, frame = cap.read()
    print('OK' if ret else 'OPEN_BUT_NO_FRAME')
    cap.release()
else:
    print('NOT_FOUND')
"@

switch ($camTest) {
    "OK"               { Write-Info "Webcam found and working (index 0)." }
    "OPEN_BUT_NO_FRAME"{ Write-Warn "Webcam opened but could not read frame." }
    "NOT_FOUND"        { Write-Warn "No webcam at index 0. Use DroidCam WiFi mode." }
}

# ── Done ──────────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  Setup complete! Next steps:"                    -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  1. Open DroidCam on your Android phone"
Write-Host "     Note the IP shown in the app (e.g. 192.168.1.5)"
Write-Host ""
Write-Host "  2. Edit config.yaml:"
Write-Host "     camera:"
Write-Host "       mode: 'wifi_http'"
Write-Host "       phone_ip: '192.168.1.5'   <- your phone IP"
Write-Host ""
Write-Host "  3. Run the system:"
Write-Host "     .\venv\Scripts\python.exe src\main.py"
Write-Host ""
Write-Host "  4. Test with your PC webcam instead of phone:"
Write-Host "     .\venv\Scripts\python.exe src\main.py --source 0"
Write-Host ""
Write-Host "  5. Test with a video file:"
Write-Host "     .\venv\Scripts\python.exe src\main.py --source C:\path\to\video.mp4"
Write-Host ""
Write-Host "  6. Run all unit tests:"
Write-Host "     .\venv\Scripts\python.exe -m pytest tests\ -v"
Write-Host ""

# Pre-Fall Detection System

> Real-time pre-fall risk detection running entirely on **NVIDIA Jetson Nano Orin** using an **Android DroidCam** as the IP camera source.

---

## Features

- 📷 **DroidCam integration** — WiFi (HTTP/RTSP) and USB camera modes
- 🦴 **MediaPipe BlazePose** — 33-keypoint skeleton at 20–30 FPS
- 📐 **7 biomechanical features** — trunk angle, CoM/BoS ratio, lateral velocity, stability score, knee flexion
- 🧠 **Rule-based classifier** (Day 1) + **ONNX ML classifier** (after data collection)
- 🚨 **Multi-channel alerts** — console, GPIO (LED/buzzer), optional Telegram bot
- 📊 **Session logging** — CSV + SQLite for post-session analysis
- 🖥️ **Live HUD** — skeleton overlay, risk gauge, feature panel, FPS counter

---

## Hardware Requirements

| Component | Specification |
|---|---|
| **Edge Device** | NVIDIA Jetson Nano Orin |
| **OS** | JetPack 5.1.x (Ubuntu 20.04) |
| **Camera** | Android phone with DroidCam app |
| **Storage** | ≥ 15 GB free (project uses ~3 GB) |
| **RAM** | 4–8 GB (Jetson Nano Orin has 8 GB) |
| **Network** | Same WiFi as Android phone |

---

## Quick Start

### 1. Install DroidCam on Android

Download from [dev47apps.com](https://www.dev47apps.com/) or the Play Store.

### 2. Setup the Jetson environment

```bash
git clone <your-repo> prefall_detection
cd prefall_detection
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

### 3. Configure your phone IP

Edit `config.yaml`:

```yaml
camera:
  mode: "wifi_http"
  phone_ip: "192.168.1.100"   # ← Your phone's IP (check DroidCam app)
```

### 4. Run the system

```bash
# Full pipeline with display
cd src && python main.py

# Headless mode (SSH / no monitor)
python main.py --no-display

# Test with a local video file
python main.py --source /path/to/video.mp4

# Save annotated output
python main.py --save-output output.mp4
```

---

## Project Structure

```
prefall_detection/
├── config.yaml                 # All tunable parameters
├── requirements.txt
├── setup.sh                    # Jetson environment setup
│
├── src/
│   ├── main.py                 # Pipeline orchestrator
│   ├── camera.py               # DroidCam stream (thread-safe)
│   ├── pose_estimator.py       # MediaPipe / YOLOv8 pose
│   ├── feature_extractor.py    # 7 biomechanical features
│   ├── classifier.py           # Rule-based + ONNX ML classifier
│   ├── alert_manager.py        # Console / GPIO / Telegram alerts
│   ├── display.py              # HUD overlay renderer
│   └── logger.py               # CSV + SQLite session logger
│
├── tools/
│   └── train_classifier.py     # ML training + ONNX export script
│
├── models/                     # Place .onnx / .engine files here
├── logs/                       # Auto-generated session logs
├── data/
│   └── training_sequences/     # Labeled CSV data for ML training
│
└── tests/
    ├── test_feature_extractor.py
    └── test_classifier.py
```

---

## Configuration

Key parameters in `config.yaml`:

| Section | Key | Default | Description |
|---|---|---|---|
| `camera` | `phone_ip` | `192.168.1.100` | DroidCam phone IP |
| `camera` | `mode` | `wifi_http` | `wifi_http` / `wifi_rtsp` / `usb` |
| `pose` | `backend` | `mediapipe` | `mediapipe` or `yolov8` |
| `thresholds` | `trunk_lean_angle_danger_deg` | `25.0` | Danger threshold in degrees |
| `thresholds` | `com_bos_ratio_danger` | `0.80` | CoM/BoS danger threshold |
| `classifier` | `mode` | `rule_based` | `rule_based` / `ml_onnx` / `hybrid` |
| `alerts` | `gpio_enabled` | `false` | Enable GPIO buzzer/LED |
| `alerts` | `telegram_enabled` | `false` | Enable Telegram bot |

---

## Pre-Fall Features Explained

| Feature | Description | Warning | Danger |
|---|---|---|---|
| **Trunk Lean Angle** | Forward/lateral torso tilt | > 15° | > 25° |
| **CoM/BoS Ratio** | Centre of Mass vs Base of Support | > 0.6 | > 0.8 |
| **Lateral CoM Velocity** | Speed of sideways CoM movement | > 0.20 m/s | > 0.35 m/s |
| **Stability Score** | Rolling postural variability | > 0.55 | > 0.75 |
| **Knee Flexion** | Knee joint angle (monitoring only) | — | — |

---

## Running Tests

```bash
source venv/bin/activate
pytest tests/ -v --tb=short
```

Expected output:
```
tests/test_feature_extractor.py::TestAngleHelpers::test_angle_perpendicular_vectors PASSED
tests/test_feature_extractor.py::TestFeatureExtractor::test_valid_when_upright_pose PASSED
tests/test_classifier.py::TestRuleBasedClassifier::test_danger_features_return_danger PASSED
...
```

---

## Training the ML Classifier

After collecting ~30 minutes of labeled session data:

```bash
# Label risk_level column in CSV logs: SAFE / WARNING / DANGER
# Then run:

python tools/train_classifier.py \
    --data-dir logs/ \
    --output models/fall_risk_classifier.onnx \
    --model xgboost

# Update config.yaml to use the ML model:
# classifier:
#   mode: "ml_onnx"
#   ml_model_path: "models/fall_risk_classifier.onnx"
```

---

## Alert Configuration

### GPIO (Jetson Nano Orin hardware)

Enable in `config.yaml`:
```yaml
alerts:
  gpio_enabled: true
  gpio_led_green: 12
  gpio_led_yellow: 16
  gpio_led_red: 18
  gpio_buzzer: 22
```

### Telegram Bot

1. Create a bot with [@BotFather](https://t.me/botfather)
2. Get your chat ID with [@userinfobot](https://t.me/userinfobot)
3. Update `config.yaml`:

```yaml
alerts:
  telegram_enabled: true
  telegram_bot_token: "YOUR_BOT_TOKEN"
  telegram_chat_id: "YOUR_CHAT_ID"
```

---

## Controls (with display window open)

| Key | Action |
|---|---|
| `q` | Quit the system |
| `r` | Reset feature history buffers |
| `Ctrl+C` | Graceful shutdown |

---

## Storage Budget

| Component | Size |
|---|---|
| JetPack OS | ~8 GB (pre-installed) |
| Python + dependencies | ~2 GB |
| MediaPipe models | ~50 MB |
| ONNX classifier | ~5 MB |
| Session logs (30 min) | ~30 MB |
| **Total project** | **~10.1 GB ✅** |

---

## License

MIT License — Use freely for research and educational purposes.

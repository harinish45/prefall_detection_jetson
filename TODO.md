# ✅ Autonomous Implementation Checklist (Vibe Coding Guide)

This checklist is structured for AI coding agents (Antigravity, Cursor, Claude Code, Copilot). Pick the first unchecked item `[ ]`, implement, test, and mark as `[x]`.

---

## 🎯 Phase 1: TensorRT Pose Optimization
- [ ] `src/tensorrt_engine.py`: Implement TensorRT execution wrapper for YOLOv8-Pose
  - [ ] Support FP16 serialized `.engine` loading
  - [ ] CUDA stream asynchronous memory copy (pinned memory)
  - [ ] Benchmark: Verify latency < 25ms on Jetson Orin

## 🎯 Phase 2: Temporal Biomechanical Analysis
- [ ] `src/temporal_classifier.py`: Add sliding window temporal LSTM/TCN model
  - [ ] Buffer last 30 frames of keypoint coordinates
  - [ ] Predict probability of fall within next 400ms

## 🎯 Phase 3: Hardware Actuator Integrations
- [ ] `src/actuators/gpio_controller.py`: Implement low-latency GPIO pulse trigger
  - [ ] Trigger high-speed relay/airbag solenoid within 10ms of DANGER classification

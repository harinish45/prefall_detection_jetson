# 📋 Product Requirements Document (PRD)
## Project: Real-Time Pre-Fall Detection System (NVIDIA Jetson Edge Edition)
**Version:** 1.3.0-PROD  
**Hardware Target:** NVIDIA Jetson Nano / Orin (JetPack 5.1.x)  
**Author:** Harinish S V ([@harinish45](https://github.com/harinish45))

---

## 1. Problem Statement
Elderly falls cause severe injuries and fatalities worldwide. Post-fall detection only sounds alarms after injury has occurred. A pre-fall detection system analyzes continuous biomechanical postural stability at high frequency (>= 25 FPS) on local embedded edge hardware to predict impending falls 200–600ms before ground impact, triggering preventive actuators (inflatable hip airbags, acoustic alerts).

## 2. Core Technical Specifications
* **Keypoint Extraction:** 33 full-body anatomical joints via MediaPipe BlazePose / YOLOv8-Pose.
* **Biomechanical Metric Calculations:**
  - Trunk lean angle (degrees from vertical gravity vector)
  - Center of Mass (CoM) to Base of Support (BoS) dynamic distance ratio
  - Lateral CoM velocity and instantaneous jerk
* **Inference Latency Budget:** <= 33ms per frame on Jetson Orin with TensorRT FP16 quantization.

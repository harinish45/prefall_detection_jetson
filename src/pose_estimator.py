"""
pose_estimator.py — Human Pose Estimation Module
=================================================
Detects 33-keypoint (MediaPipe PoseLandmarker Tasks API) skeleton
from a single BGR frame. Returns normalised keypoint data for downstream
feature extraction.

Compatible with mediapipe >= 0.10.x (Tasks API).

Keypoint indices (BlazePose / MediaPipe standard — same as before):
    Nose=0, L_Shoulder=11, R_Shoulder=12,
    L_Hip=23, R_Hip=24, L_Knee=25, R_Knee=26,
    L_Ankle=27, R_Ankle=28

Author: Pre-Fall Detection System
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Keypoint:
    """A single body landmark with normalised coordinates and confidence."""
    x: float          # Normalised [0, 1]
    y: float          # Normalised [0, 1]
    z: float          # Depth (relative)
    visibility: float # Confidence score [0, 1]

    def to_pixel(self, width: int, height: int) -> Tuple[int, int]:
        """Convert normalised coords to pixel (col, row)."""
        return int(self.x * width), int(self.y * height)

    @property
    def is_visible(self) -> bool:
        return self.visibility >= 0.5


@dataclass
class PoseResult:
    """All keypoints from a single frame inference."""
    keypoints: List[Keypoint] = field(default_factory=list)
    detected: bool = False

    def get(self, index: int) -> Optional[Keypoint]:
        if 0 <= index < len(self.keypoints):
            return self.keypoints[index]
        return None


# ── Keypoint Index Constants (BlazePose 33-point) ───────────────────────────

class KP:
    NOSE = 0
    LEFT_EYE = 2
    RIGHT_EYE = 5
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT = 31
    RIGHT_FOOT = 32


# ── Skeleton Drawing Config ──────────────────────────────────────────────────

SKELETON_CONNECTIONS = [
    (KP.NOSE, KP.LEFT_SHOULDER),
    (KP.NOSE, KP.RIGHT_SHOULDER),
    (KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER),
    (KP.LEFT_SHOULDER, KP.LEFT_ELBOW),
    (KP.LEFT_ELBOW, KP.LEFT_WRIST),
    (KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW),
    (KP.RIGHT_ELBOW, KP.RIGHT_WRIST),
    (KP.LEFT_SHOULDER, KP.LEFT_HIP),
    (KP.RIGHT_SHOULDER, KP.RIGHT_HIP),
    (KP.LEFT_HIP, KP.RIGHT_HIP),
    (KP.LEFT_HIP, KP.LEFT_KNEE),
    (KP.LEFT_KNEE, KP.LEFT_ANKLE),
    (KP.RIGHT_HIP, KP.RIGHT_KNEE),
    (KP.RIGHT_KNEE, KP.RIGHT_ANKLE),
]

# Default model path (downloaded by setup.ps1 / setup.sh)
DEFAULT_MODEL_PATH = str(Path(__file__).parent.parent / "models" / "pose_landmarker_lite.task")


# ── Pose Estimator ────────────────────────────────────────────────────────────

class PoseEstimator:
    """
    Pose estimation using MediaPipe Tasks API (mediapipe >= 0.10).
    Supports PoseLandmarker (VIDEO mode for real-time streams).
    """

    def __init__(self, config: dict) -> None:
        self._config = config
        self._backend: str = config.get("backend", "mediapipe")
        self._landmarker = None
        self._frame_timestamp_ms: int = 0

    def load_model(self) -> None:
        """Initialise the pose estimation model."""
        if self._backend == "mediapipe":
            self._load_mediapipe_tasks()
        elif self._backend == "yolov8":
            self._load_yolov8()
        else:
            raise ValueError(f"Unknown pose backend: '{self._backend}'")

    # ── MediaPipe Tasks API ──────────────────────────────────────────

    def _load_mediapipe_tasks(self) -> None:
        """Load PoseLandmarker using the new MediaPipe Tasks API."""
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise ImportError("mediapipe >= 0.10 not installed.") from exc

        model_path = self._config.get(
            "mediapipe_model_path", DEFAULT_MODEL_PATH
        )
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}\n"
                "Run: Invoke-WebRequest -Uri 'https://storage.googleapis.com/"
                "mediapipe-models/pose_landmarker/pose_landmarker_lite/"
                "float16/latest/pose_landmarker_lite.task' "
                "-OutFile models\\pose_landmarker_lite.task"
            )

        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self._config.get(
                "mediapipe_min_detection_confidence", 0.5
            ),
            min_pose_presence_confidence=self._config.get(
                "mediapipe_min_tracking_confidence", 0.5
            ),
            min_tracking_confidence=self._config.get(
                "mediapipe_min_tracking_confidence", 0.5
            ),
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        logger.info("MediaPipe PoseLandmarker (Tasks API) loaded: %s", model_path)

    def _detect_mediapipe_tasks(self, frame: np.ndarray) -> PoseResult:
        """Run inference using the Tasks API PoseLandmarker."""
        import mediapipe as mp

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires monotonically increasing timestamps in ms
        self._frame_timestamp_ms += 33  # ~30 FPS cadence

        result = self._landmarker.detect_for_video(
            mp_image, self._frame_timestamp_ms
        )

        if not result.pose_landmarks:
            return PoseResult(detected=False)

        # Use first detected pose (num_poses=1)
        landmarks = result.pose_landmarks[0]
        keypoints: List[Keypoint] = []

        # Also get world landmarks for visibility scores
        world_lms = result.pose_world_landmarks[0] if result.pose_world_landmarks else None

        for i, lm in enumerate(landmarks):
            # Tasks API `NormalizedLandmark` has `visibility` and `presence` attributes natively
            vis = float(getattr(lm, 'visibility', 1.0))
            keypoints.append(Keypoint(
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=vis,
            ))

        return PoseResult(keypoints=keypoints, detected=True)

    # ── YOLOv8 Backend ───────────────────────────────────────────────

    def _load_yolov8(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise ImportError("onnxruntime not installed.") from exc

        model_path = self._config.get("yolov8_model_path", "models/yolov8n-pose.onnx")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._ort_session = ort.InferenceSession(model_path, providers=providers)
        self._yolo_input_size = tuple(self._config.get("input_size", [640, 480]))
        logger.info("YOLOv8-pose ONNX loaded: %s", model_path)

    def _preprocess_yolo(self, frame: np.ndarray) -> np.ndarray:
        w, h = self._yolo_input_size
        resized = cv2.resize(frame, (w, h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        return np.expand_dims(blob, axis=0)

    def _detect_yolov8(self, frame: np.ndarray) -> PoseResult:
        h_orig, w_orig = frame.shape[:2]
        blob = self._preprocess_yolo(frame)
        input_name = self._ort_session.get_inputs()[0].name
        outputs = self._ort_session.run(None, {input_name: blob})
        preds = outputs[0][0]
        if len(preds) == 0:
            return PoseResult(detected=False)
        best_idx = int(np.argmax(preds[:, 4]))
        best = preds[best_idx]
        if best[4] < 0.3:
            return PoseResult(detected=False)
        kp_data = best[5:].reshape(17, 3)
        w_in, h_in = self._yolo_input_size
        keypoints: List[Keypoint] = []
        for kp in kp_data:
            keypoints.append(Keypoint(
                x=(kp[0] * (w_orig / w_in)) / w_orig,
                y=(kp[1] * (h_orig / h_in)) / h_orig,
                z=0.0,
                visibility=float(kp[2]),
            ))
        return PoseResult(keypoints=keypoints, detected=True)

    # ── Public Interface ─────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> PoseResult:
        """Run pose estimation on a BGR frame."""
        if self._backend == "mediapipe":
            if self._landmarker is None:
                raise RuntimeError("Call load_model() before detect().")
            return self._detect_mediapipe_tasks(frame)
        elif self._backend == "yolov8":
            return self._detect_yolov8(frame)
        else:
            raise ValueError(f"Unknown backend: {self._backend}")

    def draw_skeleton(
        self,
        frame: np.ndarray,
        pose: PoseResult,
        color: Tuple[int, int, int] = (0, 200, 0),
        line_thickness: int = 2,
    ) -> np.ndarray:
        """Draw skeleton overlay on frame."""
        if not pose.detected:
            return frame
        h, w = frame.shape[:2]
        for start_idx, end_idx in SKELETON_CONNECTIONS:
            kp_start = pose.get(start_idx)
            kp_end = pose.get(end_idx)
            if kp_start is None or kp_end is None:
                continue
            if not kp_start.is_visible or not kp_end.is_visible:
                continue
            pt1 = kp_start.to_pixel(w, h)
            pt2 = kp_end.to_pixel(w, h)
            cv2.line(frame, pt1, pt2, color, line_thickness, cv2.LINE_AA)
        for kp in pose.keypoints:
            if kp.is_visible:
                px, py = kp.to_pixel(w, h)
                cv2.circle(frame, (px, py), 4, color, -1, cv2.LINE_AA)
        return frame

    def release(self) -> None:
        """Release model resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            logger.info("PoseLandmarker released.")

    def __enter__(self) -> "PoseEstimator":
        self.load_model()
        return self

    def __exit__(self, *_) -> None:
        self.release()

"""
feature_extractor.py — Biomechanical Pre-Fall Feature Engineering
=================================================================
Extracts 7 biomechanical risk indicators from a sliding window of pose
keypoints. All features are computed in real-time from 2D keypoint
coordinates normalised to [0, 1].

Features computed:
  1. trunk_lean_angle    — forward/lateral tilt of the torso
  2. com_x, com_y        — Centre of Mass horizontal position
  3. bos_width           — Base of Support width (ankle separation)
  4. com_bos_ratio       — CoM lateral displacement / BoS width
  5. lateral_com_velocity — Lateral speed of CoM (pixels/frame → m/s)
  6. stability_score     — Rolling std-dev of trunk angle (postural variability)
  7. knee_flexion_left   — Left knee bending angle
  8. knee_flexion_right  — Right knee bending angle

Author: Pre-Fall Detection System
"""

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

from pose_estimator import KP, PoseResult

logger = logging.getLogger(__name__)


# ── Feature Vector Dataclass ─────────────────────────────────────────────────

@dataclass
class FeatureVector:
    """One snapshot of all computed biomechanical features."""
    trunk_lean_angle: float = 0.0       # degrees from vertical
    com_x: float = 0.0                  # normalised [0,1]
    com_y: float = 0.0                  # normalised [0,1]
    bos_width: float = 0.0              # normalised ankle separation
    com_bos_ratio: float = 0.0          # lateral COM / BOS
    lateral_com_velocity: float = 0.0   # m/s (approximated)
    stability_score: float = 0.0        # rolling variability [0,1]
    knee_flexion_left: float = 0.0      # degrees
    knee_flexion_right: float = 0.0     # degrees
    valid: bool = False                 # True if all critical KPs visible

    def to_numpy(self) -> np.ndarray:
        """Return feature vector as flat numpy array for ML model input."""
        return np.array([
            self.trunk_lean_angle,
            self.com_x,
            self.com_y,
            self.bos_width,
            self.com_bos_ratio,
            self.lateral_com_velocity,
            self.stability_score,
            self.knee_flexion_left,
            self.knee_flexion_right,
        ], dtype=np.float32)

    @classmethod
    def feature_names(cls) -> list:
        """Return ordered list of feature names (for logging/display)."""
        return [
            "trunk_lean_angle",
            "com_x",
            "com_y",
            "bos_width",
            "com_bos_ratio",
            "lateral_com_velocity",
            "stability_score",
            "knee_flexion_left",
            "knee_flexion_right",
        ]


# ── Geometry Helpers ─────────────────────────────────────────────────────────

def _angle_between_vectors(
    v1: Tuple[float, float],
    v2: Tuple[float, float],
) -> float:
    """
    Compute the angle in degrees between two 2D vectors.
    Returns 0.0 if either vector is degenerate.
    """
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 < 1e-9 or mag2 < 1e-9:
        return 0.0
    cos_theta = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_theta))


def _midpoint(
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Tuple[float, float]:
    """Return midpoint of two (x, y) coordinate pairs."""
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _joint_angle(
    p_proximal: Tuple[float, float],
    p_joint: Tuple[float, float],
    p_distal: Tuple[float, float],
) -> float:
    """
    Compute the angle at p_joint formed by the proximal → joint → distal
    segment (e.g., hip → knee → ankle for knee flexion).
    Returns degrees in [0, 180].
    """
    v1 = (p_proximal[0] - p_joint[0], p_proximal[1] - p_joint[1])
    v2 = (p_distal[0] - p_joint[0], p_distal[1] - p_joint[1])
    return _angle_between_vectors(v1, v2)


# ── Feature Extractor ────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Maintains a sliding window of PoseResult frames and produces a
    FeatureVector on each update call.
    """

    def __init__(self, config: dict) -> None:
        window_size: int = config.get("window_size", 30)
        self._pixel_to_meter: float = config.get("pixel_to_meter", 0.0026)

        # Circular buffer of recent pose results
        self._history: Deque[PoseResult] = deque(maxlen=window_size)
        # Circular buffer of recent CoM X positions for velocity computation
        self._com_x_history: Deque[float] = deque(maxlen=window_size)
        # Circular buffer of trunk angles for stability computation
        self._trunk_angle_history: Deque[float] = deque(maxlen=window_size)

    # ── Safe Keypoint Access ─────────────────────────────────────────

    @staticmethod
    def _kp_xy(pose: PoseResult, index: int) -> Optional[Tuple[float, float]]:
        """
        Return (x, y) of a keypoint if it is visible, else None.
        """
        kp = pose.get(index)
        if kp is not None and kp.is_visible:
            return (kp.x, kp.y)
        return None

    # ── Individual Feature Computations ─────────────────────────────

    def _compute_trunk_angle(self, pose: PoseResult) -> Optional[float]:
        """
        Trunk lean angle: angle between (shoulder midpoint → hip midpoint)
        vector and the upward vertical reference [0, -1].
        Result in degrees; positive = leaning forward/sideways.
        """
        l_sh = self._kp_xy(pose, KP.LEFT_SHOULDER)
        r_sh = self._kp_xy(pose, KP.RIGHT_SHOULDER)
        l_hip = self._kp_xy(pose, KP.LEFT_HIP)
        r_hip = self._kp_xy(pose, KP.RIGHT_HIP)

        if any(v is None for v in [l_sh, r_sh, l_hip, r_hip]):
            return None

        shoulder_mid = _midpoint(l_sh, r_sh)     # type: ignore
        hip_mid = _midpoint(l_hip, r_hip)         # type: ignore

        trunk_vec = (
            shoulder_mid[0] - hip_mid[0],
            shoulder_mid[1] - hip_mid[1],
        )
        vertical_up = (0.0, -1.0)  # In image space, up = negative Y
        return _angle_between_vectors(trunk_vec, vertical_up)

    def _compute_com(
        self, pose: PoseResult
    ) -> Optional[Tuple[float, float]]:
        """
        Approximate Centre of Mass as weighted average of hip and shoulder
        midpoints. Hips contribute more mass (60%), shoulders less (40%).
        Returns (x, y) normalised.
        """
        l_sh = self._kp_xy(pose, KP.LEFT_SHOULDER)
        r_sh = self._kp_xy(pose, KP.RIGHT_SHOULDER)
        l_hip = self._kp_xy(pose, KP.LEFT_HIP)
        r_hip = self._kp_xy(pose, KP.RIGHT_HIP)

        if any(v is None for v in [l_sh, r_sh, l_hip, r_hip]):
            return None

        shoulder_mid = _midpoint(l_sh, r_sh)     # type: ignore
        hip_mid = _midpoint(l_hip, r_hip)         # type: ignore

        com_x = 0.4 * shoulder_mid[0] + 0.6 * hip_mid[0]
        com_y = 0.4 * shoulder_mid[1] + 0.6 * hip_mid[1]
        return (com_x, com_y)

    def _compute_bos_width(self, pose: PoseResult) -> Optional[float]:
        """
        Base of Support width: horizontal distance between left and right
        ankle keypoints (normalised).
        """
        l_ankle = self._kp_xy(pose, KP.LEFT_ANKLE)
        r_ankle = self._kp_xy(pose, KP.RIGHT_ANKLE)

        if l_ankle is None or r_ankle is None:
            return None

        return abs(l_ankle[0] - r_ankle[0])

    def _compute_com_bos_ratio(
        self, com_x: float, bos_width: float, pose: PoseResult
    ) -> float:
        """
        Lateral displacement of CoM from the centre of the Base of Support,
        normalised by BoS width. Values near 1.0 indicate CoM is at the
        edge of support — high fall risk.
        """
        l_ankle = self._kp_xy(pose, KP.LEFT_ANKLE)
        r_ankle = self._kp_xy(pose, KP.RIGHT_ANKLE)

        if l_ankle is None or r_ankle is None or bos_width < 1e-6:
            return 0.0

        bos_center_x = (l_ankle[0] + r_ankle[0]) / 2.0
        lateral_displacement = abs(com_x - bos_center_x)
        return min(1.0, lateral_displacement / (bos_width / 2.0 + 1e-9))

    def _compute_knee_flexion(
        self, pose: PoseResult, side: str
    ) -> Optional[float]:
        """
        Compute knee flexion angle for the given side ('left' or 'right').
        Uses hip → knee → ankle angle.
        """
        if side == "left":
            hip_idx, knee_idx, ankle_idx = KP.LEFT_HIP, KP.LEFT_KNEE, KP.LEFT_ANKLE
        else:
            hip_idx, knee_idx, ankle_idx = KP.RIGHT_HIP, KP.RIGHT_KNEE, KP.RIGHT_ANKLE

        hip = self._kp_xy(pose, hip_idx)
        knee = self._kp_xy(pose, knee_idx)
        ankle = self._kp_xy(pose, ankle_idx)

        if any(v is None for v in [hip, knee, ankle]):
            return None

        return _joint_angle(hip, knee, ankle)   # type: ignore

    def _compute_lateral_velocity(self, com_x: float) -> float:
        """
        Estimate lateral velocity of CoM in m/s from frame-to-frame change.
        Assumes ~30 FPS; multiply normalised displacement by frame_width
        and pixel_to_meter conversion.
        """
        self._com_x_history.append(com_x)
        if len(self._com_x_history) < 2:
            return 0.0

        # Change in normalised x over last frame
        delta_norm = abs(self._com_x_history[-1] - self._com_x_history[-2])
        # Convert to approximate metres per second (30 FPS assumed)
        velocity_mps = delta_norm / self._pixel_to_meter * 30.0
        # Cap at sensible human max lateral speed
        return min(velocity_mps, 3.0)

    def _compute_stability_score(self, trunk_angle: float) -> float:
        """
        Postural stability score [0, 1] based on rolling standard deviation
        of trunk lean angle. Higher = more unstable.
        """
        self._trunk_angle_history.append(trunk_angle)
        if len(self._trunk_angle_history) < 3:
            return 0.0

        std_dev = float(np.std(list(self._trunk_angle_history)))
        # Normalise: std_dev of 0–15° maps to 0–1
        return min(1.0, std_dev / 15.0)

    # ── Public Interface ─────────────────────────────────────────────

    def update(self, pose: PoseResult) -> FeatureVector:
        """
        Update the sliding window with a new PoseResult and return a
        computed FeatureVector for the current frame.

        Args:
            pose: Latest PoseResult from PoseEstimator.detect().

        Returns:
            FeatureVector with all computed biomechanical features.
        """
        self._history.append(pose)

        if not pose.detected:
            # Return zeroed feature vector — no person detected
            return FeatureVector(valid=False)

        # ── Compute each feature ─────────────────────────────────────

        trunk_angle = self._compute_trunk_angle(pose)
        com = self._compute_com(pose)
        bos_width = self._compute_bos_width(pose)
        knee_l = self._compute_knee_flexion(pose, "left")
        knee_r = self._compute_knee_flexion(pose, "right")

        # We absolutely need the trunk (shoulders/hips) for basic fall detection
        if trunk_angle is None:
            return FeatureVector(valid=False)

        com_x, com_y = com if com is not None else (0.0, 0.0)
        bw = bos_width if bos_width is not None else 0.0
        com_bos_ratio = self._compute_com_bos_ratio(com_x, bw, pose) if bw > 0 else 0.0
        lateral_velocity = self._compute_lateral_velocity(com_x) if com is not None else 0.0
        stability_score = self._compute_stability_score(trunk_angle)

        return FeatureVector(
            trunk_lean_angle=trunk_angle,
            com_x=com_x,
            com_y=com_y,
            bos_width=bw,
            com_bos_ratio=com_bos_ratio,
            lateral_com_velocity=lateral_velocity,
            stability_score=stability_score,
            knee_flexion_left=knee_l if knee_l is not None else 180.0,
            knee_flexion_right=knee_r if knee_r is not None else 180.0,
            valid=True,
        )

    def reset(self) -> None:
        """Clear all history buffers."""
        self._history.clear()
        self._com_x_history.clear()
        self._trunk_angle_history.clear()
        logger.debug("FeatureExtractor history cleared.")

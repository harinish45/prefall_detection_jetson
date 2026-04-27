"""
test_feature_extractor.py — Unit Tests for FeatureExtractor
=============================================================
Tests all biomechanical feature computations using synthetic keypoint
data. No camera or pose model required.

Run with: pytest tests/ -v

Author: Pre-Fall Detection System
"""

import math
import sys
from pathlib import Path

import pytest

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from feature_extractor import FeatureExtractor, FeatureVector, _angle_between_vectors, _joint_angle
from pose_estimator import KP, Keypoint, PoseResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_keypoint(x: float, y: float, visibility: float = 1.0) -> Keypoint:
    """Create a visible Keypoint at given normalised coordinates."""
    return Keypoint(x=x, y=y, z=0.0, visibility=visibility)


def _make_upright_pose() -> PoseResult:
    """
    Create a PoseResult representing a perfectly upright standing posture.
    All major keypoints are placed in anatomically correct positions.
    """
    kps = [Keypoint(0, 0, 0, 0)] * 33  # Initialise 33 invisible keypoints

    def _set(idx, x, y):
        kps[idx] = _make_keypoint(x, y)

    # Head
    _set(KP.NOSE, 0.50, 0.10)
    # Shoulders (level)
    _set(KP.LEFT_SHOULDER, 0.40, 0.25)
    _set(KP.RIGHT_SHOULDER, 0.60, 0.25)
    # Hips (level, directly below shoulders)
    _set(KP.LEFT_HIP, 0.40, 0.55)
    _set(KP.RIGHT_HIP, 0.60, 0.55)
    # Knees
    _set(KP.LEFT_KNEE, 0.40, 0.73)
    _set(KP.RIGHT_KNEE, 0.60, 0.73)
    # Ankles (shoulder-width apart)
    _set(KP.LEFT_ANKLE, 0.40, 0.90)
    _set(KP.RIGHT_ANKLE, 0.60, 0.90)

    return PoseResult(keypoints=kps, detected=True)


def _make_leaning_pose(lean_amount: float = 0.10) -> PoseResult:
    """Create a pose leaning laterally by lean_amount in normalised units."""
    pose = _make_upright_pose()
    # Shift shoulders laterally while keeping hips in place
    pose.keypoints[KP.LEFT_SHOULDER].x += lean_amount
    pose.keypoints[KP.RIGHT_SHOULDER].x += lean_amount
    return pose


def _default_config() -> dict:
    return {
        "window_size": 10,
        "pixel_to_meter": 0.0026,
    }


# ── Helper Function Tests ─────────────────────────────────────────────────────

class TestAngleHelpers:
    """Tests for geometry helper functions."""

    def test_angle_perpendicular_vectors(self):
        """90° angle between (1,0) and (0,1)."""
        angle = _angle_between_vectors((1, 0), (0, 1))
        assert abs(angle - 90.0) < 0.01

    def test_angle_parallel_vectors(self):
        """0° angle between identical vectors."""
        angle = _angle_between_vectors((1, 0), (1, 0))
        assert abs(angle) < 0.01

    def test_angle_antiparallel_vectors(self):
        """180° angle between opposite vectors."""
        angle = _angle_between_vectors((1, 0), (-1, 0))
        assert abs(angle - 180.0) < 0.01

    def test_angle_degenerate_zero_vector(self):
        """Zero vector should return 0.0 without crashing."""
        angle = _angle_between_vectors((0, 0), (1, 0))
        assert angle == 0.0

    def test_joint_angle_straight_leg(self):
        """
        Straight leg: hip directly above knee directly above ankle.
        Should produce ~180° (fully extended).
        """
        hip = (0.5, 0.0)
        knee = (0.5, 0.5)
        ankle = (0.5, 1.0)
        angle = _joint_angle(hip, knee, ankle)
        assert abs(angle - 180.0) < 1.0

    def test_joint_angle_right_angle(self):
        """90° knee flex: hip to the side, knee at origin, ankle below."""
        hip = (1.0, 0.0)
        knee = (0.0, 0.0)
        ankle = (0.0, 1.0)
        angle = _joint_angle(hip, knee, ankle)
        assert abs(angle - 90.0) < 1.0


# ── FeatureVector Tests ───────────────────────────────────────────────────────

class TestFeatureVector:
    """Tests for FeatureVector data class."""

    def test_to_numpy_shape(self):
        """to_numpy() must return a 1D array of length 9."""
        fv = FeatureVector(valid=True)
        arr = fv.to_numpy()
        assert arr.shape == (9,)

    def test_to_numpy_dtype(self):
        """to_numpy() must return float32."""
        import numpy as np
        fv = FeatureVector(trunk_lean_angle=15.0, valid=True)
        assert fv.to_numpy().dtype == np.float32

    def test_feature_names_count(self):
        """feature_names() must return exactly 9 names."""
        assert len(FeatureVector.feature_names()) == 9


# ── FeatureExtractor Integration Tests ───────────────────────────────────────

class TestFeatureExtractor:
    """Integration tests for FeatureExtractor.update()."""

    def setup_method(self):
        self._extractor = FeatureExtractor(_default_config())

    def test_invalid_when_no_detection(self):
        """No person detected → FeatureVector.valid must be False."""
        pose = PoseResult(detected=False)
        fv = self._extractor.update(pose)
        assert not fv.valid

    def test_valid_when_upright_pose(self):
        """Upright pose with all keypoints visible → FeatureVector.valid True."""
        pose = _make_upright_pose()
        fv = self._extractor.update(pose)
        assert fv.valid

    def test_upright_trunk_angle_near_zero(self):
        """
        A perfectly upright posture should produce a small trunk lean angle
        (close to 0°, definitely below the warning threshold of 15°).
        """
        pose = _make_upright_pose()
        fv = self._extractor.update(pose)
        assert fv.valid
        assert fv.trunk_lean_angle < 15.0, (
            f"Expected trunk angle < 15°, got {fv.trunk_lean_angle:.2f}°"
        )

    def test_com_x_centred_for_upright_pose(self):
        """
        For a symmetric upright pose centred at x=0.5, CoM X should be
        approximately 0.5 (±0.05 tolerance).
        """
        pose = _make_upright_pose()
        fv = self._extractor.update(pose)
        assert abs(fv.com_x - 0.5) < 0.05, (
            f"Expected CoM X ≈ 0.5, got {fv.com_x:.4f}"
        )

    def test_bos_width_positive(self):
        """Base of Support width must always be non-negative."""
        pose = _make_upright_pose()
        fv = self._extractor.update(pose)
        assert fv.bos_width >= 0.0

    def test_com_bos_ratio_range(self):
        """CoM/BoS ratio must be in [0, 1]."""
        pose = _make_upright_pose()
        fv = self._extractor.update(pose)
        assert 0.0 <= fv.com_bos_ratio <= 1.0

    def test_stability_score_range(self):
        """Stability score must be in [0, 1]."""
        pose = _make_upright_pose()
        # Need multiple frames for rolling std-dev
        for _ in range(5):
            fv = self._extractor.update(pose)
        assert 0.0 <= fv.stability_score <= 1.0

    def test_lateral_velocity_increases_on_rapid_shift(self):
        """
        Simulating rapid lateral movement should produce a higher
        lateral velocity than a stationary pose.
        """
        stationary = _make_upright_pose()
        for _ in range(3):
            fv_static = self._extractor.update(stationary)

        self._extractor.reset()
        moving_poses = [_make_leaning_pose(i * 0.05) for i in range(5)]
        for p in moving_poses:
            fv_moving = self._extractor.update(p)

        assert fv_moving.lateral_com_velocity >= fv_static.lateral_com_velocity

    def test_knee_flexion_near_180_for_straight_leg(self):
        """
        For the upright pose with straight legs, knee flexion should
        be close to 180° (fully extended).
        """
        pose = _make_upright_pose()
        fv = self._extractor.update(pose)
        assert fv.knee_flexion_left > 150.0, (
            f"Expected knee L > 150°, got {fv.knee_flexion_left:.1f}°"
        )
        assert fv.knee_flexion_right > 150.0

    def test_reset_clears_history(self):
        """After reset(), lateral velocity and stability should reset to 0."""
        pose = _make_upright_pose()
        for _ in range(10):
            self._extractor.update(pose)
        self._extractor.reset()
        fv = self._extractor.update(pose)
        # After reset, only 1 data point → stability_score should be 0
        assert fv.stability_score == 0.0

    def test_invisible_keypoints_produce_invalid_vector(self):
        """
        If critical keypoints (hips/shoulders) are invisible, the output
        FeatureVector should be marked invalid.
        """
        pose = _make_upright_pose()
        # Make hips invisible
        pose.keypoints[KP.LEFT_HIP].visibility = 0.1
        pose.keypoints[KP.RIGHT_HIP].visibility = 0.1
        fv = self._extractor.update(pose)
        assert not fv.valid

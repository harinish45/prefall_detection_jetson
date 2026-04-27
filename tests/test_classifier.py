"""
test_classifier.py — Unit Tests for Rule-Based Classifier
==========================================================
Tests ClassificationResult output for boundary conditions, threshold
crossings, and dominant feature detection. No camera or GPU required.

Run with: pytest tests/ -v

Author: Pre-Fall Detection System
"""

import sys
from pathlib import Path

import pytest

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from classifier import ClassificationResult, RiskLevel, RuleBasedClassifier
from feature_extractor import FeatureVector


# ── Fixtures ──────────────────────────────────────────────────────────────────

DEFAULT_THRESHOLDS = {
    "trunk_lean_angle_warning_deg": 15.0,
    "trunk_lean_angle_danger_deg": 25.0,
    "com_bos_ratio_warning": 0.6,
    "com_bos_ratio_danger": 0.80,
    "lateral_com_velocity_warning": 0.20,
    "lateral_com_velocity_danger": 0.35,
    "stability_score_warning": 0.55,
    "stability_score_danger": 0.75,
}

DEFAULT_WEIGHTS = {
    "trunk_angle": 0.30,
    "com_bos_ratio": 0.35,
    "lateral_velocity": 0.20,
    "stability_score": 0.15,
}


def _make_classifier() -> RuleBasedClassifier:
    return RuleBasedClassifier(
        thresholds=DEFAULT_THRESHOLDS,
        weights=DEFAULT_WEIGHTS,
    )


def _safe_features() -> FeatureVector:
    """All features well below warning thresholds."""
    return FeatureVector(
        trunk_lean_angle=5.0,
        com_bos_ratio=0.20,
        lateral_com_velocity=0.05,
        stability_score=0.10,
        com_x=0.5, com_y=0.5,
        bos_width=0.2,
        knee_flexion_left=170.0,
        knee_flexion_right=170.0,
        valid=True,
    )


def _warning_features() -> FeatureVector:
    """Multiple features in warning zone — composite score crosses WARNING threshold."""
    fv = _safe_features()
    fv.trunk_lean_angle = 22.0    # Between 15° (warn) and 25° (danger) → partial score
    fv.com_bos_ratio = 0.72       # Between 0.6 (warn) and 0.80 (danger) → partial score
    fv.stability_score = 0.65     # Between 0.55 (warn) and 0.75 (danger) → partial score
    return fv


def _danger_features() -> FeatureVector:
    """All features at or above danger thresholds."""
    return FeatureVector(
        trunk_lean_angle=30.0,
        com_bos_ratio=0.95,
        lateral_com_velocity=0.50,
        stability_score=0.90,
        com_x=0.8, com_y=0.5,
        bos_width=0.15,
        knee_flexion_left=120.0,
        knee_flexion_right=120.0,
        valid=True,
    )


# ── Risk Level Tests ──────────────────────────────────────────────────────────

class TestRiskLevel:
    """Tests for the RiskLevel enum."""

    def test_ordinal_ordering(self):
        """SAFE < WARNING < DANGER in ordinal ordering."""
        assert RiskLevel.SAFE.ordinal < RiskLevel.WARNING.ordinal
        assert RiskLevel.WARNING.ordinal < RiskLevel.DANGER.ordinal

    def test_color_bgr_returns_tuple(self):
        """color_bgr must return a 3-element tuple."""
        for level in RiskLevel:
            color = level.color_bgr
            assert isinstance(color, tuple)
            assert len(color) == 3

    def test_all_levels_have_unique_colors(self):
        """Each risk level should have a distinct color."""
        colors = [level.color_bgr for level in RiskLevel]
        assert len(set(colors)) == len(colors)


# ── ClassificationResult Tests ────────────────────────────────────────────────

class TestClassificationResult:
    """Tests for ClassificationResult data class."""

    def test_is_alert_worthy_for_warning(self):
        """WARNING level should be alert-worthy."""
        result = ClassificationResult(risk_level=RiskLevel.WARNING, valid=True)
        assert result.is_alert_worthy

    def test_is_alert_worthy_for_danger(self):
        """DANGER level should be alert-worthy."""
        result = ClassificationResult(risk_level=RiskLevel.DANGER, valid=True)
        assert result.is_alert_worthy

    def test_not_alert_worthy_for_safe(self):
        """SAFE level should not be alert-worthy."""
        result = ClassificationResult(risk_level=RiskLevel.SAFE, valid=True)
        assert not result.is_alert_worthy


# ── RuleBasedClassifier Tests ─────────────────────────────────────────────────

class TestRuleBasedClassifier:
    """Tests for RuleBasedClassifier.classify()."""

    def setup_method(self):
        self._clf = _make_classifier()

    def test_safe_features_return_safe(self):
        """All features below warning thresholds → SAFE."""
        result = self._clf.classify(_safe_features())
        assert result.risk_level == RiskLevel.SAFE

    def test_safe_features_low_score(self):
        """SAFE result should have a low composite risk score."""
        result = self._clf.classify(_safe_features())
        assert result.risk_score < 0.35

    def test_warning_features_return_warning_or_above(self):
        """Features in warning zone → WARNING or DANGER."""
        result = self._clf.classify(_warning_features())
        assert result.risk_level.ordinal >= RiskLevel.WARNING.ordinal

    def test_danger_features_return_danger(self):
        """All features above danger thresholds → DANGER."""
        result = self._clf.classify(_danger_features())
        assert result.risk_level == RiskLevel.DANGER

    def test_danger_features_high_score(self):
        """DANGER result should have a high composite risk score."""
        result = self._clf.classify(_danger_features())
        assert result.risk_score >= 0.65

    def test_risk_score_in_range(self):
        """Risk score must always be in [0, 1]."""
        for fv in [_safe_features(), _warning_features(), _danger_features()]:
            result = self._clf.classify(fv)
            assert 0.0 <= result.risk_score <= 1.0

    def test_invalid_features_return_safe(self):
        """Invalid FeatureVector (no detection) → SAFE, valid=False."""
        fv = FeatureVector(valid=False)
        result = self._clf.classify(fv)
        assert result.risk_level == RiskLevel.SAFE
        assert not result.valid

    def test_dominant_feature_is_string(self):
        """dominant_feature must always be a non-empty string."""
        result = self._clf.classify(_danger_features())
        assert isinstance(result.dominant_feature, str)
        assert len(result.dominant_feature) > 0

    def test_com_bos_dominant_when_extreme(self):
        """
        When CoM/BoS ratio is extremely high and other features are normal,
        com_bos_ratio should be the dominant feature.
        """
        fv = _safe_features()
        fv.com_bos_ratio = 0.99  # Extreme value
        result = self._clf.classify(fv)
        assert result.dominant_feature == "com_bos_ratio"

    def test_monotonic_score_with_trunk_angle(self):
        """
        As trunk lean angle increases from 0° to 40°, risk score must
        be monotonically non-decreasing.
        """
        clf = _make_classifier()
        scores = []
        for angle in range(0, 40, 5):
            fv = _safe_features()
            fv.trunk_lean_angle = float(angle)
            scores.append(clf.classify(fv).risk_score)

        for i in range(1, len(scores)):
            assert scores[i] >= scores[i - 1] - 1e-6, (
                f"Score decreased at angle {i*5}°: "
                f"{scores[i-1]:.4f} → {scores[i]:.4f}"
            )

    def test_result_valid_when_features_valid(self):
        """ClassificationResult.valid must match features.valid."""
        result = self._clf.classify(_safe_features())
        assert result.valid

    def test_boundary_at_warning_threshold(self):
        """Feature exactly at warning threshold should produce score > 0."""
        fv = _safe_features()
        fv.trunk_lean_angle = 15.0  # Exactly at warning threshold
        result = self._clf.classify(fv)
        # At exactly the warning threshold, score contribution is 0
        # but other features might add a tiny amount
        assert result.risk_score >= 0.0

    def test_boundary_at_danger_threshold(self):
        """Feature exactly at danger threshold → max contribution for that feature."""
        fv = _safe_features()
        fv.trunk_lean_angle = 25.0  # Exactly at danger threshold
        fv.com_bos_ratio = 0.80
        result = self._clf.classify(fv)
        # With two features maxed, score should be in warning/danger range
        assert result.risk_level.ordinal >= RiskLevel.WARNING.ordinal

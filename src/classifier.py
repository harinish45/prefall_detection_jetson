"""
classifier.py — Fall Risk Classifier
=====================================
Classifies fall risk from a FeatureVector using either a rule-based
weighted scoring system or an ONNX ML model.

Risk levels:
    SAFE    — Normal movement, no risk indicators
    WARNING — One or more pre-fall indicators elevated
    DANGER  — Imminent fall risk; trigger alert

Author: Pre-Fall Detection System
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from feature_extractor import FeatureVector

logger = logging.getLogger(__name__)


# ── Risk Level Enum ──────────────────────────────────────────────────────────

class RiskLevel(Enum):
    """Ordered risk severity levels."""
    SAFE = "SAFE"
    WARNING = "WARNING"
    DANGER = "DANGER"

    @property
    def color_bgr(self) -> tuple:
        """Return BGR color tuple for display overlay."""
        mapping = {
            RiskLevel.SAFE: (0, 200, 0),
            RiskLevel.WARNING: (0, 165, 255),
            RiskLevel.DANGER: (0, 0, 220),
        }
        return mapping[self]

    @property
    def ordinal(self) -> int:
        """Numeric ordinal for comparison (SAFE=0, WARNING=1, DANGER=2)."""
        return {"SAFE": 0, "WARNING": 1, "DANGER": 2}[self.value]


# ── Classification Result ────────────────────────────────────────────────────

@dataclass
class ClassificationResult:
    """Output from the classifier for a single frame."""
    risk_level: RiskLevel = RiskLevel.SAFE
    risk_score: float = 0.0          # Continuous score in [0, 1]
    dominant_feature: str = "none"   # Which feature drove the risk score
    valid: bool = False              # False if features were not available

    @property
    def is_alert_worthy(self) -> bool:
        """True if risk level is WARNING or above."""
        return self.risk_level.ordinal >= RiskLevel.WARNING.ordinal


# ── Rule-Based Classifier ────────────────────────────────────────────────────

class RuleBasedClassifier:
    """
    Assigns a composite risk score using weighted threshold rules derived
    from biomechanical literature on pre-fall indicators.
    """

    def __init__(self, thresholds: dict, weights: dict) -> None:
        self._thresholds = thresholds
        self._weights = weights

    def _score_feature(
        self,
        value: float,
        warning_thresh: float,
        danger_thresh: float,
    ) -> float:
        """
        Map a single feature value to a 0–1 risk score using linear
        interpolation between warning and danger thresholds.
        """
        if value <= warning_thresh:
            return 0.0
        elif value >= danger_thresh:
            return 1.0
        else:
            span = danger_thresh - warning_thresh
            return (value - warning_thresh) / (span + 1e-9)

    def classify(self, features: FeatureVector) -> ClassificationResult:
        """
        Run rule-based classification on a FeatureVector.

        Args:
            features: Output from FeatureExtractor.update().

        Returns:
            ClassificationResult with risk_level and risk_score.
        """
        if not features.valid:
            return ClassificationResult(risk_level=RiskLevel.SAFE, valid=False)

        t = self._thresholds
        w = self._weights

        # ── Score each feature ────────────────────────────────────────

        score_trunk = self._score_feature(
            features.trunk_lean_angle,
            t.get("trunk_lean_angle_warning_deg", 15.0),
            t.get("trunk_lean_angle_danger_deg", 25.0),
        )
        score_com_bos = self._score_feature(
            features.com_bos_ratio,
            t.get("com_bos_ratio_warning", 0.6),
            t.get("com_bos_ratio_danger", 0.80),
        )
        score_velocity = self._score_feature(
            features.lateral_com_velocity,
            t.get("lateral_com_velocity_warning", 0.20),
            t.get("lateral_com_velocity_danger", 0.35),
        )
        score_stability = self._score_feature(
            features.stability_score,
            t.get("stability_score_warning", 0.55),
            t.get("stability_score_danger", 0.75),
        )

        # ── Weighted composite score ──────────────────────────────────

        composite = (
            w.get("trunk_angle", 0.30) * score_trunk
            + w.get("com_bos_ratio", 0.35) * score_com_bos
            + w.get("lateral_velocity", 0.20) * score_velocity
            + w.get("stability_score", 0.15) * score_stability
        )
        composite = min(1.0, max(0.0, composite))

        # ── Determine dominant feature ────────────────────────────────

        scores_map = {
            "trunk_angle": score_trunk * w.get("trunk_angle", 0.30),
            "com_bos_ratio": score_com_bos * w.get("com_bos_ratio", 0.35),
            "lateral_velocity": score_velocity * w.get("lateral_velocity", 0.20),
            "stability_score": score_stability * w.get("stability_score", 0.15),
        }
        dominant = max(scores_map, key=scores_map.get)  # type: ignore

        # ── Map score to risk level ───────────────────────────────────

        if composite >= 0.65:
            risk_level = RiskLevel.DANGER
        elif composite >= 0.35:
            risk_level = RiskLevel.WARNING
        else:
            risk_level = RiskLevel.SAFE

        return ClassificationResult(
            risk_level=risk_level,
            risk_score=round(composite, 4),
            dominant_feature=dominant,
            valid=True,
        )


# ── ONNX ML Classifier ───────────────────────────────────────────────────────

class OnnxClassifier:
    """
    Inference wrapper around a trained ONNX fall-risk classification model.
    Model input: 1D feature vector (9 features).
    Model output: probability array [P(safe), P(warning), P(danger)].
    """

    def __init__(self, model_path: str) -> None:
        self._model_path = model_path
        self._session = None

    def load(self) -> None:
        """Load the ONNX model into an inference session."""
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "onnxruntime not installed. Run: pip install onnxruntime"
            ) from exc

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(self._model_path, providers=providers)
        logger.info("ONNX classifier loaded from: %s", self._model_path)

    def classify(self, features: FeatureVector) -> ClassificationResult:
        """
        Run ML inference on a feature vector.

        Args:
            features: Computed FeatureVector.

        Returns:
            ClassificationResult with ML-predicted risk level.
        """
        if not features.valid:
            return ClassificationResult(risk_level=RiskLevel.SAFE, valid=False)
        if self._session is None:
            raise RuntimeError("Call load() before classify().")

        input_array = features.to_numpy().reshape(1, -1)
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: input_array})

        # Expected output shape: [1, 3] probabilities
        probabilities = outputs[0][0]
        class_index = int(np.argmax(probabilities))
        risk_score = float(probabilities[2])  # P(danger)

        risk_levels = [RiskLevel.SAFE, RiskLevel.WARNING, RiskLevel.DANGER]
        risk_level = risk_levels[min(class_index, 2)]

        return ClassificationResult(
            risk_level=risk_level,
            risk_score=round(risk_score, 4),
            dominant_feature="ml_model",
            valid=True,
        )


# ── Hybrid Classifier ────────────────────────────────────────────────────────

class HybridClassifier:
    """
    Combines rule-based and ML classifiers, taking the higher of the two
    risk levels. Ensures rule-based safety guarantees + ML accuracy.
    """

    def __init__(
        self,
        rule_classifier: RuleBasedClassifier,
        ml_classifier: OnnxClassifier,
    ) -> None:
        self._rule = rule_classifier
        self._ml = ml_classifier

    def classify(self, features: FeatureVector) -> ClassificationResult:
        rule_result = self._rule.classify(features)
        ml_result = self._ml.classify(features)

        # Take the more severe risk level
        if ml_result.risk_level.ordinal >= rule_result.risk_level.ordinal:
            combined = ml_result
        else:
            combined = rule_result

        # Average the risk scores
        avg_score = (rule_result.risk_score + ml_result.risk_score) / 2.0
        combined.risk_score = round(avg_score, 4)
        return combined


# ── Factory Function ─────────────────────────────────────────────────────────

def build_classifier(config: dict):
    """
    Build and return the appropriate classifier based on config.

    Args:
        config: Full classifier config dict from config.yaml.

    Returns:
        One of RuleBasedClassifier | OnnxClassifier | HybridClassifier.
    """
    mode: str = config.get("mode", "rule_based")
    thresholds: dict = config.get("thresholds", {})
    weights: dict = config.get("weights", {})
    model_path: str = config.get("ml_model_path", "")

    rule_clf = RuleBasedClassifier(thresholds=thresholds, weights=weights)

    if mode == "rule_based":
        logger.info("Using rule-based classifier.")
        return rule_clf

    elif mode == "ml_onnx":
        ml_clf = OnnxClassifier(model_path=model_path)
        ml_clf.load()
        logger.info("Using ONNX ML classifier.")
        return ml_clf

    elif mode == "hybrid":
        ml_clf = OnnxClassifier(model_path=model_path)
        ml_clf.load()
        logger.info("Using hybrid classifier.")
        return HybridClassifier(rule_clf, ml_clf)

    else:
        logger.warning(
            "Unknown classifier mode '%s' — falling back to rule_based.", mode
        )
        return rule_clf

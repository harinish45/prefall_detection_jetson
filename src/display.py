"""
display.py — Real-Time Overlay Renderer
========================================
Renders the live video frame with:
  - Skeleton overlay (drawn by PoseEstimator)
  - Risk gauge bar
  - Feature value panel
  - FPS counter
  - System resource indicators

Author: Pre-Fall Detection System
"""

import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from classifier import ClassificationResult, RiskLevel
from feature_extractor import FeatureVector


class DisplayRenderer:
    """Composites all HUD elements onto a BGR frame."""

    # ── Font constants ────────────────────────────────────────────────
    _FONT = cv2.FONT_HERSHEY_SIMPLEX
    _FONT_SM = 0.45
    _FONT_MD = 0.6
    _FONT_LG = 0.85
    _THICKNESS_SM = 1
    _THICKNESS_MD = 2

    # ── Layout ────────────────────────────────────────────────────────
    _PANEL_W = 240        # Right-side info panel width in pixels
    _GAUGE_H = 28         # Risk gauge bar height
    _MARGIN = 8           # General spacing

    def __init__(self, config: dict) -> None:
        self._config = config
        self._show_skeleton: bool = config.get("show_skeleton", True)
        self._show_gauge: bool = config.get("show_risk_gauge", True)
        self._show_features: bool = config.get("show_features", True)
        self._show_fps: bool = config.get("show_fps", True)
        self._fps_history: list = []
        self._last_frame_time: float = time.time()

    # ── FPS Calculation ───────────────────────────────────────────────

    def _update_fps(self) -> float:
        """Calculate smoothed FPS from last 30 frame times."""
        now = time.time()
        self._fps_history.append(now - self._last_frame_time)
        self._last_frame_time = now
        if len(self._fps_history) > 30:
            self._fps_history.pop(0)
        avg_delta = sum(self._fps_history) / len(self._fps_history)
        return 1.0 / avg_delta if avg_delta > 0 else 0.0

    # ── Drawing Primitives ────────────────────────────────────────────

    @staticmethod
    def _draw_filled_rect(
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        color: Tuple[int, int, int],
        alpha: float = 0.6,
    ) -> None:
        """Draw a semi-transparent filled rectangle."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    @staticmethod
    def _text(
        frame: np.ndarray,
        text: str,
        x: int, y: int,
        font_scale: float = 0.5,
        color: Tuple[int, int, int] = (255, 255, 255),
        thickness: int = 1,
    ) -> None:
        """Draw text with a dark drop shadow for legibility."""
        # Shadow
        cv2.putText(frame, text, (x + 1, y + 1), DisplayRenderer._FONT,
                    font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        # Text
        cv2.putText(frame, text, (x, y), DisplayRenderer._FONT,
                    font_scale, color, thickness, cv2.LINE_AA)

    # ── Risk Gauge ────────────────────────────────────────────────────

    def _draw_risk_gauge(
        self,
        frame: np.ndarray,
        result: ClassificationResult,
    ) -> None:
        """Draw a horizontal progress bar showing risk score [0,1]."""
        h, w = frame.shape[:2]
        bar_x1 = self._MARGIN
        bar_y1 = self._MARGIN
        bar_x2 = w - self._PANEL_W - self._MARGIN
        bar_y2 = bar_y1 + self._GAUGE_H

        bar_width = bar_x2 - bar_x1

        # Background
        self._draw_filled_rect(frame, bar_x1, bar_y1, bar_x2, bar_y2, (40, 40, 40))

        # Fill
        fill_width = int(bar_width * result.risk_score)
        color = result.risk_level.color_bgr
        if fill_width > 0:
            cv2.rectangle(frame, (bar_x1, bar_y1),
                          (bar_x1 + fill_width, bar_y2), color, -1)

        # Border
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2),
                      (200, 200, 200), 1)

        # Label
        label = f"RISK: {result.risk_level.value}  {result.risk_score:.0%}"
        self._text(frame, label, bar_x1 + 6, bar_y1 + 19,
                   self._FONT_MD, (255, 255, 255), self._THICKNESS_MD)

    # ── Feature Panel ─────────────────────────────────────────────────

    def _draw_feature_panel(
        self,
        frame: np.ndarray,
        features: FeatureVector,
    ) -> None:
        """Draw feature values in a right-side panel."""
        h, w = frame.shape[:2]
        px = w - self._PANEL_W
        py = 0

        self._draw_filled_rect(frame, px, py, w, h, (20, 20, 20), alpha=0.55)

        items = [
            ("Trunk Angle", f"{features.trunk_lean_angle:5.1f} deg"),
            ("CoM X",       f"{features.com_x:5.3f}"),
            ("CoM Y",       f"{features.com_y:5.3f}"),
            ("BoS Width",   f"{features.bos_width:5.3f}"),
            ("CoM/BoS",     f"{features.com_bos_ratio:5.3f}"),
            ("Lat Vel",     f"{features.lateral_com_velocity:5.3f} m/s"),
            ("Stability",   f"{features.stability_score:5.3f}"),
            ("Knee L",      f"{features.knee_flexion_left:5.1f} deg"),
            ("Knee R",      f"{features.knee_flexion_right:5.1f} deg"),
        ]

        self._text(frame, "FEATURES", px + 6, 20,
                   self._FONT_MD, (255, 215, 0), self._THICKNESS_MD)
        cv2.line(frame, (px + 4, 26), (w - 4, 26), (150, 150, 150), 1)

        for i, (label, value) in enumerate(items):
            y = 48 + i * 24
            self._text(frame, label, px + 6, y,
                       self._FONT_SM, (200, 200, 200), self._THICKNESS_SM)
            self._text(frame, value, px + 110, y,
                       self._FONT_SM, (255, 255, 255), self._THICKNESS_SM)

    # ── FPS + Status Bar ──────────────────────────────────────────────

    def _draw_status_bar(
        self,
        frame: np.ndarray,
        fps: float,
        camera_fps: float,
        result: ClassificationResult,
    ) -> None:
        """Draw bottom status bar with FPS and dominant feature."""
        h, w = frame.shape[:2]
        bar_h = 28
        self._draw_filled_rect(frame, 0, h - bar_h, w - self._PANEL_W, h,
                               (30, 30, 30), alpha=0.7)

        status_text = (
            f"Render: {fps:4.1f} fps  |  "
            f"Cam: {camera_fps:4.1f} fps  |  "
            f"Driver: {result.dominant_feature}"
        )
        self._text(frame, status_text, self._MARGIN, h - 8,
                   self._FONT_SM, (200, 200, 200), self._THICKNESS_SM)

    # ── Danger Flash ──────────────────────────────────────────────────

    def _draw_danger_border(
        self, frame: np.ndarray, result: ClassificationResult
    ) -> None:
        """Flash a red border around the frame on DANGER events."""
        if result.risk_level == RiskLevel.DANGER:
            pulse = int(abs(np.sin(time.time() * 6)) * 4) + 2
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 240), pulse)

    # ── Public Interface ──────────────────────────────────────────────

    def render(
        self,
        frame: np.ndarray,
        features: FeatureVector,
        result: ClassificationResult,
        camera_fps: float = 0.0,
    ) -> np.ndarray:
        """
        Compose all HUD elements onto the frame.

        Args:
            frame: Raw BGR camera frame.
            features: Current FeatureVector.
            result: Current ClassificationResult.
            camera_fps: FPS reported by CameraStream.

        Returns:
            Annotated BGR frame ready for display or encoding.
        """
        render_fps = self._update_fps()

        if self._show_gauge:
            self._draw_risk_gauge(frame, result)

        if self._show_features:
            self._draw_feature_panel(frame, features)

        self._draw_danger_border(frame, result)

        if self._show_fps:
            self._draw_status_bar(frame, render_fps, camera_fps, result)

        return frame

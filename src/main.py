"""
main.py — Pre-Fall Detection System — Pipeline Orchestrator
============================================================
Wires all modules into a real-time inference loop:

  CameraStream → PoseEstimator → FeatureExtractor
      → Classifier → AlertManager → SessionLogger → Display

Usage:
    python src/main.py                         # Uses config.yaml defaults
    python src/main.py --config my_config.yaml # Custom config file
    python src/main.py --source video.mp4      # Test on video file
    python src/main.py --no-display            # Headless / SSH mode

Author: Pre-Fall Detection System
"""

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

# ── Add src/ to path for module imports ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from alert_manager import AlertManager
from camera import CameraStream
from classifier import ClassificationResult, RiskLevel, build_classifier
from display import DisplayRenderer
from feature_extractor import FeatureExtractor, FeatureVector
from logger import SessionLogger
from pose_estimator import PoseEstimator, PoseResult


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with timestamped console + file output."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"system_{time.strftime('%Y%m%d_%H%M%S')}.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )


# ── Config Loader ─────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """Load and parse the YAML configuration file."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ── Argument Parser ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Pre-Fall Detection System — Jetson Nano Orin",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to YAML configuration file."
    )
    parser.add_argument(
        "--source", default=None,
        help="Override camera source (video file path or device index). "
             "If not set, uses config.yaml camera settings."
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Disable OpenCV display window (headless / SSH mode)."
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level."
    )
    parser.add_argument(
        "--save-output", default=None,
        help="Optional path to save annotated output video (e.g. out.mp4)."
    )
    return parser.parse_args()


# ── Graceful Shutdown ─────────────────────────────────────────────────────────

class ShutdownHandler:
    """Handles SIGINT and SIGTERM for clean pipeline teardown."""

    def __init__(self) -> None:
        self._shutdown_requested = False
        signal.signal(signal.SIGINT, self._handle)
        # SIGTERM is not supported on Windows — skip gracefully
        try:
            signal.signal(signal.SIGTERM, self._handle)
        except (OSError, ValueError):
            pass

    def _handle(self, signum, frame) -> None:  # noqa: ANN001
        logging.getLogger(__name__).info(
            "Signal %d received — shutting down …", signum
        )
        self._shutdown_requested = True

    @property
    def should_stop(self) -> bool:
        return self._shutdown_requested


# ── Video Writer Helper ───────────────────────────────────────────────────────

def create_video_writer(
    path: str,
    frame_width: int,
    frame_height: int,
    fps: float = 30.0,
) -> Optional[cv2.VideoWriter]:
    """Create an OpenCV VideoWriter for saving output."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (frame_width, frame_height))
    if not writer.isOpened():
        logging.getLogger(__name__).error("Failed to open VideoWriter: %s", path)
        return None
    return writer


# ── Statistics Tracker ────────────────────────────────────────────────────────

class PipelineStats:
    """Tracks pipeline-level performance metrics."""

    def __init__(self) -> None:
        self.total_frames: int = 0
        self.detected_frames: int = 0
        self.warning_events: int = 0
        self.danger_events: int = 0
        self.start_time: float = time.time()

    def update(
        self,
        detected: bool,
        result: ClassificationResult,
    ) -> None:
        self.total_frames += 1
        if detected:
            self.detected_frames += 1
        if result.risk_level == RiskLevel.WARNING:
            self.warning_events += 1
        elif result.risk_level == RiskLevel.DANGER:
            self.danger_events += 1

    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        avg_fps = self.total_frames / elapsed if elapsed > 0 else 0
        detection_rate = (
            self.detected_frames / self.total_frames * 100
            if self.total_frames > 0 else 0
        )
        return (
            f"\n{'='*50}\n"
            f"  SESSION SUMMARY\n"
            f"{'='*50}\n"
            f"  Total frames      : {self.total_frames}\n"
            f"  Detection rate    : {detection_rate:.1f}%\n"
            f"  Average FPS       : {avg_fps:.1f}\n"
            f"  Warning events    : {self.warning_events}\n"
            f"  Danger events     : {self.danger_events}\n"
            f"  Session duration  : {elapsed:.1f} s\n"
            f"{'='*50}"
        )


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace, cfg: dict) -> None:
    """
    Build and run the end-to-end pre-fall detection pipeline.

    Args:
        args: Parsed CLI arguments.
        cfg: Loaded YAML configuration dict.
    """
    log = logging.getLogger("pipeline")
    shutdown = ShutdownHandler()
    stats = PipelineStats()

    # ── Override camera source if CLI arg given ───────────────────────

    camera_cfg = dict(cfg.get("camera", {}))
    if args.source is not None:
        log.info("Camera source overridden from CLI: %s", args.source)
        camera_cfg["mode"] = "usb"
        camera_cfg["usb_device"] = args.source

    # ── Initialise all modules ────────────────────────────────────────

    log.info("Initialising Pre-Fall Detection System …")

    # Merge thresholds into classifier config for factory
    classifier_cfg = dict(cfg.get("classifier", {}))
    classifier_cfg["thresholds"] = cfg.get("thresholds", {})

    camera = CameraStream(camera_cfg)
    pose_estimator = PoseEstimator(cfg.get("pose", {}))
    feature_extractor = FeatureExtractor(cfg.get("features", {}))
    classifier = build_classifier(classifier_cfg)
    alert_manager = AlertManager(cfg.get("alerts", {}))
    session_logger = SessionLogger(cfg.get("logging", {}))
    display_cfg = cfg.get("display", {})
    renderer = DisplayRenderer(display_cfg)
    show_display = not args.no_display

    # ── Load pose model ───────────────────────────────────────────────

    pose_estimator.load_model()
    log.info("All modules loaded. Starting pipeline …")

    # ── Camera stream start ───────────────────────────────────────────

    camera.start()
    # Allow camera to stabilise
    time.sleep(1.0)

    # ── Video writer (optional) ───────────────────────────────────────

    video_writer: Optional[cv2.VideoWriter] = None
    if args.save_output:
        w, h = camera.get_frame_size()
        video_writer = create_video_writer(args.save_output, w, h)

    # ── Display window ────────────────────────────────────────────────

    window_name = display_cfg.get("window_name", "Pre-Fall Detection System")
    if show_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 540)

    log.info("Pipeline running. Press 'q' or Ctrl+C to stop.")

    # ── Null objects for first-frame safety ───────────────────────────

    null_features = FeatureVector(valid=False)
    null_result = ClassificationResult(
        risk_level=RiskLevel.SAFE, risk_score=0.0, valid=False
    )

    # ── Main Loop ─────────────────────────────────────────────────────

    try:
        while not shutdown.should_stop:
            # 1. Capture frame
            frame = camera.get_frame(timeout=0.5)
            if frame is None:
                log.warning("No frame received — waiting …")
                continue

            # 2. Pose estimation
            pose: PoseResult = pose_estimator.detect(frame)

            # 3. Feature extraction
            features: FeatureVector = feature_extractor.update(pose)

            # 4. Classification
            result: ClassificationResult = classifier.classify(features)

            # 5. Alert dispatch (only on WARNING/DANGER)
            alert_event = alert_manager.process(result, frame)

            # 6. Logging
            session_logger.log_frame(features, result)
            if alert_event is not None:
                session_logger.log_alert(
                    alert_event.risk_level,
                    alert_event.risk_score,
                    alert_event.dominant_feature,
                )

            # 7. Update statistics
            stats.update(pose.detected, result)

            # 8. Draw skeleton on frame
            skeleton_color = result.risk_level.color_bgr
            pose_estimator.draw_skeleton(frame, pose, color=skeleton_color)

            # 9. Render HUD
            annotated_frame = renderer.render(
                frame,
                features if features.valid else null_features,
                result if result.valid else null_result,
                camera_fps=camera.fps,
            )

            # 10. Show / save
            if show_display:
                cv2.imshow(window_name, annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    log.info("'q' pressed — stopping.")
                    break
                elif key == ord("r"):
                    feature_extractor.reset()
                    log.info("Feature history reset.")

            if video_writer is not None:
                video_writer.write(annotated_frame)

    except Exception as exc:
        log.error("Unexpected pipeline error: %s", exc, exc_info=True)
    finally:
        # ── Graceful teardown ────────────────────────────────────────
        log.info("Shutting down pipeline …")
        camera.stop()
        pose_estimator.release()
        alert_manager.cleanup()
        session_logger.flush_and_close()

        if video_writer is not None:
            video_writer.release()
        if show_display:
            cv2.destroyAllWindows()

        log.info(stats.summary())
        log.info("Shutdown complete.")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main() -> None:
    """Parse arguments, load config, and start the pipeline."""
    args = parse_args()
    setup_logging(args.log_level)

    config_path = args.config
    if not Path(config_path).exists():
        logging.error("Config file not found: %s", config_path)
        sys.exit(1)

    cfg = load_config(config_path)
    run_pipeline(args, cfg)


if __name__ == "__main__":
    main()

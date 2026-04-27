"""
camera.py — DroidCam / IP Camera Stream Ingestion Module
=========================================================
Provides a thread-safe, auto-reconnecting camera stream from DroidCam
running on an Android phone. Supports WiFi HTTP, WiFi RTSP, and USB modes.

Author: Pre-Fall Detection System
"""

import threading
import time
import logging
import queue
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraStream:
    """
    Thread-safe camera stream that reads frames from DroidCam in a
    background daemon thread, keeping only the latest frame in a queue.

    Usage:
        stream = CameraStream(config)
        stream.start()
        frame = stream.get_frame()
        stream.stop()
    """

    def __init__(self, config: dict) -> None:
        self._config = config
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Optional[cv2.VideoCapture] = None
        self._fps_actual: float = 0.0
        self._frame_count: int = 0
        self._start_time: float = 0.0

    # ── Public Properties ────────────────────────────────────────────

    @property
    def fps(self) -> float:
        """Return actual measured frames-per-second of the capture thread."""
        return round(self._fps_actual, 1)

    @property
    def is_alive(self) -> bool:
        """Return True if the capture thread is running."""
        return self._thread is not None and self._thread.is_alive()

    # ── URL / Device Resolution ──────────────────────────────────────

    def _build_source_url(self):
        """Build the OpenCV-compatible source string/int based on config mode."""
        mode = self._config.get("mode", "wifi_http")
        ip = self._config.get("phone_ip", "192.168.1.100")
        port = self._config.get("droidcam_port", 4747)

        if mode == "wifi_http":
            return f"http://{ip}:{port}/video"
        elif mode == "wifi_rtsp":
            return f"rtsp://{ip}:{port}/h264"
        elif mode == "usb":
            device = self._config.get("usb_device", 0)
            # Windows uses integer index; Linux uses "/dev/videoX" string
            try:
                return int(device)
            except (TypeError, ValueError):
                return str(device)
        else:
            raise ValueError(f"Unknown camera mode: '{mode}'")

    # ── Capture Configuration ────────────────────────────────────────

    def _configure_capture(self, cap: cv2.VideoCapture) -> None:
        """Apply resolution and FPS settings to a VideoCapture object."""
        width = self._config.get("frame_width", 640)
        height = self._config.get("frame_height", 480)
        fps = self._config.get("target_fps", 30)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        # Reduce internal buffer to minimize latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # ── Connection Logic ─────────────────────────────────────────────

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """
        Attempt to open the video source. Returns None if unsuccessful.
        """
        source = self._build_source_url()
        logger.info("Connecting to camera: %s", source)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            logger.warning("Failed to open camera source: %s", source)
            cap.release()
            return None

        self._configure_capture(cap)
        logger.info(
            "Camera opened — resolution %dx%d",
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        return cap

    def _connect_with_retry(self) -> Optional[cv2.VideoCapture]:
        """Retry connection up to max_attempts times with exponential backoff."""
        max_attempts = self._config.get("reconnect_attempts", 5)
        base_delay = self._config.get("reconnect_delay_sec", 2.0)

        for attempt in range(1, max_attempts + 1):
            if self._stop_event.is_set():
                return None
            cap = self._open_capture()
            if cap is not None:
                return cap
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "Reconnect attempt %d/%d — waiting %.1f s",
                attempt, max_attempts, delay
            )
            time.sleep(delay)

        logger.error("All reconnection attempts failed.")
        return None

    # ── Capture Thread ───────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """
        Background thread: continuously reads frames and stores the latest
        one in the queue, dropping stale frames to minimise latency.
        """
        cap = self._connect_with_retry()
        if cap is None:
            return

        self._start_time = time.time()
        consecutive_failures: int = 0
        max_failures = 30  # Trigger reconnect after 30 consecutive bad reads

        while not self._stop_event.is_set():
            ret, frame = cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    logger.warning("Stream lost — attempting reconnect …")
                    cap.release()
                    cap = self._connect_with_retry()
                    if cap is None:
                        break
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            self._frame_count += 1

            # Update FPS every 30 frames
            if self._frame_count % 30 == 0:
                elapsed = time.time() - self._start_time
                self._fps_actual = self._frame_count / elapsed if elapsed > 0 else 0

            # Keep only the freshest frame (drop if consumer is slow)
            if not self._frame_queue.full():
                self._frame_queue.put(frame)
            else:
                try:
                    self._frame_queue.get_nowait()  # discard old frame
                except queue.Empty:
                    pass
                self._frame_queue.put(frame)

        cap.release()
        logger.info("Capture thread exited cleanly.")

    # ── Public Interface ─────────────────────────────────────────────

    def start(self) -> None:
        """Start the background capture thread."""
        if self.is_alive:
            logger.warning("CameraStream is already running.")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="CameraCapture",
            daemon=True,
        )
        self._thread.start()
        logger.info("CameraStream started.")

    def stop(self) -> None:
        """Signal the capture thread to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        logger.info("CameraStream stopped.")

    def get_frame(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """
        Retrieve the latest frame. Returns None if no frame is available
        within the given timeout.

        Args:
            timeout: Maximum seconds to wait for a frame.

        Returns:
            BGR numpy array or None.
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_frame_size(self) -> Tuple[int, int]:
        """Return (width, height) from configuration."""
        return (
            self._config.get("frame_width", 640),
            self._config.get("frame_height", 480),
        )

    # ── Context Manager Support ──────────────────────────────────────

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

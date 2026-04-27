"""
alert_manager.py — Multi-Channel Alert System
=============================================
Dispatches fall-risk alerts through multiple channels:
  - Console (always on)
  - GPIO: LED (green/yellow/red) + buzzer (Jetson hardware)
  - Telegram bot with snapshot image
  - Custom callback hooks for extensibility

Implements a cooldown timer to prevent alert flooding.

Author: Pre-Fall Detection System
"""

import logging
import threading
import time
from typing import Callable, List, Optional

import numpy as np

from classifier import ClassificationResult, RiskLevel

logger = logging.getLogger(__name__)


# ── Alert Event ──────────────────────────────────────────────────────────────

class AlertEvent:
    """Immutable record of a single alert dispatch."""

    def __init__(
        self,
        risk_level: RiskLevel,
        risk_score: float,
        dominant_feature: str,
        timestamp: float,
        frame: Optional[np.ndarray] = None,
    ) -> None:
        self.risk_level = risk_level
        self.risk_score = risk_score
        self.dominant_feature = dominant_feature
        self.timestamp = timestamp
        self.frame = frame

    def __str__(self) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return (
            f"[{ts}] {self.risk_level.value} | "
            f"Score: {self.risk_score:.2f} | "
            f"Driver: {self.dominant_feature}"
        )


# ── Console Alert Handler ─────────────────────────────────────────────────────

class ConsoleAlertHandler:
    """Writes alert messages to the terminal with colour coding."""

    # ANSI colour codes
    _COLORS = {
        RiskLevel.SAFE: "\033[92m",      # Green
        RiskLevel.WARNING: "\033[93m",   # Yellow
        RiskLevel.DANGER: "\033[91m",    # Red
    }
    _RESET = "\033[0m"

    def dispatch(self, event: AlertEvent) -> None:
        color = self._COLORS.get(event.risk_level, "")
        print(f"{color}!! ALERT  {event}{self._RESET}")


# ── GPIO Alert Handler ────────────────────────────────────────────────────────

class GpioAlertHandler:
    """
    Controls GPIO-connected LEDs and a buzzer on Jetson Nano Orin.
    Falls back to simulation mode if Jetson.GPIO is not available.
    """

    def __init__(self, gpio_config: dict) -> None:
        self._gpio_config = gpio_config
        self._gpio = None
        self._simulation_mode = False
        self._buzzer_thread: Optional[threading.Thread] = None
        self._setup_gpio()

    def _setup_gpio(self) -> None:
        """Initialise GPIO pins for LEDs and buzzer."""
        try:
            import Jetson.GPIO as GPIO  # type: ignore
            self._gpio = GPIO

            GPIO.setmode(GPIO.BOARD)
            for pin_key in ("gpio_led_green", "gpio_led_yellow", "gpio_led_red", "gpio_buzzer"):
                pin = self._gpio_config.get(pin_key)
                if pin:
                    GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

            logger.info("GPIO initialised successfully.")
        except ImportError:
            logger.warning(
                "Jetson.GPIO not available — running in GPIO simulation mode."
            )
            self._simulation_mode = True

    def _set_leds(self, level: RiskLevel) -> None:
        """Turn on the LED corresponding to the risk level, off others."""
        if self._simulation_mode:
            logger.debug("GPIO SIM: LED → %s", level.value)
            return

        GPIO = self._gpio
        mapping = {
            RiskLevel.SAFE: "gpio_led_green",
            RiskLevel.WARNING: "gpio_led_yellow",
            RiskLevel.DANGER: "gpio_led_red",
        }
        # Turn all LEDs off first
        for key in ("gpio_led_green", "gpio_led_yellow", "gpio_led_red"):
            pin = self._gpio_config.get(key)
            if pin:
                GPIO.output(pin, GPIO.LOW)

        # Turn on target LED
        active_key = mapping.get(level)
        active_pin = self._gpio_config.get(active_key) if active_key else None
        if active_pin:
            GPIO.output(active_pin, GPIO.HIGH)

    def _pulse_buzzer(self, pulses: int = 3, duration: float = 0.1) -> None:
        """Sound the buzzer N times in a background thread."""
        if self._simulation_mode:
            logger.debug("GPIO SIM: Buzzer × %d", pulses)
            return

        GPIO = self._gpio
        buzzer_pin = self._gpio_config.get("gpio_buzzer")
        if buzzer_pin is None:
            return

        def _buzz():
            for _ in range(pulses):
                GPIO.output(buzzer_pin, GPIO.HIGH)
                time.sleep(duration)
                GPIO.output(buzzer_pin, GPIO.LOW)
                time.sleep(0.05)

        # Run buzzer in background thread to not block the pipeline
        self._buzzer_thread = threading.Thread(target=_buzz, daemon=True)
        self._buzzer_thread.start()

    def dispatch(self, event: AlertEvent) -> None:
        self._set_leds(event.risk_level)
        if event.risk_level == RiskLevel.DANGER:
            self._pulse_buzzer(pulses=3)
        elif event.risk_level == RiskLevel.WARNING:
            self._pulse_buzzer(pulses=1)

    def cleanup(self) -> None:
        """Release GPIO resources."""
        if not self._simulation_mode and self._gpio is not None:
            self._gpio.cleanup()
            logger.info("GPIO cleaned up.")


# ── Telegram Alert Handler ────────────────────────────────────────────────────

class TelegramAlertHandler:
    """
    Sends Telegram messages (and optional snapshot images) when a fall
    risk event is detected. Uses the python-telegram-bot library.
    """

    def __init__(self, bot_token: str, chat_id: str) -> None:
        self._bot_token = bot_token
        self._chat_id = chat_id
        self._bot = None
        self._loop = None
        self._initialised = False
        self._init_bot()

    def _init_bot(self) -> None:
        """Initialise Telegram Bot client."""
        if not self._bot_token or not self._chat_id:
            logger.warning("Telegram token/chat_id missing — Telegram alerts disabled.")
            return
        try:
            import asyncio
            import telegram  # type: ignore

            self._bot = telegram.Bot(token=self._bot_token)
            self._initialised = True
            logger.info("Telegram bot initialised.")
        except ImportError:
            logger.warning("python-telegram-bot not installed — Telegram alerts disabled.")

    def _build_message(self, event: AlertEvent) -> str:
        """Format the Telegram alert message text."""
        emoji = {"SAFE": "✅", "WARNING": "⚠️", "DANGER": "🚨"}
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(event.timestamp))
        return (
            f"{emoji.get(event.risk_level.value, '⚠️')} *PRE-FALL ALERT*\n"
            f"Risk Level: *{event.risk_level.value}*\n"
            f"Score: {event.risk_score:.2f}\n"
            f"Driver: {event.dominant_feature}\n"
            f"Time: {ts}"
        )

    def dispatch(self, event: AlertEvent) -> None:
        """Send Telegram alert in a background thread."""
        if not self._initialised:
            return

        message = self._build_message(event)

        def _send():
            import asyncio
            import io
            import cv2  # type: ignore

            async def _async_send():
                try:
                    if event.frame is not None:
                        _, img_buf = cv2.imencode(".jpg", event.frame)
                        photo_bytes = io.BytesIO(img_buf.tobytes())
                        photo_bytes.name = "snapshot.jpg"
                        await self._bot.send_photo(
                            chat_id=self._chat_id,
                            photo=photo_bytes,
                            caption=message,
                            parse_mode="Markdown",
                        )
                    else:
                        await self._bot.send_message(
                            chat_id=self._chat_id,
                            text=message,
                            parse_mode="Markdown",
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.error("Telegram send failed: %s", exc)

            asyncio.run(_async_send())

        threading.Thread(target=_send, daemon=True).start()


# ── Alert Manager (Orchestrator) ─────────────────────────────────────────────

class AlertManager:
    """
    Central alert dispatcher. Manages cooldown logic and routes alert
    events to all registered handler channels.
    """

    def __init__(self, config: dict) -> None:
        self._cooldown_sec: float = config.get("cooldown_sec", 5.0)
        self._last_alert_time: float = 0.0
        self._handlers: List = []
        self._gpio_handler: Optional[GpioAlertHandler] = None

        self._register_handlers(config)

    def _register_handlers(self, config: dict) -> None:
        """Register all enabled alert handlers from config."""

        # Console is always on
        if config.get("console", True):
            self._handlers.append(ConsoleAlertHandler())
            logger.debug("Console alert handler registered.")

        # GPIO — only if enabled in config
        if config.get("gpio_enabled", False):
            self._gpio_handler = GpioAlertHandler(config)
            self._handlers.append(self._gpio_handler)
            logger.debug("GPIO alert handler registered.")

        # Telegram — only if enabled with credentials
        if config.get("telegram_enabled", False):
            token = config.get("telegram_bot_token", "")
            chat_id = config.get("telegram_chat_id", "")
            self._handlers.append(TelegramAlertHandler(token, chat_id))
            logger.debug("Telegram alert handler registered.")

    def _is_cooldown_active(self) -> bool:
        """Return True if we are still within the cooldown window."""
        return (time.time() - self._last_alert_time) < self._cooldown_sec

    def process(
        self,
        result: ClassificationResult,
        frame: Optional[np.ndarray] = None,
    ) -> Optional[AlertEvent]:
        """
        Evaluate a ClassificationResult and fire alerts if warranted.

        Args:
            result: Output from any classifier.
            frame: Current BGR frame for snapshot alerts.

        Returns:
            AlertEvent if an alert was dispatched, otherwise None.
        """
        if not result.valid or not result.is_alert_worthy:
            # Update GPIO LEDs to SAFE even when no alert fires
            if self._gpio_handler is not None:
                self._gpio_handler._set_leds(RiskLevel.SAFE)
            return None

        if self._is_cooldown_active():
            return None

        event = AlertEvent(
            risk_level=result.risk_level,
            risk_score=result.risk_score,
            dominant_feature=result.dominant_feature,
            timestamp=time.time(),
            frame=frame.copy() if frame is not None else None,
        )

        self._last_alert_time = event.timestamp

        for handler in self._handlers:
            try:
                handler.dispatch(event)
            except Exception as exc:  # noqa: BLE001
                logger.error("Alert handler %s failed: %s", type(handler).__name__, exc)

        return event

    def cleanup(self) -> None:
        """Release all hardware resources."""
        if self._gpio_handler is not None:
            self._gpio_handler.cleanup()

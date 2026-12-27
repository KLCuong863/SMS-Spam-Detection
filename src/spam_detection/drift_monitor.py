"""Background auto-updating drift monitor with dual triggers and guardrails.

Coordinates automatic drift refreshes without blocking FastAPI inference:
- Request-count trigger: schedules a drift check after every ``every_n_requests``
  scored SMS messages (across both ``/predict`` and ``/predict/batch``).
- Periodic timer trigger: checks every ``interval_seconds`` for low-traffic windows
  or refreshed ``reference_features.csv``.
- Event / manual triggers: immediate refresh on ``POST /drift/check`` or ``POST /reload``.
- Guardrails: ``min_samples``, change-detection no-op skip, cooldown, single-flight lock.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from spam_detection.drift import (
    DEFAULT_HISTORY_PATH,
    DEFAULT_LOG_PATH,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_P_VALUE,
    DEFAULT_REFERENCE_PATH,
    DEFAULT_SHARE_THRESHOLD,
    DEFAULT_WINDOW,
    run_drift_check,
    trim_request_log,
)

logger = logging.getLogger(__name__)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class DriftMonitorConfig:
    """Runtime settings for :class:`AutoDriftMonitor`."""

    enabled: bool = True
    reference_path: Path = Path(DEFAULT_REFERENCE_PATH)
    log_path: Path | None = Path(DEFAULT_LOG_PATH)
    output_path: Path = Path(DEFAULT_OUTPUT_PATH)
    history_path: Path | None = Path(DEFAULT_HISTORY_PATH)
    window: int = DEFAULT_WINDOW
    min_samples: int = DEFAULT_MIN_SAMPLES
    p_value: float = DEFAULT_P_VALUE
    share_threshold: float = DEFAULT_SHARE_THRESHOLD
    interval_seconds: float = 60.0
    every_n_requests: int = 50
    cooldown_seconds: float = 10.0
    max_log_lines: int = 10000

    @classmethod
    def from_env_and_config(cls, config_path: Path | None = None) -> DriftMonitorConfig:
        """Load defaults from ``conf/config.yaml`` and overlay environment variables."""
        cfg_file = config_path or (Path(__file__).resolve().parents[2] / "conf" / "config.yaml")
        drift_cfg: dict[str, Any] = {}
        if cfg_file.exists():
            try:
                loaded = OmegaConf.load(cfg_file)
                raw_drift = loaded.get("drift", {})
                if raw_drift:
                    drift_cfg = dict(OmegaConf.to_container(raw_drift, resolve=True))  # type: ignore[arg-type]
            except Exception:
                logger.debug("Falling back to built-in drift monitor defaults", exc_info=True)

        raw_log = os.environ.get("REQUEST_LOG_PATH", DEFAULT_LOG_PATH).strip()
        log_path = Path(raw_log) if raw_log else None

        raw_out_env = os.environ.get("DRIFT_REPORT_PATH")
        out_path = Path(
            (raw_out_env or str(drift_cfg.get("output_file", DEFAULT_OUTPUT_PATH))).strip()
            or DEFAULT_OUTPUT_PATH
        )

        if "DRIFT_HISTORY_PATH" in os.environ:
            raw_hist = os.environ["DRIFT_HISTORY_PATH"].strip()
            history_path = Path(raw_hist) if raw_hist else None
        elif raw_out_env:
            history_path = out_path.parent / "drift_history.jsonl"
        else:
            raw_hist = str(drift_cfg.get("history_file", DEFAULT_HISTORY_PATH)).strip()
            history_path = Path(raw_hist) if raw_hist else None

        ref_path = Path(
            os.environ.get(
                "REFERENCE_FEATURES_PATH",
                str(drift_cfg.get("reference_file", DEFAULT_REFERENCE_PATH)),
            ).strip()
            or DEFAULT_REFERENCE_PATH
        )

        return cls(
            enabled=_parse_bool(
                os.environ.get("DRIFT_AUTO_ENABLED"),
                bool(drift_cfg.get("auto_enabled", True)),
            ),
            reference_path=ref_path,
            log_path=log_path,
            output_path=out_path,
            history_path=history_path,
            window=max(
                _parse_int(os.environ.get("DRIFT_WINDOW"), int(drift_cfg.get("window", 500))),
                1,
            ),
            min_samples=max(
                _parse_int(
                    os.environ.get("DRIFT_MIN_SAMPLES"),
                    int(drift_cfg.get("min_samples", DEFAULT_MIN_SAMPLES)),
                ),
                1,
            ),
            p_value=_parse_float(
                os.environ.get("DRIFT_P_VALUE"),
                float(drift_cfg.get("p_value", DEFAULT_P_VALUE)),
            ),
            share_threshold=_parse_float(
                os.environ.get("DRIFT_SHARE_THRESHOLD"),
                float(drift_cfg.get("share_threshold", DEFAULT_SHARE_THRESHOLD)),
            ),
            interval_seconds=max(
                _parse_float(
                    os.environ.get("DRIFT_INTERVAL_SECONDS"),
                    float(drift_cfg.get("interval_seconds", 60.0)),
                ),
                0.1,
            ),
            every_n_requests=max(
                _parse_int(
                    os.environ.get("DRIFT_EVERY_N_REQUESTS"),
                    int(drift_cfg.get("every_n_requests", 50)),
                ),
                0,
            ),
            cooldown_seconds=max(
                _parse_float(
                    os.environ.get("DRIFT_COOLDOWN_SECONDS"),
                    float(drift_cfg.get("cooldown_seconds", 10.0)),
                ),
                0.0,
            ),
            max_log_lines=max(
                _parse_int(
                    os.environ.get("DRIFT_MAX_LOG_LINES"),
                    int(drift_cfg.get("max_log_lines", 10000)),
                ),
                0,
            ),
        )


def _file_sig(path: Path | None) -> tuple[int, int]:
    if path is None:
        return (-1, -1)
    try:
        st = path.stat()
        return (int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return (-1, -1)


class AutoDriftMonitor:
    """Thread-safe, non-blocking drift scheduler integrated into FastAPI lifespan."""

    def __init__(
        self,
        config: DriftMonitorConfig,
        *,
        get_model_run_id: Callable[[], str | None] | None = None,
        on_report: Callable[[dict[str, Any]], None] | None = None,
        on_check_event: Callable[[str, str], None] | None = None,
    ) -> None:
        self.config = config
        self._get_model_run_id = get_model_run_id or (lambda: None)
        self._on_report = on_report
        self._on_check_event = on_check_event

        self._lock = threading.Lock()
        self._counter_lock = threading.Lock()
        self._pending_samples = 0
        self._pending_trigger: str = "interval"
        self._pending_force: bool = False
        self._last_sig: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._last_check_monotonic: float = 0.0
        self._latest_report: dict[str, Any] | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._wake_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def latest_report(self) -> dict[str, Any] | None:
        return self._latest_report

    @property
    def pending_samples(self) -> int:
        with self._counter_lock:
            return self._pending_samples

    def _emit_event(self, trigger: str, status: str) -> None:
        if self._on_check_event is not None:
            try:
                self._on_check_event(trigger, status)
            except Exception:
                logger.debug("on_check_event callback failed", exc_info=True)

    def _current_signature(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (_file_sig(self.config.log_path), _file_sig(self.config.reference_path))

    def run_once(self, *, trigger: str = "manual", force: bool = False) -> dict[str, Any] | None:
        """Execute a single drift check with single-flight, change detection, and cooldown."""
        if self.config.log_path is None:
            self._emit_event(trigger, "skipped")
            return None

        acquired = self._lock.acquire(blocking=force)
        if not acquired:
            self._emit_event(trigger, "busy")
            return None

        try:
            now_mono = time.monotonic()
            sig = self._current_signature()
            if not force:
                if self._last_sig is not None and sig == self._last_sig:
                    self._emit_event(trigger, "skipped")
                    return None
                if (
                    self._last_check_monotonic > 0.0
                    and (now_mono - self._last_check_monotonic) < self.config.cooldown_seconds
                ):
                    self._emit_event(trigger, "cooldown")
                    return None

            if self.config.max_log_lines > 0:
                trim_request_log(self.config.log_path, max_lines=self.config.max_log_lines)

            # Snapshot file signature and pending sample count BEFORE reading the log
            # so predictions appended concurrently during run_drift_check are never skipped.
            sig_before_read = self._current_signature()
            with self._counter_lock:
                consumed_samples = self._pending_samples

            report = run_drift_check(
                reference_path=self.config.reference_path,
                log_path=self.config.log_path,
                output_path=self.config.output_path,
                window=self.config.window,
                p_value=self.config.p_value,
                share_threshold=self.config.share_threshold,
                min_samples=self.config.min_samples,
                history_path=self.config.history_path,
                trigger=trigger,
                model_run_id=self._get_model_run_id(),
                missing_reference_ok=True,
            )

            self._latest_report = report
            self._last_sig = sig_before_read
            self._last_check_monotonic = time.monotonic()
            with self._counter_lock:
                self._pending_samples = max(0, self._pending_samples - consumed_samples)

            self._emit_event(trigger, str(report.get("status", "ok")))
            if self._on_report is not None:
                self._on_report(report)
            return report
        except Exception:
            self._emit_event(trigger, "error")
            logger.warning("Auto drift check failed (trigger=%s)", trigger, exc_info=True)
            return None
        finally:
            self._lock.release()

    def _wake_loop(self, trigger: str, *, force: bool = False) -> None:
        with self._counter_lock:
            self._pending_trigger = trigger
            self._pending_force = self._pending_force or force

        loop = self._loop
        wake = self._wake_event
        if loop is not None and wake is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass

    def notify_predictions(self, count: int) -> bool:
        """Record newly scored SMS count; wake background monitor if threshold reached."""
        if not self.config.enabled or count <= 0:
            return False
        should_trigger = False
        with self._counter_lock:
            self._pending_samples += int(count)
            if (
                self.config.every_n_requests > 0
                and self._pending_samples >= self.config.every_n_requests
            ):
                should_trigger = True
        if should_trigger:
            self._wake_loop("request_count", force=False)
        return should_trigger

    def request_refresh(self, trigger: str = "reload", *, force: bool = True) -> None:
        """Schedule an immediate background drift refresh (e.g., after POST /reload)."""
        if not self.config.enabled:
            return
        self._wake_loop(trigger, force=force)

    async def _loop_runner(self) -> None:
        assert self._stop_event is not None
        assert self._wake_event is not None

        # Initial startup check if log already has data
        if self.config.log_path is not None and self.config.log_path.exists():
            await asyncio.to_thread(self.run_once, trigger="startup", force=False)

        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._wake_event.wait(),
                    timeout=self.config.interval_seconds,
                )
                self._wake_event.clear()
                with self._counter_lock:
                    trigger = self._pending_trigger
                    force = self._pending_force
                    self._pending_trigger = "interval"
                    self._pending_force = False
            except TimeoutError:
                trigger = "interval"
                force = False

            if self._stop_event.is_set():
                break

            await asyncio.to_thread(self.run_once, trigger=trigger, force=force)

    async def start(self) -> None:
        """Start the background monitoring loop inside an active asyncio event loop."""
        if not self.config.enabled or self._task is not None:
            return
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop_runner(), name="auto-drift-monitor")
        logger.info(
            "AutoDriftMonitor started (interval=%.1fs, every_n=%d, min_samples=%d, window=%d)",
            self.config.interval_seconds,
            self.config.every_n_requests,
            self.config.min_samples,
            self.config.window,
        )

    async def stop(self) -> None:
        """Gracefully stop the background monitoring loop."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._wake_event is not None:
            self._wake_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._loop = None

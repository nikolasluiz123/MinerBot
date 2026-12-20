"""Deterministic runtime policy for periodic and idle mine resets."""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from minerbot.models.domain import MineResetConfig


class TimerResetTrigger:
    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = interval_seconds
        self._elapsed_active = 0.0

    def update(self, dt: float) -> Optional[str]:
        self._elapsed_active += dt
        if self._elapsed_active >= self.interval_seconds:
            return f"timer ({self.interval_seconds:.0f}s)"
        return None

    def reset(self) -> None:
        self._elapsed_active = 0.0


class IdleResetTrigger:
    def __init__(self, idle_timeout_seconds: float, frame_diff_threshold: float,
                 visual_check_interval_seconds: float) -> None:
        self.idle_timeout_seconds = idle_timeout_seconds
        self.frame_diff_threshold = frame_diff_threshold
        self.visual_check_interval_seconds = visual_check_interval_seconds
        self._idle_elapsed = 0.0
        self._visual_elapsed = 0.0
        self._ref_frame: Optional[np.ndarray] = None
        self._visually_stuck = False

    def update(self, dt: float, frame: np.ndarray, keys: np.ndarray, dx: int, dy: int) -> Optional[str]:
        is_mining = bool(keys[6])
        is_moving = bool(np.any(keys[:4])) or (abs(dx) + abs(dy) > 0)
        motor_idle = not is_mining and not is_moving
        if self._ref_frame is None:
            self._ref_frame = frame.astype(np.float32, copy=True)
        else:
            self._visual_elapsed += dt
            if self._visual_elapsed >= self.visual_check_interval_seconds:
                diff = float(np.mean(np.abs(frame.astype(np.float32) - self._ref_frame)))
                self._visually_stuck = diff < self.frame_diff_threshold
                self._ref_frame = frame.astype(np.float32, copy=True)
                self._visual_elapsed = 0.0
        self._idle_elapsed = self._idle_elapsed + dt if motor_idle or self._visually_stuck else 0.0
        if self._idle_elapsed >= self.idle_timeout_seconds:
            return "travado visualmente" if self._visually_stuck else "ocioso (sem minerar/mover)"
        return None

    def reset(self) -> None:
        self._idle_elapsed = 0.0
        self._visual_elapsed = 0.0
        self._ref_frame = None
        self._visually_stuck = False


class HybridResetController:
    def __init__(self, config: MineResetConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self.clock = clock
        self._timer = TimerResetTrigger(config.interval_seconds)
        self._idle = IdleResetTrigger(config.idle_timeout_seconds, config.frame_diff_threshold,
                                      config.visual_check_interval_seconds)
        self._last_tick: Optional[float] = None
        self._last_reset_at: Optional[float] = None

    def pause(self) -> None:
        self._last_tick = None

    def evaluate(self, frame: np.ndarray, keys: np.ndarray, dx: int, dy: int) -> Optional[str]:
        if not self.config.enabled:
            return None
        now = self.clock()
        if self._last_tick is None:
            self._last_tick = now
            return None
        dt = max(0.0, now - self._last_tick)
        self._last_tick = now
        if self._last_reset_at is not None and now - self._last_reset_at < self.config.cooldown_seconds:
            return None
        return self._timer.update(dt) or self._idle.update(dt, frame, keys, dx, dy)

    def mark_executed(self) -> None:
        self._last_reset_at = self.clock()
        self._timer.reset()
        self._idle.reset()
        self._last_tick = None

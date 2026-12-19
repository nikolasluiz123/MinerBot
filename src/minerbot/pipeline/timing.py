"""Cadência de loops em tempo real."""
import time


class LoopPacer:
    def __init__(self, fps: int, clock=time.perf_counter, sleeper=time.sleep) -> None:
        self.interval = 1.0 / max(1, fps)
        self._clock = clock
        self._sleep = sleeper
        self._started = 0.0

    def tick(self) -> None:
        self._started = self._clock()

    def sleep_remaining(self) -> None:
        remaining = self.interval - (self._clock() - self._started)
        if remaining > 0:
            self._sleep(remaining)

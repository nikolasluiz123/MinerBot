import numpy as np

from minerbot.models.domain import MineResetConfig
from minerbot.pipeline.reset_policy import HybridResetController, IdleResetTrigger, TimerResetTrigger


def test_timer_trigger_fires_after_active_interval():
    trigger = TimerResetTrigger(2)
    assert trigger.update(1) is None
    assert trigger.update(1) == "timer (2s)"


def test_idle_trigger_fires_when_not_mining_and_not_moving():
    trigger = IdleResetTrigger(2, 3, 0.5)
    keys = np.zeros(7, dtype=np.uint8)
    assert trigger.update(1, np.zeros((4, 4), dtype=np.uint8), keys, 0, 0) is None
    assert trigger.update(1, np.full((4, 4), 255, dtype=np.uint8), keys, 0, 0) == "ocioso (sem minerar/mover)"


def test_idle_trigger_fires_when_visually_stuck_even_if_mining():
    trigger = IdleResetTrigger(1, 3, 0.5)
    frame, keys = np.zeros((4, 4), dtype=np.uint8), np.ones(7, dtype=np.uint8)
    assert trigger.update(0.5, frame, keys, 0, 0) is None
    assert trigger.update(0.5, frame, keys, 0, 0) is None
    assert trigger.update(0.5, frame, keys, 0, 0) == "travado visualmente"


def test_idle_trigger_resets_when_mining_with_visual_change():
    trigger = IdleResetTrigger(2, 1, 0.5)
    keys = np.ones(7, dtype=np.uint8)
    for value in range(8):
        assert trigger.update(0.5, np.full((4, 4), value * 10, dtype=np.uint8), keys, 0, 0) is None
    assert trigger._idle_elapsed == 0


def test_hybrid_controller_respects_cooldown_and_pause():
    now = [0.0]
    controller = HybridResetController(MineResetConfig(enabled=True, interval_seconds=2,
        idle_timeout_seconds=100, cooldown_seconds=3), clock=lambda: now[0])
    frame, keys = np.zeros((2, 2)), np.ones(7)
    assert controller.evaluate(frame, keys, 0, 0) is None
    now[0] = 1
    assert controller.evaluate(frame, keys, 0, 0) is None
    controller.pause()
    now[0] = 100
    assert controller.evaluate(frame, keys, 0, 0) is None
    now[0] = 101
    assert controller.evaluate(frame, keys, 0, 0) == "timer (2s)"
    controller.mark_executed()
    now[0] = 102
    assert controller.evaluate(frame, keys, 0, 0) is None
    now[0] = 103
    assert controller.evaluate(frame, keys, 0, 0) is None
    now[0] = 104
    assert controller.evaluate(frame, keys, 0, 0) is None
    now[0] = 105
    assert controller.evaluate(frame, keys, 0, 0) == "timer (2s)"


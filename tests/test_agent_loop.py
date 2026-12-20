from types import SimpleNamespace

import numpy as np

from minerbot.capture.keyboard import VK_F8
from minerbot.pipeline.agent_loop import AgentLoop


def test_wait_post_reset_stops_immediately_on_f8():
    sleeps = []
    loop = AgentLoop(
        hotkey_reader=lambda key: key == VK_F8,
        focus_checker=lambda: True,
        key_reader=lambda: [],
        action_policy=None,
        sleeper=sleeps.append,
    )
    assert loop._wait_post_reset(2.0) is True
    assert sleeps == []


class _Pacer:
    def __init__(self, fps):
        pass

    def tick(self):
        pass

    def sleep_remaining(self):
        pass


class _Capturer:
    def grab(self):
        return np.zeros((2, 2), dtype=np.uint8)


class _Sender:
    def __init__(self):
        self.events = []

    def apply_keys(self, keys):
        self.events.append("apply")

    def send_mouse_move(self, dx, dy):
        self.events.append("move")

    def release_all(self):
        self.events.append("release")

    def send_chat_command(self, command):
        self.events.append("chat")


class _Policy:
    def __init__(self):
        self.hidden_inputs = []
        self.hidden_state = object()

    def predict(self, model, frame, hidden, device, cfg, threshold):
        self.hidden_inputs.append(hidden)
        return np.zeros(7), 0, 0, self.hidden_state


class _ResetController:
    config = SimpleNamespace(command="/reset", post_reset_delay_seconds=0)

    def __init__(self, reason=None):
        self.reason = reason
        self.evaluations = 0
        self.pauses = 0

    def evaluate(self, *args):
        self.evaluations += 1
        return self.reason if self.evaluations == 1 else None

    def pause(self):
        self.pauses += 1

    def mark_executed(self):
        pass


def _run_loop(*, hotkeys, f9_hotkeys=(), focus=True, collector=None, reset=None, policy=None, sender=None):
    hotkey_values = iter(hotkeys)
    f9_values = iter(f9_hotkeys)

    def read_hotkey(key):
        if key == VK_F8:
            return next(hotkey_values, True)
        return next(f9_values, False)

    policy = policy or _Policy()
    sender = sender or _Sender()
    loop = AgentLoop(read_hotkey, lambda: focus, lambda: [], policy,
                     pacer_factory=_Pacer, sleeper=lambda _: None)
    loop.run(None, SimpleNamespace(fps=20), None, _Capturer(), sender, collector,
             True, 0.5, None, reset_controller=reset)
    return policy, sender


def test_reset_releases_before_chat_and_clears_hidden_state():
    reset = _ResetController("timer (1s)")
    policy, sender = _run_loop(hotkeys=[False, False, False, True], reset=reset)
    assert sender.events.index("release") < sender.events.index("chat")
    assert policy.hidden_inputs == [None, None]


def test_reset_is_not_evaluated_without_focus():
    reset = _ResetController("timer (1s)")
    _run_loop(hotkeys=[False, True], focus=False, reset=reset)
    assert reset.pauses == 1
    assert reset.evaluations == 0


def test_reset_is_not_evaluated_during_dagger_correction():
    reset = _ResetController("timer (1s)")
    collector = SimpleNamespace(discard_mouse_delta=lambda: None,
                                record_frame=lambda *args: None)
    _run_loop(hotkeys=[False, True], f9_hotkeys=[True], collector=collector, reset=reset)
    assert reset.pauses == 1
    assert reset.evaluations == 0


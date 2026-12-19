from minerbot.pipeline.buffer import DiscardRingBuffer
from minerbot.pipeline.hotkeys import HotkeyEdgeDetector
from minerbot.pipeline.coverage import CoverageAnalyzer
from minerbot.ml.early_stopping import EarlyStopping


def test_discard_ring_buffer_preserves_recent_window():
    buffer = DiscardRingBuffer[int](2)
    assert buffer.push(1) is None
    assert buffer.push(2) is None
    assert buffer.push(3) == 1
    assert buffer.drain() == [2, 3]


def test_hotkey_edge_detector_only_reports_rising_edge():
    edges = HotkeyEdgeDetector()
    assert not edges.just_pressed(1, False)
    assert edges.just_pressed(1, True)
    assert not edges.just_pressed(1, True)
    assert not edges.just_pressed(1, False)
    assert edges.just_pressed(1, True)


def test_early_stopping_tracks_improvements_and_patience():
    stopping = EarlyStopping()
    assert stopping.update(1.0, 1)
    assert not stopping.update(1.1, 2)
    assert stopping.should_stop(1)
    assert stopping.best_epoch == 1


def test_coverage_summarizes_only_recorded_sessions():
    from minerbot.models.domain import RunStage, SessionKind, SessionState

    session = SessionState(name="mina_10_20_1", kind=SessionKind.SESSAO,
                           stage=RunStage.RECORDED, frame_count=30, duration_seconds=1.5)
    summary = CoverageAnalyzer().summarize([session])
    assert summary["10_20"] == {"sessions": 1, "frames": 30, "seconds": 1.5}


def test_metrics_accumulator_reports_perfect_predictions():
    import numpy as np
    from minerbot.ml.metrics import MetricsAccumulator

    keys = np.zeros((2, 7), dtype=np.uint8)
    mx = np.zeros(2, dtype=np.int64)
    my = np.zeros(2, dtype=np.int64)
    metrics = MetricsAccumulator()
    metrics.add_batch("sessao:mina_10_20", keys, keys, mx, mx, my, my)
    report = metrics.report()
    assert report["total_samples"] == 2
    assert report["mouse_x_acc"] == report["mouse_y_acc"] == 1.0
    assert report["session_metrics"]["sessao:mina_10_20"]["samples"] == 2.0


def test_session_selector_resolves_names_and_rejects_ambiguous_names(tmp_path):
    import pytest
    from minerbot.ml.session_selector import SessionSelector

    sessions = [("sessao:repeticao", tmp_path / "a.h5"),
                ("correcao:repeticao", tmp_path / "b.h5")]
    selector = SessionSelector()
    with pytest.raises(ValueError, match="ambígua"):
        selector.select(sessions, ["repeticao"], None, 0.2, 42)
    assert selector.select(sessions, ["sessao:repeticao"], None, 0.2, 42) == [sessions[0]]


def test_session_recorder_runs_with_fakes_and_persists_result(tmp_path):
    import numpy as np
    from minerbot.infrastructure.session_repo import SessionRepository
    from minerbot.infrastructure.workspace import WorkspaceManager
    from minerbot.models.domain import RunStage
    from minerbot.pipeline.recorder import SessionRecorder

    class Capturer:
        def __init__(self, *_): self.frames = 0
        def start(self): pass
        def grab(self):
            self.frames += 1
            return np.zeros((2, 2, 3), dtype=np.uint8)
        def close(self): pass

    class Mouse:
        def start(self): pass
        def consume_delta(self): return 0, 0
        def stop(self): pass

    class Writer:
        instances = []
        def __init__(self, *_): self.items = []; self.__class__.instances.append(self)
        def start(self): pass
        def enqueue(self, *item): self.items.append(item)
        def stop_and_wait(self): return len(self.items)

    class Pacer:
        def __init__(self, *_): pass
        def tick(self): pass
        def sleep_remaining(self): pass

    workspace = WorkspaceManager(tmp_path / "workspace")
    repository = SessionRepository(workspace)
    hotkey_states = iter([False, False, False, True])
    recorder = SessionRecorder(
        workspace, repository, fps=1, discard_seconds=1,
        capturer_factory=Capturer, mouse_tracker_factory=Mouse, writer_factory=Writer,
        key_reader=lambda: np.zeros(7, dtype=np.uint8),
        hotkey_reader=lambda _key: next(hotkey_states), options_reader=lambda: None,
        pacer_factory=Pacer,
    )

    state = recorder.record("fake-session")

    assert state.stage == RunStage.RECORDED
    assert state.frame_count == 1
    assert len(Writer.instances[-1].items) == 1
    assert repository.load("fake-session").frame_count == 1

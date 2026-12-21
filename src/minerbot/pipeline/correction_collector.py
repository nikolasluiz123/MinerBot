"""Ciclo de vida de gravação das intervenções DAgger."""
from datetime import datetime
from minerbot.capture.mouse import RawMouseTracker
from minerbot.infrastructure.mc_options import read_mc_options
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.models.domain import RunStage, SessionKind, SessionState
from minerbot.pipeline.recorder import AsyncH5Writer


class CorrectionCollector:
    def __init__(self, model_name, workspace, session_repository: SessionRepository, cfg, *,
                 writer_factory=AsyncH5Writer, mouse_tracker_factory=RawMouseTracker):
        self.model_name, self.workspace, self.session_repository, self.cfg = model_name, workspace, session_repository, cfg
        self.writer_factory, self.mouse_tracker_factory = writer_factory, mouse_tracker_factory
        self.state = self.writer = self.tracker = None

    def start(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"corr_{self.model_name}_{stamp}"
        path = self.workspace.session_h5_path(name, SessionKind.CORRECAO)
        self.state = SessionState(name=name, kind=SessionKind.CORRECAO,
                                  source_model=self.model_name,
                                  stage=RunStage.RECORDING, fps=self.cfg.fps,
                                  mc_options=read_mc_options())
        self.session_repository.save(self.state)
        self.writer = self.writer_factory(path, self.cfg.frame_width, self.cfg.frame_height)
        self.writer.start()
        self.tracker = self.mouse_tracker_factory()
        self.tracker.start()

    def record_frame(self, frame, keys) -> None:
        dx, dy = self.tracker.consume_delta() if self.tracker else (0, 0)
        if self.writer:
            self.writer.enqueue(frame, keys, dx, dy)

    def discard_mouse_delta(self) -> None:
        if self.tracker:
            self.tracker.consume_delta()

    def stop(self):
        if self.tracker:
            self.tracker.stop()
        if self.writer and self.state:
            count = self.writer.stop_and_wait()
            self.state.frame_count = count
            self.state.duration_seconds = round(count / max(1, self.cfg.fps), 2)
            self.state.stage = RunStage.RECORDED if count > 0 else RunStage.FAILED
            if count == 0:
                self.state.error_message = "Nenhuma correção gravada nesta execução."
            self.session_repository.save(self.state)
        return self.state

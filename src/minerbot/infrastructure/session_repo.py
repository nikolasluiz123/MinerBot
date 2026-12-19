"""Persistência e consultas de estados de sessão."""
from pathlib import Path
from typing import Optional
from minerbot.infrastructure.fs import AtomicFileWriter
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import RunStage, SessionKind, SessionState, utc_now


class SessionRepository:
    def __init__(self, workspace: WorkspaceManager, writer=None) -> None:
        self.workspace = workspace
        self.writer = writer or AtomicFileWriter()

    def save(self, state: SessionState, unlock: bool = False) -> Path:
        current = self.load(state.name, state.kind)
        if not unlock and current and current.stage == RunStage.LOCKED and state.stage != RunStage.LOCKED:
            raise RuntimeError(f"Sessão '{state.name}' está LOCKED durante o treinamento.")
        state.updated_at = utc_now()
        path = self.workspace.session_state_path(state.name, state.kind)
        self.writer.write_text(path, state.model_dump_json(indent=2))
        return path

    def load(self, name: str, kind: SessionKind = SessionKind.SESSAO) -> Optional[SessionState]:
        path = self.workspace.session_state_path(name, kind)
        return SessionState.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    def list(self, include_corrections: bool = True) -> list[SessionState]:
        results = []
        for _, folder in self.workspace.iter_session_dirs(include_corrections):
            path = folder / "state.json"
            if path.exists():
                try:
                    results.append(SessionState.model_validate_json(path.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return results

    def list_recorded_paths(self, include_corrections: bool = True) -> list[tuple[str, Path]]:
        results = []
        for kind, folder in self.workspace.iter_session_dirs(include_corrections):
            state_path, h5_path = folder / "state.json", folder / "frames.h5"
            if not state_path.exists() or not h5_path.exists():
                continue
            try:
                state = SessionState.model_validate_json(state_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if state.stage == RunStage.RECORDED and state.frame_count > 0:
                results.append((f"{kind.value}:{state.name}", h5_path))
        return results

"""Persistência atômica de state.json para sessões e modelos."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import (
    ModelState,
    RunStage,
    SessionKind,
    SessionState,
    utc_now,
)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


class StateStore:
    """Lê, grava e consulta estados de sessões e execuções de treino."""

    def __init__(self, workspace: WorkspaceManager) -> None:
        self.workspace = workspace

    def save_session_state(self, state: SessionState, *, unlock: bool = False) -> Path:
        existing = self.load_session_state(state.name, state.kind)
        if (not unlock and existing is not None and existing.stage == RunStage.LOCKED
                and state.stage != RunStage.LOCKED):
            raise RuntimeError(f"Sessão '{state.name}' está LOCKED durante o treinamento.")
        state.updated_at = utc_now()
        path = self.workspace.session_state_path(state.name, state.kind)
        _atomic_write_text(path, state.model_dump_json(indent=2))
        return path

    def lock_sessions(self, labels: list[str]) -> list[tuple[str, SessionState]]:
        """Marca como LOCKED as sessões labeladas como kind:name, preservando sua etapa."""
        locked: list[tuple[str, SessionState]] = []
        try:
            for label in labels:
                kind_name, name = label.split(":", 1)
                kind = SessionKind(kind_name)
                state = self.load_session_state(name, kind)
                if state is None:
                    raise FileNotFoundError(f"Estado da sessão '{label}' não encontrado.")
                if state.stage == RunStage.LOCKED:
                    raise RuntimeError(f"Sessão '{label}' já está LOCKED.")
                locked.append((label, state.model_copy(deep=True)))
                state.stage = RunStage.LOCKED
                self.save_session_state(state)
        except Exception:
            self.unlock_sessions(locked)
            raise
        return locked

    def unlock_sessions(self, locked: list[tuple[str, SessionState]]) -> None:
        for _, original in locked:
            current = self.load_session_state(original.name, original.kind)
            if current is not None and current.stage == RunStage.LOCKED:
                original.updated_at = utc_now()
                self.save_session_state(original, unlock=True)

    def unlock_named_sessions(self, names: Optional[list[str]] = None) -> list[str]:
        """Unlock all locked sessions, or sessions matching name/kind:name."""
        candidates: list[tuple[str, SessionState]] = []
        for state in self.list_sessions(include_corrections=True):
            if state.stage != RunStage.LOCKED:
                continue
            label = f"{state.kind.value}:{state.name}"
            if names is None or state.name in names or label in names:
                candidates.append((label, state))

        if names is not None:
            found = {state.name for _, state in candidates} | {label for label, _ in candidates}
            missing = [name for name in names if name not in found]
            if missing:
                raise ValueError("Sessão(ões) bloqueada(s) não encontrada(s): " + ", ".join(missing))

        unlocked: list[str] = []
        for label, state in candidates:
            state.stage = RunStage.RECORDED if state.frame_count > 0 else RunStage.RECORDING
            self.save_session_state(state, unlock=True)
            unlocked.append(label)
        return unlocked

    def load_session_state(
        self, name: str, kind: SessionKind = SessionKind.SESSAO
    ) -> Optional[SessionState]:
        path = self.workspace.session_state_path(name, kind)
        if not path.exists():
            return None
        return SessionState.model_validate_json(path.read_text(encoding="utf-8"))

    def save_model_state(self, state: ModelState) -> Path:
        state.updated_at = utc_now()
        path = self.workspace.model_state_path(state.name)
        _atomic_write_text(path, state.model_dump_json(indent=2))
        return path

    def load_model_state(self, name: str) -> Optional[ModelState]:
        path = self.workspace.model_state_path(name)
        if not path.exists():
            return None
        return ModelState.model_validate_json(path.read_text(encoding="utf-8"))

    def list_sessions(self, include_corrections: bool = True) -> list[SessionState]:
        sessions: list[SessionState] = []
        for kind, folder in self.workspace.iter_session_dirs(include_corrections=include_corrections):
            state_path = folder / "state.json"
            if state_path.exists():
                try:
                    sessions.append(
                        SessionState.model_validate_json(state_path.read_text(encoding="utf-8"))
                    )
                except Exception:
                    continue
        return sessions

    def list_recorded_session_paths(self, include_corrections: bool = True) -> list[tuple[str, Path]]:
        paths: list[tuple[str, Path]] = []
        for kind, folder in self.workspace.iter_session_dirs(include_corrections=include_corrections):
            state_path = folder / "state.json"
            h5_path = folder / "frames.h5"
            if not (state_path.exists() and h5_path.exists()):
                continue
            try:
                state = SessionState.model_validate_json(state_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if state.stage == RunStage.RECORDED and state.frame_count > 0:
                label = f"{kind.value}:{state.name}"
                paths.append((label, h5_path))
        return paths

    def list_models(self) -> list[ModelState]:
        models: list[ModelState] = []
        for folder in self.workspace.iter_model_dirs():
            state_path = folder / "state.json"
            if state_path.exists():
                try:
                    models.append(
                        ModelState.model_validate_json(state_path.read_text(encoding="utf-8"))
                    )
                except Exception:
                    continue
        return models

    def list_pending_models(self) -> list[ModelState]:
        pending: list[ModelState] = []
        for model in self.list_models():
            if model.stage in (RunStage.TRAINING, RunStage.INTERRUPTED):
                ckpt = self.workspace.last_checkpoint_path(model.name)
                if ckpt.exists():
                    pending.append(model)
        return pending

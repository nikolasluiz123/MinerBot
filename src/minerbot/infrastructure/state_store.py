"""Compatibilidade para consumidores do antigo StateStore monolítico.

Novos componentes devem depender diretamente dos repositórios e do lock manager.
"""
from pathlib import Path
from typing import Optional

from minerbot.infrastructure.lock_manager import SessionLockManager
from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import ModelState, SessionKind, SessionState


class StateStore:
    """Fachada legada delegando persistência e locks aos componentes atuais."""

    def __init__(self, workspace: WorkspaceManager) -> None:
        self.workspace = workspace
        self.sessions = SessionRepository(workspace)
        self.models = ModelRepository(workspace)
        self.session_locks = SessionLockManager(self.sessions)

    def save_session_state(self, state: SessionState, *, unlock: bool = False) -> Path:
        return self.sessions.save(state, unlock=unlock)

    def load_session_state(self, name: str, kind: SessionKind = SessionKind.SESSAO) -> Optional[SessionState]:
        return self.sessions.load(name, kind)

    def list_sessions(self, include_corrections: bool = True) -> list[SessionState]:
        return self.sessions.list(include_corrections)

    def list_recorded_session_paths(self, include_corrections: bool = True) -> list[tuple[str, Path]]:
        return self.sessions.list_recorded_paths(include_corrections)

    def save_model_state(self, state: ModelState) -> Path:
        return self.models.save(state)

    def load_model_state(self, name: str) -> Optional[ModelState]:
        return self.models.load(name)

    def list_models(self) -> list[ModelState]:
        return self.models.list()

    def list_pending_models(self) -> list[ModelState]:
        return self.models.list_pending()

    def lock_sessions(self, labels: list[str]) -> list[tuple[str, SessionState]]:
        return self.session_locks.lock_sessions(labels)

    def unlock_sessions(self, locked: list[tuple[str, SessionState]]) -> None:
        self.session_locks.unlock_sessions(locked)

    def unlock_named_sessions(self, names: Optional[list[str]] = None) -> list[str]:
        return self.session_locks.unlock_named_sessions(names)

"""Gerenciamento de diretórios do workspace local."""

from __future__ import annotations

import os
from pathlib import Path

from minerbot.models.domain import SessionKind


class WorkspaceManager:
    """Gerencia as pastas de sessões, correções e modelos no workspace."""

    def __init__(self, root: Path | str | None = None) -> None:
        if root is not None:
            self.root = Path(root)
        elif env_root := os.environ.get("MINERBOT_WORKSPACE"):
            self.root = Path(env_root)
        else:
            self.root = Path.cwd() / "workspace"

        self.sessoes_dir = self.root / "sessoes"
        self.correcoes_dir = self.root / "correcoes"
        self.modelos_dir = self.root / "modelos"
        self.ensure_layout()

    def ensure_layout(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.sessoes_dir.mkdir(parents=True, exist_ok=True)
        self.correcoes_dir.mkdir(parents=True, exist_ok=True)
        self.modelos_dir.mkdir(parents=True, exist_ok=True)

    def session_dir(self, name: str, kind: SessionKind = SessionKind.SESSAO) -> Path:
        base = self.correcoes_dir if kind == SessionKind.CORRECAO else self.sessoes_dir
        path = base / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def session_h5_path(self, name: str, kind: SessionKind = SessionKind.SESSAO) -> Path:
        return self.session_dir(name, kind) / "frames.h5"

    def session_state_path(self, name: str, kind: SessionKind = SessionKind.SESSAO) -> Path:
        return self.session_dir(name, kind) / "state.json"

    def model_dir(self, name: str) -> Path:
        path = self.modelos_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def model_state_path(self, name: str) -> Path:
        return self.model_dir(name) / "state.json"

    def best_model_path(self, name: str) -> Path:
        return self.model_dir(name) / "best_model.pt"

    def last_checkpoint_path(self, name: str) -> Path:
        return self.model_dir(name) / "last_checkpoint.pt"

    def iter_session_dirs(self, include_corrections: bool = True) -> list[tuple[SessionKind, Path]]:
        results: list[tuple[SessionKind, Path]] = []
        if self.sessoes_dir.exists():
            for p in sorted(self.sessoes_dir.iterdir()):
                if p.is_dir():
                    results.append((SessionKind.SESSAO, p))
        if include_corrections and self.correcoes_dir.exists():
            for p in sorted(self.correcoes_dir.iterdir()):
                if p.is_dir():
                    results.append((SessionKind.CORRECAO, p))
        return results

    def iter_model_dirs(self) -> list[Path]:
        if not self.modelos_dir.exists():
            return []
        return [p for p in sorted(self.modelos_dir.iterdir()) if p.is_dir()]

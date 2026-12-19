"""Persistência e consultas de estados de modelos."""
from pathlib import Path
from typing import Optional
from minerbot.infrastructure.fs import AtomicFileWriter
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import ModelState, RunStage, utc_now


class ModelRepository:
    def __init__(self, workspace: WorkspaceManager, writer=None) -> None:
        self.workspace = workspace
        self.writer = writer or AtomicFileWriter()

    def save(self, state: ModelState) -> Path:
        state.updated_at = utc_now()
        path = self.workspace.model_state_path(state.name)
        self.writer.write_text(path, state.model_dump_json(indent=2))
        return path

    def load(self, name: str) -> Optional[ModelState]:
        path = self.workspace.model_state_path(name)
        return ModelState.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    def list(self) -> list[ModelState]:
        result = []
        for folder in self.workspace.iter_model_dirs():
            path = folder / "state.json"
            if path.exists():
                try:
                    result.append(ModelState.model_validate_json(path.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return result

    def list_pending(self) -> list[ModelState]:
        return [model for model in self.list()
                if model.stage in (RunStage.TRAINING, RunStage.INTERRUPTED)
                and self.workspace.last_checkpoint_path(model.name).exists()]

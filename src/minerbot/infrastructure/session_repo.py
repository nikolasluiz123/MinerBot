"""Persistência e consultas de estados de sessão."""
from pathlib import Path
import re
from typing import Optional
from minerbot.infrastructure.fs import AtomicFileWriter
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import RunStage, SessionKind, SessionState, utc_now


class SessionRepository:
    def __init__(self, workspace: WorkspaceManager, writer=None, model_repository=None) -> None:
        self.workspace = workspace
        self.writer = writer or AtomicFileWriter()
        self.model_repository = model_repository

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

    def rename_many(self, renames: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Rename sessions by name and update exact labels stored by every model."""
        if not renames:
            raise ValueError("Provide at least one old=new session pair.")
        old_names = [old for old, _ in renames]
        new_names = [new for _, new in renames]
        if len({name.casefold() for name in old_names}) != len(old_names):
            raise ValueError("A session name appears more than once as a rename source.")
        if len({name.casefold() for name in new_names}) != len(new_names):
            raise ValueError("Rename destinations must be unique.")
        for name in old_names + new_names:
            if not name or name in {".", ".."} or Path(name).name != name or re.search(r'[<>:"/\\|?*]', name):
                raise ValueError(f"Invalid session name: '{name}'.")

        all_states = self.list(include_corrections=True)
        by_name: dict[str, list[SessionState]] = {}
        for state in all_states:
            by_name.setdefault(state.name, []).append(state)
        resolved = []
        for old, new in renames:
            matches = by_name.get(old, [])
            if len(matches) != 1:
                raise ValueError(f"Session '{old}' was not found or is ambiguous across session types.")
            state = matches[0]
            if state.stage == RunStage.LOCKED:
                raise ValueError(f"Session '{old}' is LOCKED and cannot be renamed.")
            source = self.workspace.session_dir(state.name, state.kind)
            target = source.with_name(new)
            if target.exists() and target != source:
                raise ValueError(f"A session named '{new}' already exists in this type.")
            resolved.append((state, source, target, old, new))

        if self.model_repository is None:
            raise RuntimeError("Session rename requires a model repository.")
        model_changes = []
        for model in self.model_repository.list():
            changed = False
            for state, _, _, old, new in resolved:
                old_label, new_label = f"{state.kind.value}:{old}", f"{state.kind.value}:{new}"
                for field in ("sessions_used", "training_sessions", "validation_sessions"):
                    values = getattr(model, field)
                    replaced = [new_label if value == old_label else value for value in values]
                    if replaced != values:
                        setattr(model, field, replaced)
                        changed = True
            if changed:
                model_changes.append(model)

        # Stage all directories first so batch renames can safely exchange names.
        staged = []
        try:
            for state, source, target, old, new in resolved:
                temp = source.with_name(f".rename-tmp-{state.kind.value}-{old}")
                if temp.exists():
                    raise ValueError(f"Temporary rename path already exists: '{temp.name}'.")
                source.rename(temp)
                staged.append((state, source, target, temp, old, new))
            for state, source, target, temp, old, new in staged:
                temp.rename(target)
                state.name = new
                self.save(state)
            for model in model_changes:
                self.model_repository.save(model)
        except Exception:
            for state, source, target, temp, old, new in reversed(staged):
                current = target if target.exists() else temp
                if current.exists() and not source.exists():
                    current.rename(source)
            raise
        return [(old, new) for _, _, _, old, new in resolved]

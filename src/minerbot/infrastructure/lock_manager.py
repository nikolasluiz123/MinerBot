"""Gerenciamento contextual dos locks das sessões."""
from contextlib import contextmanager
from minerbot.models.domain import RunStage, SessionKind, SessionState, utc_now


class SessionLockManager:
    def __init__(self, sessions) -> None:
        self.sessions = sessions

    @contextmanager
    def lock(self, labels: list[str]):
        locked = self.lock_sessions(labels)
        try:
            yield locked
        finally:
            self.unlock_sessions(locked)

    def lock_sessions(self, labels: list[str]) -> list[tuple[str, SessionState]]:
        locked = []
        try:
            for label in labels:
                kind_name, name = label.split(":", 1)
                state = self.sessions.load(name, SessionKind(kind_name))
                if state is None:
                    raise FileNotFoundError(f"Estado da sessão '{label}' não encontrado.")
                if state.stage == RunStage.LOCKED:
                    raise RuntimeError(f"Sessão '{label}' já está LOCKED.")
                locked.append((label, state.model_copy(deep=True)))
                state.stage = RunStage.LOCKED
                self.sessions.save(state)
        except Exception:
            self.unlock_sessions(locked)
            raise
        return locked

    def unlock_sessions(self, locked: list[tuple[str, SessionState]]) -> None:
        for _, original in locked:
            current = self.sessions.load(original.name, original.kind)
            if current is not None and current.stage == RunStage.LOCKED:
                original.updated_at = utc_now()
                self.sessions.save(original, unlock=True)

    def unlock_named_sessions(self, names=None):
        candidates = []
        for state in self.sessions.list(include_corrections=True):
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
        unlocked = []
        for label, state in candidates:
            state.stage = RunStage.RECORDED if state.frame_count > 0 else RunStage.RECORDING
            self.sessions.save(state, unlock=True)
            unlocked.append(label)
        return unlocked

"""Resolução e validação das sessões solicitadas para avaliação."""
from pathlib import Path
from minerbot.ml.dataset import split_sessions_by_name


class SessionSelector:
    def select(self, sessions: list[tuple[str, Path]], requested: list[str] | None,
               validation_sessions: list[str] | None, val_split: float, seed: int):
        if requested is not None:
            available = {label: path for label, path in sessions}
            selected, errors = [], []
            for name in requested:
                matches = [(label, path) for label, path in sessions
                           if label == name or label.split(":", 1)[-1] == name]
                if len(matches) == 1:
                    selected.append(matches[0])
                elif not matches:
                    errors.append(f"'{name}' não encontrada")
                else:
                    errors.append(f"'{name}' é ambígua; use o identificador completo: "
                                  + ", ".join(label for label, _ in matches))
            if errors:
                raise ValueError("Sessão(ões) inválida(s): " + "; ".join(errors)
                                 + ". Sessões disponíveis: " + ", ".join(available))
            return list(dict(selected).items())
        if validation_sessions:
            fixed = set(validation_sessions)
            return [(label, path) for label, path in sessions if label in fixed]
        return split_sessions_by_name(sessions, val_split=val_split, seed=seed)[1]

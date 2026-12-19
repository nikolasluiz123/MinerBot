"""Divisão de sessões com salt estável por nome do modelo."""
import hashlib
from pathlib import Path
from minerbot.ml.dataset import split_sessions_by_name


class SessionSplitter:
    def split(self, sessions: list[tuple[str, Path]], model_name: str, seed: int,
              val_split: float, prior_validation_sets=()):
        salt = int.from_bytes(hashlib.sha256(model_name.encode("utf-8")).digest()[:4], "big")
        split_seed = (seed + salt) % (2**32)
        prior = set(prior_validation_sets)
        for _ in range(10_000):
            train, validation = split_sessions_by_name(sessions, val_split=val_split, seed=split_seed)
            if frozenset(label for label, _ in validation) not in prior:
                return train, validation, split_seed
            split_seed = (split_seed + 1) % (2**32)
        raise RuntimeError("Não foi possível formar um conjunto de validação diferente dos modelos anteriores. Grave mais sessões ou ajuste --val-split.")

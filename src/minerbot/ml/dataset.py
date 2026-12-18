"""Dataset PyTorch com janelamento temporal, split por sessão e discretização de mouse."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from minerbot.models.domain import (
    MOUSE_X_BUCKETS,
    MOUSE_Y_BUCKETS,
    NUM_MOUSE_X,
    NUM_MOUSE_Y,
    SEQUENCE_LENGTH,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def discretize_value(value: int | float, buckets: Sequence[int]) -> int:
    """Mapeia um deslocamento contínuo para o índice do bucket mais próximo."""
    arr = np.asarray(buckets, dtype=np.float32)
    return int(np.argmin(np.abs(arr - float(value))))


def discretize_mouse(dx: int | float, dy: int | float) -> tuple[int, int]:
    """Retorna os índices de classe (bucket_x, bucket_y)."""
    return discretize_value(dx, MOUSE_X_BUCKETS), discretize_value(dy, MOUSE_Y_BUCKETS)


def normalize_frames_batch(frames_uint8: np.ndarray) -> torch.Tensor:
    """Converte frames (T, H, W, 3) uint8 em tensor (T, 3, H, W) normalizado para ImageNet."""
    arr = np.transpose(frames_uint8, (0, 3, 1, 2)).astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr))


def normalize_single_frame(frame_uint8: np.ndarray) -> torch.Tensor:
    """Converte frame único (H, W, 3) uint8 em tensor (1, 3, H, W) normalizado para ImageNet."""
    return normalize_frames_batch(frame_uint8[None, ...])


def split_sessions_by_name(
    sessions: list[tuple[str, Path]],
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Divide sessões inteiras em treino e validação (sem data leakage entre frames)."""
    if not sessions:
        return [], []
    if len(sessions) == 1:
        # Não reutilize a mesma sessão nos dois lados: isso mascara generalização.
        return list(sessions), []

    items = list(sessions)
    rng = random.Random(seed)
    rng.shuffle(items)

    val_count = max(1, int(round(len(items) * val_split)))
    if val_count >= len(items):
        val_count = len(items) - 1

    val_sessions = items[:val_count]
    train_sessions = items[val_count:]
    return train_sessions, val_sessions


def session_range(name: str) -> str:
    """Extrai o range antes do sufixo numérico opcional de repetição."""
    match = re.search(r"_(\d+)_(\d+)(?:_\d+)?$", name)
    return f"{match.group(1)}_{match.group(2)}" if match else "sem range"


class MiningSequenceDataset(Dataset):
    """Dataset de sequências temporais contínuas (T frames) lidas de arquivos HDF5."""

    def __init__(
        self,
        session_paths: Sequence[Path],
        sequence_length: int = SEQUENCE_LENGTH,
        stride: int = 1,
        session_is_correction: Sequence[bool] | None = None,
        correction_weight: float = 4.0,
        augment: bool = False,
        horizontal_flip_prob: float = 0.5,
        drop_idle_windows: bool = True,
    ) -> None:
        self.session_paths = [Path(p) for p in session_paths]
        self.sequence_length = sequence_length
        self.stride = max(1, stride)
        self.augment = augment
        self.horizontal_flip_prob = horizontal_flip_prob
        self._index: list[tuple[int, int]] = []
        self.sample_weights: list[float] = []
        self._handles: dict[int, h5py.File] = {}

        for sess_idx, h5_path in enumerate(self.session_paths):
            with h5py.File(h5_path, "r") as f:
                n_frames = int(f["frames"].shape[0])
                keys = f["keys"][:]
                dx = f["mouse_dx"][:]
                dy = f["mouse_dy"][:]
            is_correction = bool(session_is_correction and session_is_correction[sess_idx])
            if n_frames >= self.sequence_length:
                for start in range(0, n_frames - self.sequence_length + 1, self.stride):
                    end = start + self.sequence_length
                    idle = not keys[start:end].any() and np.all(np.abs(dx[start:end]) + np.abs(dy[start:end]) < 2)
                    if drop_idle_windows and idle:
                        continue
                    self._index.append((sess_idx, start))
                    self.sample_weights.append(correction_weight if is_correction else 1.0)

    def __len__(self) -> int:
        return len(self._index)

    def _get_file(self, sess_idx: int) -> h5py.File:
        handle = self._handles.get(sess_idx)
        if handle is None or not handle.id.valid:
            handle = h5py.File(self.session_paths[sess_idx], "r")
            self._handles[sess_idx] = handle
        return handle

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sess_idx, start = self._index[idx]
        end = start + self.sequence_length
        f = self._get_file(sess_idx)

        frames_np = f["frames"][start:end]
        keys_np = f["keys"][start:end]
        dx_np = f["mouse_dx"][start:end]
        dy_np = f["mouse_dy"][start:end]

        if self.augment and random.random() < self.horizontal_flip_prob:
            frames_np = frames_np[:, :, ::-1, :].copy()
            keys_np[:, [1, 3]] = keys_np[:, [3, 1]]
            dx_np = -dx_np

        frames_t = normalize_frames_batch(frames_np)
        keys_t = torch.from_numpy(keys_np.astype(np.float32))
        mx_t = torch.tensor(
            [discretize_value(v, MOUSE_X_BUCKETS) for v in dx_np],
            dtype=torch.long,
        )
        my_t = torch.tensor(
            [discretize_value(v, MOUSE_Y_BUCKETS) for v in dy_np],
            dtype=torch.long,
        )
        return frames_t, keys_t, mx_t, my_t

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self) -> None:
        self.close()


def compute_mouse_class_weights(
    session_paths: Sequence[Path],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula pesos inversos suavizados para os buckets de mouse X e Y."""
    counts_x = np.ones(NUM_MOUSE_X, dtype=np.float64)
    counts_y = np.ones(NUM_MOUSE_Y, dtype=np.float64)

    for path in session_paths:
        with h5py.File(path, "r") as f:
            dx_arr = f["mouse_dx"][:]
            dy_arr = f["mouse_dy"][:]
        for v in dx_arr:
            counts_x[discretize_value(v, MOUSE_X_BUCKETS)] += 1.0
        for v in dy_arr:
            counts_y[discretize_value(v, MOUSE_Y_BUCKETS)] += 1.0

    weights_x = np.sqrt(counts_x.sum() / (NUM_MOUSE_X * counts_x))
    weights_y = np.sqrt(counts_y.sum() / (NUM_MOUSE_Y * counts_y))

    weights_x = np.clip(weights_x / weights_x.mean(), 0.25, 4.0)
    weights_y = np.clip(weights_y / weights_y.mean(), 0.25, 4.0)
    return (
        torch.tensor(weights_x, dtype=torch.float32),
        torch.tensor(weights_y, dtype=torch.float32),
    )


def compute_key_pos_weights(session_paths: Sequence[Path]) -> torch.Tensor:
    """Calcula pesos positivos por tecla para compensar ações raras."""
    from minerbot.models.domain import KEY_NAMES, NUM_KEYS

    positives = np.zeros(NUM_KEYS, dtype=np.float64)
    total = 0
    for path in session_paths:
        with h5py.File(path, "r") as f:
            keys = f["keys"][:]
        positives += (keys > 0).sum(axis=0)
        total += len(keys)
    negatives = total - positives
    weights = np.divide(negatives, positives, out=np.full_like(positives, 5.0), where=positives > 0)
    return torch.tensor(np.clip(weights, 0.5, 5.0), dtype=torch.float32)

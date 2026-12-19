"""Validação offline (F1-score e acurácia) e replay visual com HUD OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.dataset import (
    MiningSequenceDataset,
)
from minerbot.ml.checkpoint import CheckpointManager
from minerbot.ml.session_selector import SessionSelector
from minerbot.ml.model import MinerNet
from minerbot.ml.metrics import MetricsAccumulator
from minerbot.models.domain import (
    KEY_NAMES,
    MOUSE_X_BUCKETS,
    MOUSE_Y_BUCKETS,
    NUM_KEYS,
    PipelineConfig,
)


@dataclass
class ValidationReport:
    model_name: str
    sessions_evaluated: list[str]
    key_f1: dict[str, float]
    mean_key_f1: float
    mouse_x_acc: float
    mouse_y_acc: float
    total_samples: int
    session_metrics: dict[str, dict[str, float]]
    mouse_x_mae: float
    mouse_y_mae: float


def load_trained_model(
    model_name: str,
    workspace: WorkspaceManager,
    model_repository: ModelRepository,
    device: Optional[torch.device] = None,
) -> tuple[MinerNet, PipelineConfig, torch.device]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_path = workspace.best_model_path(model_name)
    if not best_path.exists():
        raise FileNotFoundError(f"Checkpoint '{best_path}' não encontrado.")

    ckpt = CheckpointManager(map_location=dev).load(best_path)
    state = model_repository.load(model_name)
    if state is not None:
        cfg = state.config
    elif "config" in ckpt:
        cfg = PipelineConfig.model_validate(ckpt["config"])
    else:
        cfg = PipelineConfig()

    model = CheckpointManager(map_location=dev).create_model(ckpt, cfg, dev)
    return model, cfg, dev


class ModelEvaluator:
    """Avalia sessões escolhidas com colaboradores substituíveis em testes."""
    def __init__(self, model_loader=load_trained_model, session_selector=None,
                 metrics_factory=MetricsAccumulator, dataset_factory=MiningSequenceDataset):
        self.model_loader = model_loader
        self.session_selector = session_selector or SessionSelector()
        self.metrics_factory = metrics_factory
        self.dataset_factory = dataset_factory

    @torch.inference_mode()
    def evaluate(
        self,
        model_name: str,
        workspace: WorkspaceManager,
        session_repository: SessionRepository,
        model_repository: ModelRepository,
        key_threshold: float = 0.5,
        session_names: Optional[list[str]] = None,
    ) -> ValidationReport:
        """Calcula F1-score por tecla e acurácia dos buckets de mouse nas sessões de validação."""
        model, cfg, device = self.model_loader(model_name, workspace, model_repository)
        sessions = session_repository.list_recorded_paths(include_corrections=True)
        if not sessions:
            raise RuntimeError("Nenhuma sessão gravada encontrada para validação.")

        model_state = model_repository.load(model_name)
        val_items = self.session_selector.select(
            sessions, session_names,
            model_state.validation_sessions if model_state else None,
            cfg.val_split, cfg.seed,
        )
        val_paths = [p for _, p in val_items]
        val_names = [label for label, _ in val_items]

        if not val_paths:
            raise RuntimeError("Não há sessões fixas de validação disponíveis para este modelo.")
        has_windows = False
        for path in val_paths:
            check_ds = self.dataset_factory([path], sequence_length=cfg.sequence_length, stride=cfg.sequence_length)
            has_windows = has_windows or len(check_ds) > 0
            check_ds.close()
        if not has_windows:
            raise RuntimeError("Sessões de validação insuficientes para o janelamento configurado.")

        metrics = self.metrics_factory()
        for label, path in val_items:
            ds = self.dataset_factory([path], sequence_length=cfg.sequence_length, stride=cfg.sequence_length)
            loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
            try:
                for frames, keys_y, mx_y, my_y in loader:
                    frames = frames.to(device)
                    lk, lmx, lmy, _ = model(frames)

                    pred_keys = (torch.sigmoid(lk) >= key_threshold).cpu().numpy().reshape(-1, NUM_KEYS)
                    true_keys = (keys_y >= 0.5).numpy().reshape(-1, NUM_KEYS)

                    pred_mx = lmx.argmax(dim=-1).cpu().numpy().reshape(-1)
                    true_mx = mx_y.numpy().reshape(-1)
                    pred_my = lmy.argmax(dim=-1).cpu().numpy().reshape(-1)
                    true_my = my_y.numpy().reshape(-1)

                    metrics.add_batch(label, pred_keys, true_keys, pred_mx, true_mx, pred_my, true_my)
            finally:
                ds.close()
        summary = metrics.report()
        return ValidationReport(
            model_name=model_name,
            sessions_evaluated=val_names,
            **summary,
        )

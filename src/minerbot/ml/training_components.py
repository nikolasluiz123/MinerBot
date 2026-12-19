"""Construção isolada de datasets, loaders e componentes de otimização."""
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from minerbot.ml.dataset import (MiningSequenceDataset, compute_key_pos_weights,
    compute_mouse_class_weights)
from minerbot.ml.early_stopping import EarlyStopping
from minerbot.ml.model import MinerNet
from minerbot.ml.summary import DatasetSummaryBuilder
from minerbot.models.domain import ModelState, RunStage


@dataclass
class TrainingData:
    train_dataset: MiningSequenceDataset
    validation_dataset: MiningSequenceDataset
    train_loader: DataLoader
    validation_loader: DataLoader
    key_criterion: nn.Module
    mouse_x_criterion: nn.Module
    mouse_y_criterion: nn.Module

    def close(self):
        self.train_dataset.close()
        self.validation_dataset.close()


@dataclass
class TrainingModel:
    model: MinerNet
    optimizer: torch.optim.Optimizer
    scheduler: object
    scaler: torch.amp.GradScaler
    amp_enabled: bool
    start_epoch: int
    stopping: EarlyStopping


class TrainingDataBuilder:
    def __init__(self, dataset_factory=MiningSequenceDataset, summary_builder=None):
        self.dataset_factory = dataset_factory
        self.summary_builder = summary_builder or DatasetSummaryBuilder()

    def build(self, state: ModelState, train_items, validation_items, train_paths,
              validation_paths, device, model_repository) -> TrainingData:
        cfg = state.config
        train_ds = self.dataset_factory(train_paths, sequence_length=cfg.sequence_length,
            stride=1, session_is_correction=[label.startswith("correcao:") for label, _ in train_items],
            correction_weight=cfg.correction_weight, augment=True,
            horizontal_flip_prob=cfg.horizontal_flip_prob)
        val_ds = self.dataset_factory(validation_paths, sequence_length=cfg.sequence_length,
            stride=2, drop_idle_windows=False)
        if not len(train_ds) or not len(val_ds):
            train_ds.close()
            val_ds.close()
            state.stage = RunStage.FAILED
            if not len(train_ds):
                state.error_message = f"Sessões curtas demais para sequence_length={cfg.sequence_length}."
            else:
                state.error_message = ("As sessões reservadas para validação precisam ter pelo menos "
                                       f"{cfg.sequence_length} frames cada.")
            model_repository.save(state)
            raise RuntimeError(state.error_message)
        state.dataset_summary = self.summary_builder.build(
            train_items, validation_items, train_ds, val_ds, cfg.sequence_length)
        model_repository.save(state)
        pin_memory = device.type == "cuda"
        sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
            num_workers=4, pin_memory=pin_memory, persistent_workers=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=0, pin_memory=pin_memory)
        weights_x, weights_y = compute_mouse_class_weights(train_paths)
        key_weights = compute_key_pos_weights(train_paths)
        key_criterion = nn.BCEWithLogitsLoss(pos_weight=key_weights.to(device))
        x_criterion = nn.CrossEntropyLoss(weight=weights_x.to(device), label_smoothing=0.05)
        y_criterion = nn.CrossEntropyLoss(weight=weights_y.to(device), label_smoothing=0.05)
        return TrainingData(train_ds, val_ds, train_loader, val_loader,
                            key_criterion, x_criterion, y_criterion)


class TrainingModelBuilder:
    def __init__(self, early_stopping_factory=EarlyStopping):
        self.early_stopping_factory = early_stopping_factory

    def build(self, cfg, device, resume_ckpt, init_weights) -> TrainingModel:
        model = MinerNet(backbone=cfg.backbone,
            pretrained=cfg.pretrained if resume_ckpt is None and init_weights is None else False,
            frame_width=cfg.frame_width, frame_height=cfg.frame_height).to(device)
        if init_weights is not None:
            model.load_state_dict(init_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                      weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        stopping = self.early_stopping_factory()
        start_epoch = 0
        if resume_ckpt is not None:
            model.load_state_dict(resume_ckpt["model_state_dict"])
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in resume_ckpt:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            start_epoch = int(resume_ckpt.get("epoch", 0))
            stopping = self.early_stopping_factory(
                float(resume_ckpt.get("best_val_loss", float("inf"))),
                resume_ckpt.get("best_epoch"),
                int(resume_ckpt.get("epochs_without_improvement", 0)))
        return TrainingModel(model, optimizer, scheduler, scaler,
                             cfg.use_amp and device.type == "cuda", start_epoch, stopping)

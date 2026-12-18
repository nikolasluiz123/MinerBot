"""Engine de treinamento, retomada (checkpoints) e fine-tuning (DAgger)."""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from minerbot.infrastructure.mc_options import read_mc_options
from minerbot.infrastructure.state_store import StateStore
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.dataset import (
    MiningSequenceDataset,
    compute_key_pos_weights,
    compute_mouse_class_weights,
    split_sessions_by_name,
)
from minerbot.ml.model import MinerNet
from minerbot.models.domain import (
    ModelState,
    NUM_MOUSE_X,
    NUM_MOUSE_Y,
    PipelineConfig,
    RunStage,
)

EpochCallback = Callable[[int, int, float, float, float], None]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_checkpoint_weights(path: Path, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


class Trainer:
    """Gerencia o treinamento, retomada e fine-tuning do MinerNet."""

    def __init__(self, workspace: WorkspaceManager, state_store: StateStore) -> None:
        self.workspace = workspace
        self.state_store = state_store
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train_new(
        self,
        model_name: str,
        config: Optional[PipelineConfig] = None,
        parent_model: Optional[str] = None,
        on_epoch_end: Optional[EpochCallback] = None,
    ) -> ModelState:
        cfg = config or PipelineConfig()
        sessions = self.state_store.list_recorded_session_paths(include_corrections=True)
        if not sessions:
            raise RuntimeError(
                "Nenhuma sessão gravada (RECORDED) encontrada no workspace. "
                "Execute 'minerbot gravar' primeiro."
            )

        # Split reproduzível e próprio deste modelo; evita repetir um conjunto anterior.
        name_salt = int.from_bytes(hashlib.sha256(model_name.encode("utf-8")).digest()[:4], "big")
        split_seed = (cfg.seed + name_salt) % (2**32)
        prior_validation_sets = {
            frozenset(model.validation_sessions)
            for model in self.state_store.list_models()
            if model.validation_sessions
        }
        corrections = [(label, path) for label, path in sessions if label.startswith("correcao:")]
        gameplay = [(label, path) for label, path in sessions if not label.startswith("correcao:")]
        for _ in range(10_000):
            train_items, val_items = split_sessions_by_name(
                gameplay, val_split=cfg.val_split, seed=split_seed
            )
            train_items.extend(corrections)
            if frozenset(label for label, _ in val_items) not in prior_validation_sets:
                break
            split_seed = (split_seed + 1) % (2**32)
        else:
            raise RuntimeError(
                "Não foi possível formar um conjunto de validação diferente dos modelos anteriores. "
                "Grave mais sessões ou ajuste --val-split."
            )
        if not val_items:
            raise RuntimeError(
                "Validação por sessão exige pelo menos duas sessões gravadas. "
                "Grave outra sessão antes de treinar para evitar avaliar nos próprios dados de treino."
            )
        if not train_items:
            raise RuntimeError("Nenhuma sessão de treino disponível fora do conjunto fixo de validação.")

        state = ModelState(
            name=model_name,
            stage=RunStage.TRAINING,
            config=cfg,
            current_epoch=0,
            total_epochs=cfg.epochs,
            sessions_used=[label for label, _ in sessions],
            training_sessions=[label for label, _ in train_items],
            validation_sessions=[label for label, _ in val_items],
            split_seed=split_seed,
            parent_model=parent_model,
            mc_options=read_mc_options(),
        )
        locked = self.state_store.lock_sessions([label for label, _ in sessions])
        try:
            self.state_store.save_model_state(state)

            init_weights: Optional[dict] = None
            if parent_model is not None:
                best_parent = self.workspace.best_model_path(parent_model)
                if not best_parent.exists():
                    raise FileNotFoundError(f"Modelo pai '{parent_model}' não possui best_model.pt.")
                ckpt = _load_checkpoint_weights(best_parent, self.device)
                init_weights = ckpt.get("model_state_dict", ckpt)

            return self._run_training_loop(
                state=state,
                sessions=sessions,
                resume_ckpt=None,
                init_weights=init_weights,
                on_epoch_end=on_epoch_end,
            )
        finally:
            self.state_store.unlock_sessions(locked)

    def resume(
        self,
        model_name: str,
        on_epoch_end: Optional[EpochCallback] = None,
    ) -> ModelState:
        state = self.state_store.load_model_state(model_name)
        if state is None:
            raise FileNotFoundError(f"Modelo '{model_name}' não encontrado.")
        ckpt_path = self.workspace.last_checkpoint_path(model_name)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint '{ckpt_path}' não encontrado para retomada.")

        sessions = self.state_store.list_recorded_session_paths(include_corrections=True)
        if not sessions:
            raise RuntimeError("Nenhuma sessão gravada encontrada para retomar o treino.")

        locked = self.state_store.lock_sessions([label for label, _ in sessions])
        try:
            ckpt = _load_checkpoint_weights(ckpt_path, self.device)
            state.stage = RunStage.TRAINING
            state.error_message = None
            self.state_store.save_model_state(state)

            return self._run_training_loop(
                state=state,
                sessions=sessions,
                resume_ckpt=ckpt,
                init_weights=None,
                on_epoch_end=on_epoch_end,
            )
        finally:
            self.state_store.unlock_sessions(locked)

    def _run_training_loop(
        self,
        state: ModelState,
        sessions: list[tuple[str, Path]],
        resume_ckpt: Optional[dict],
        init_weights: Optional[dict],
        on_epoch_end: Optional[EpochCallback],
    ) -> ModelState:
        cfg = state.config
        set_seed(cfg.seed)

        if state.validation_sessions:
            train_labels = set(state.training_sessions)
            val_labels = set(state.validation_sessions)
            train_items = [(label, path) for label, path in sessions if label in train_labels]
            val_items = [(label, path) for label, path in sessions if label in val_labels]
        else:
            split_seed = cfg.seed if state.split_seed is None else state.split_seed
            train_items, val_items = split_sessions_by_name(
                sessions, val_split=cfg.val_split, seed=split_seed
            )
        train_paths = [p for _, p in train_items]
        val_paths = [p for _, p in val_items]

        train_ds = MiningSequenceDataset(
            train_paths, sequence_length=cfg.sequence_length, stride=1,
            session_is_correction=[label.startswith("correcao:") for label, _ in train_items],
            correction_weight=cfg.correction_weight, augment=True,
            horizontal_flip_prob=cfg.horizontal_flip_prob,
        )
        val_ds = MiningSequenceDataset(val_paths, sequence_length=cfg.sequence_length, stride=2, drop_idle_windows=False)

        if len(train_ds) == 0:
            state.stage = RunStage.FAILED
            state.error_message = (
                f"Sessões curtas demais para sequence_length={cfg.sequence_length}."
            )
            self.state_store.save_model_state(state)
            raise RuntimeError(state.error_message)
        if len(val_ds) == 0:
            train_ds.close()
            val_ds.close()
            state.stage = RunStage.FAILED
            state.error_message = (
                f"As sessões reservadas para validação precisam ter pelo menos "
                f"{cfg.sequence_length} frames cada."
            )
            self.state_store.save_model_state(state)
            raise RuntimeError(state.error_message)

        def frame_count(path: Path) -> int:
            with h5py.File(path, "r") as f:
                return int(f["frames"].shape[0])

        train_frame_counts = {label: frame_count(path) for label, path in train_items}
        val_frame_counts = {label: frame_count(path) for label, path in val_items}
        state.dataset_summary = {
            "total_sessions": len(train_items) + len(val_items),
            "training_session_count": len(train_items),
            "validation_session_count": len(val_items),
            "training_frame_count": sum(train_frame_counts.values()),
            "validation_frame_count": sum(val_frame_counts.values()),
            "training_window_count": len(train_ds),
            "validation_window_count": len(val_ds),
            "sequence_length": cfg.sequence_length,
            "training_stride": train_ds.stride,
            "validation_stride": val_ds.stride,
            "training_frames_by_session": train_frame_counts,
            "validation_frames_by_session": val_frame_counts,
        }
        self.state_store.save_model_state(state)

        pin_mem = self.device.type == "cuda"
        sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=4,
            pin_memory=pin_mem,
            persistent_workers=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_mem,
        )

        weights_x, weights_y = compute_mouse_class_weights(train_paths)
        key_pos_weights = compute_key_pos_weights(train_paths)
        crit_keys = nn.BCEWithLogitsLoss(pos_weight=key_pos_weights.to(self.device))
        crit_mx = nn.CrossEntropyLoss(weight=weights_x.to(self.device), label_smoothing=0.05)
        crit_my = nn.CrossEntropyLoss(weight=weights_y.to(self.device), label_smoothing=0.05)

        model = MinerNet(
            backbone=cfg.backbone,
            pretrained=cfg.pretrained if (resume_ckpt is None and init_weights is None) else False,
            frame_width=cfg.frame_width, frame_height=cfg.frame_height,
        ).to(self.device)

        if init_weights is not None:
            model.load_state_dict(init_weights)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, cfg.epochs),
        )
        amp_enabled = cfg.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        start_epoch = 0
        best_val_loss = float("inf")
        epochs_without_improvement = 0

        if resume_ckpt is not None:
            model.load_state_dict(resume_ckpt["model_state_dict"])
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in resume_ckpt:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            start_epoch = int(resume_ckpt.get("epoch", 0))
            best_val_loss = float(resume_ckpt.get("best_val_loss", float("inf")))
            epochs_without_improvement = int(resume_ckpt.get("epochs_without_improvement", 0))
            saved_best_epoch = resume_ckpt.get("best_epoch")
            if saved_best_epoch is not None:
                state.best_epoch = int(saved_best_epoch)

        best_path = self.workspace.best_model_path(state.name)
        last_path = self.workspace.last_checkpoint_path(state.name)

        try:
            for epoch in range(start_epoch, cfg.epochs):
                epoch_started = time.perf_counter()
                train_loss = self._train_one_epoch(
                    model, train_loader, optimizer, scaler, crit_keys, crit_mx, crit_my, cfg, amp_enabled
                )
                val_loss = self._validate_one_epoch(
                    model, val_loader, crit_keys, crit_mx, crit_my, cfg, amp_enabled
                )
                scheduler.step()

                improved = val_loss < best_val_loss
                if improved:
                    best_val_loss = val_loss
                    state.best_epoch = epoch + 1
                    epochs_without_improvement = 0
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "config": cfg.model_dump(),
                            "epoch": epoch + 1,
                            "best_val_loss": best_val_loss,
                            "best_epoch": epoch + 1,
                        },
                        best_path,
                    )
                else:
                    epochs_without_improvement += 1

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "epoch": epoch + 1,
                        "best_val_loss": best_val_loss,
                        "best_epoch": state.best_epoch or (epoch + 1),
                        "epochs_without_improvement": epochs_without_improvement,
                        "config": cfg.model_dump(),
                    },
                    last_path,
                )

                state.current_epoch = epoch + 1
                state.last_train_loss = float(train_loss)
                state.last_val_loss = float(val_loss)
                state.best_val_loss = float(best_val_loss)
                state.epochs_without_improvement = epochs_without_improvement
                epoch_seconds = time.perf_counter() - epoch_started
                state.training_duration_seconds += epoch_seconds
                state.epoch_history.append({
                    "epoch": epoch + 1,
                    "train_loss": float(train_loss),
                    "validation_loss": float(val_loss),
                    "best_validation_loss": float(best_val_loss),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "duration_seconds": float(epoch_seconds),
                })
                self.state_store.save_model_state(state)

                if on_epoch_end is not None:
                    on_epoch_end(epoch + 1, cfg.epochs, train_loss, val_loss, best_val_loss)

                if epochs_without_improvement >= cfg.early_stopping_patience:
                    state.stopped_early = True
                    break

            state.stage = RunStage.TRAINED
            self.state_store.save_model_state(state)
            return state
        except KeyboardInterrupt:
            state.stage = RunStage.INTERRUPTED
            self.state_store.save_model_state(state)
            return state
        except Exception as exc:
            state.stage = RunStage.FAILED
            state.error_message = str(exc)
            self.state_store.save_model_state(state)
            raise
        finally:
            train_ds.close()
            val_ds.close()

    def _compute_loss(
        self,
        logits_keys: torch.Tensor,
        logits_mx: torch.Tensor,
        logits_my: torch.Tensor,
        keys_y: torch.Tensor,
        mx_y: torch.Tensor,
        my_y: torch.Tensor,
        crit_keys: nn.Module,
        crit_mx: nn.Module,
        crit_my: nn.Module,
        cfg: PipelineConfig,
    ) -> torch.Tensor:
        loss_k = crit_keys(logits_keys, keys_y)
        loss_x = crit_mx(logits_mx.reshape(-1, NUM_MOUSE_X), mx_y.reshape(-1))
        loss_y = crit_my(logits_my.reshape(-1, NUM_MOUSE_Y), my_y.reshape(-1))
        return loss_k + cfg.lambda_x * loss_x + cfg.lambda_y * loss_y

    def _train_one_epoch(
        self,
        model: MinerNet,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        crit_keys: nn.Module,
        crit_mx: nn.Module,
        crit_my: nn.Module,
        cfg: PipelineConfig,
        amp_enabled: bool,
    ) -> float:
        model.train()
        total_loss = 0.0
        steps = 0
        for frames, keys_y, mx_y, my_y in loader:
            frames = frames.to(self.device, non_blocking=True)
            keys_y = keys_y.to(self.device, non_blocking=True)
            mx_y = mx_y.to(self.device, non_blocking=True)
            my_y = my_y.to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                lk, lmx, lmy, _ = model(frames)
                loss = self._compute_loss(
                    lk, lmx, lmy, keys_y, mx_y, my_y, crit_keys, crit_mx, crit_my, cfg
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            steps += 1
        return total_loss / max(1, steps)

    @torch.inference_mode()
    def _validate_one_epoch(
        self,
        model: MinerNet,
        loader: DataLoader,
        crit_keys: nn.Module,
        crit_mx: nn.Module,
        crit_my: nn.Module,
        cfg: PipelineConfig,
        amp_enabled: bool,
    ) -> float:
        if len(loader) == 0:
            return 0.0
        model.eval()
        total_loss = 0.0
        steps = 0
        for frames, keys_y, mx_y, my_y in loader:
            frames = frames.to(self.device, non_blocking=True)
            keys_y = keys_y.to(self.device, non_blocking=True)
            mx_y = mx_y.to(self.device, non_blocking=True)
            my_y = my_y.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                lk, lmx, lmy, _ = model(frames)
                loss = self._compute_loss(
                    lk, lmx, lmy, keys_y, mx_y, my_y, crit_keys, crit_mx, crit_my, cfg
                )
            total_loss += float(loss.item())
            steps += 1
        return total_loss / max(1, steps)

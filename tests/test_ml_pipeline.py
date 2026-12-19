"""Testes do pipeline de ML: pré-processamento, dataset, modelo, treino, retomada e validação."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch

from minerbot.capture.screen import preprocess_frame
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.lock_manager import SessionLockManager
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.dataset import (
    MiningSequenceDataset,
    discretize_mouse,
    split_sessions_by_name,
)
from minerbot.ml.model import MinerNet
from minerbot.ml.trainer import Trainer
from minerbot.ml.validator import ModelEvaluator
from minerbot.models.domain import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MOUSE_X_BUCKETS,
    MOUSE_Y_BUCKETS,
    NUM_KEYS,
    NUM_MOUSE_X,
    NUM_MOUSE_Y,
    PipelineConfig,
    RunStage,
    SessionKind,
    SessionState,
)


def _create_dummy_session(
    ws: WorkspaceManager,
    store: SessionRepository,
    name: str,
    n_frames: int = 24,
) -> Path:
    h5_path = ws.session_h5_path(name, SessionKind.SESSAO)
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 255, size=(n_frames, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    keys = rng.integers(0, 2, size=(n_frames, NUM_KEYS), dtype=np.uint8)
    dx = rng.integers(-60, 61, size=(n_frames,), dtype=np.int32)
    dy = rng.integers(-30, 31, size=(n_frames,), dtype=np.int32)

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("frames", data=frames)
        f.create_dataset("keys", data=keys)
        f.create_dataset("mouse_dx", data=dx)
        f.create_dataset("mouse_dy", data=dy)

    store.save(
        SessionState(
            name=name,
            kind=SessionKind.SESSAO,
            stage=RunStage.RECORDED,
            frame_count=n_frames,
            fps=20,
            duration_seconds=n_frames / 20.0,
        )
    )
    return h5_path


def test_preprocess_and_discretize() -> None:
    big = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small = preprocess_frame(big)
    assert small.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert small.dtype == np.uint8

    bx, by = discretize_mouse(-55, 28)
    # Buckets válidos no domínio são usados como classes do modelo.
    assert MOUSE_X_BUCKETS[bx] == -40
    assert MOUSE_Y_BUCKETS[by] == 20


def test_split_sessions_no_leakage(tmp_path: Path) -> None:
    items = [(f"s{i}", tmp_path / f"s{i}.h5") for i in range(5)]
    train, val = split_sessions_by_name(items, val_split=0.2, seed=42)
    train_names = {k for k, _ in train}
    val_names = {k for k, _ in val}
    assert len(val) == 1
    assert len(train) == 4
    assert train_names.isdisjoint(val_names)


def test_model_forward_and_incremental_step() -> None:
    model = MinerNet(backbone="mobilenetv3_small_100", pretrained=False)
    seq = torch.randn(2, 4, 3, FRAME_HEIGHT, FRAME_WIDTH)
    lk, lmx, lmy, hidden = model(seq)
    assert lk.shape == (2, 4, NUM_KEYS)
    assert lmx.shape == (2, 4, NUM_MOUSE_X)
    assert lmy.shape == (2, 4, NUM_MOUSE_Y)
    assert hidden.shape == (1, 2, 256)

    single = torch.randn(1, 3, FRAME_HEIGHT, FRAME_WIDTH)
    sk, smx, smy, h1 = model.step(single)
    assert sk.shape == (1, NUM_KEYS)
    assert smx.shape == (1, NUM_MOUSE_X)
    assert smy.shape == (1, NUM_MOUSE_Y)
    assert h1.shape == (1, 1, 256)


def test_trainer_train_resume_finetune_and_validate(tmp_path: Path) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    sessions = SessionRepository(ws)
    models = ModelRepository(ws)
    locks = SessionLockManager(sessions)
    _create_dummy_session(ws, sessions, "sess_a", n_frames=20)
    _create_dummy_session(ws, sessions, "sess_b", n_frames=20)

    trainer = Trainer(ws, sessions, models, locks)
    cfg = PipelineConfig(
        backbone="mobilenetv3_small_100",
        pretrained=False,
        sequence_length=4,
        batch_size=4,
        epochs=2,
        use_amp=False,
    )

    state = trainer.train_new("v1_test", config=cfg)
    assert state.stage == RunStage.TRAINED
    assert state.current_epoch == 2
    assert ws.best_model_path("v1_test").exists()
    assert ws.last_checkpoint_path("v1_test").exists()

    # Simula retomada de +1 época alterando total_epochs no state/config
    loaded = models.load("v1_test")
    assert loaded is not None
    loaded.config.epochs = 3
    loaded.total_epochs = 3
    loaded.stage = RunStage.INTERRUPTED
    models.save(loaded)

    resumed = trainer.resume("v1_test")
    assert resumed.stage == RunStage.TRAINED
    assert resumed.current_epoch == 3

    # Fine-tuning a partir de v1_test
    ft_cfg = cfg.model_copy()
    ft_cfg.epochs = 1
    ft_cfg.learning_rate = 1e-4
    ft_state = trainer.train_new("v2_ft", config=ft_cfg, parent_model="v1_test")
    assert ft_state.stage == RunStage.TRAINED
    assert ft_state.parent_model == "v1_test"

    # Validação offline
    report = ModelEvaluator().evaluate("v2_ft", ws, sessions, models)
    assert report.total_samples > 0
    assert set(report.key_f1.keys()) == {"W", "A", "S", "D", "Space", "Shift", "LMB"}

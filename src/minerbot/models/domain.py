"""Schemas Pydantic e constantes de domínio do MinerBot."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

KEY_NAMES: tuple[str, ...] = ("W", "A", "S", "D", "Space", "Shift", "LMB")
NUM_KEYS: int = len(KEY_NAMES)

MOUSE_X_BUCKETS: tuple[int, ...] = (-140, -75, -40, -20, -10, -4, 0, 4, 10, 20, 40, 75, 140)
MOUSE_Y_BUCKETS: tuple[int, ...] = (-80, -40, -20, -8, 0, 8, 20, 40, 80)
NUM_MOUSE_X: int = len(MOUSE_X_BUCKETS)
NUM_MOUSE_Y: int = len(MOUSE_Y_BUCKETS)

FRAME_WIDTH: int = 256
FRAME_HEIGHT: int = 144
TARGET_FPS: int = 20
SEQUENCE_LENGTH: int = 16


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RunStage(str, Enum):
    RECORDING = "RECORDING"
    RECORDED = "RECORDED"
    TRAINING = "TRAINING"
    TRAINED = "TRAINED"
    LOCKED = "LOCKED"
    INTERRUPTED = "INTERRUPTED"
    FAILED = "FAILED"


class SessionKind(str, Enum):
    SESSAO = "sessao"
    CORRECAO = "correcao"


class McOptions(BaseModel):
    fov: Optional[float] = None
    mouse_sensitivity: Optional[float] = None
    raw_mouse_input: Optional[bool] = None
    gamma: Optional[float] = None
    gui_scale: Optional[int] = None
    source_path: Optional[str] = None


class MineResetConfig(BaseModel):
    enabled: bool = Field(default=False)
    command: str = Field(default="/mina resetar", min_length=1)
    interval_seconds: float = Field(default=300.0, gt=0.0)
    idle_timeout_seconds: float = Field(default=12.0, gt=0.0)
    cooldown_seconds: float = Field(default=15.0, ge=0.0)
    post_reset_delay_seconds: float = Field(default=1.0, ge=0.0)
    frame_diff_threshold: float = Field(default=3.0, ge=0.0)
    visual_check_interval_seconds: float = Field(default=0.5, gt=0.0)


class PipelineConfig(BaseModel):
    backbone: str = Field(default="resnet18")
    pretrained: bool = Field(default=True)
    sequence_length: int = Field(default=SEQUENCE_LENGTH, ge=2)
    batch_size: int = Field(default=16, ge=1)
    epochs: int = Field(default=20, ge=1)
    early_stopping_patience: int = Field(default=5, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    lambda_x: float = Field(default=1.0, ge=0.0)
    lambda_y: float = Field(default=1.0, ge=0.0)
    val_split: float = Field(default=0.2, gt=0.0, lt=1.0)
    fps: int = Field(default=TARGET_FPS, ge=1)
    frame_width: int = Field(default=FRAME_WIDTH, ge=16)
    frame_height: int = Field(default=FRAME_HEIGHT, ge=16)
    use_amp: bool = Field(default=True)
    seed: int = Field(default=42)
    correction_weight: float = Field(default=4.0, ge=1.0)
    mouse_temperature: float = Field(default=0.75, gt=0.0)
    mouse_top_k: int = Field(default=3, ge=1)
    horizontal_flip_prob: float = Field(default=0.5, ge=0.0, le=1.0)


class SessionState(BaseModel):
    name: str
    kind: SessionKind = SessionKind.SESSAO
    source_model: Optional[str] = None
    stage: RunStage = RunStage.RECORDING
    frame_count: int = 0
    fps: int = TARGET_FPS
    duration_seconds: float = 0.0
    mc_options: Optional[McOptions] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    error_message: Optional[str] = None


class ModelState(BaseModel):
    name: str
    stage: RunStage = RunStage.TRAINING
    config: PipelineConfig = Field(default_factory=PipelineConfig)
    current_epoch: int = 0
    total_epochs: int = 20
    best_val_loss: Optional[float] = None
    last_train_loss: Optional[float] = None
    last_val_loss: Optional[float] = None
    epochs_without_improvement: int = 0
    stopped_early: bool = False
    sessions_used: list[str] = Field(default_factory=list)
    training_sessions: list[str] = Field(default_factory=list)
    validation_sessions: list[str] = Field(default_factory=list)
    split_seed: Optional[int] = None
    dataset_summary: dict[str, object] = Field(default_factory=dict)
    epoch_history: list[dict[str, float | int]] = Field(default_factory=list)
    best_epoch: Optional[int] = None
    training_duration_seconds: float = 0.0
    parent_model: Optional[str] = None
    mc_options: Optional[McOptions] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    error_message: Optional[str] = None

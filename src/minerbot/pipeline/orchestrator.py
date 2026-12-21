"""Orquestrador central ligando captura, treino, retomada, validação e execução."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.lock_manager import SessionLockManager
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.trainer import EpochCallback, Trainer
from minerbot.ml.validator import ValidationReport, ModelEvaluator, load_trained_model
from minerbot.ml.replay import ReplayPlayer
from minerbot.models.domain import MineResetConfig, ModelState, PipelineConfig, SessionKind, SessionState
from minerbot.pipeline.agent import AgentCallback, MiningAgent
from minerbot.pipeline.recorder import SessionRecorder, StatusCallback


class Orchestrator:
    """Fachada única para todas as operações do ciclo de vida do MinerBot."""

    def __init__(self, workspace_root: Path | str | None = None) -> None:
        self.workspace = WorkspaceManager(workspace_root)
        self.model_repository = ModelRepository(self.workspace)
        self.session_repository = SessionRepository(self.workspace, model_repository=self.model_repository)
        self.session_locks = SessionLockManager(self.session_repository)
        self.recorder = SessionRecorder(self.workspace, self.session_repository)
        self.trainer = Trainer(self.workspace, self.session_repository,
                               self.model_repository, self.session_locks)
        self.agent = MiningAgent(self.workspace, self.session_repository, self.model_repository)

    def record_session(
        self,
        name: str,
        kind: SessionKind = SessionKind.SESSAO,
        start_paused: bool = False,
        on_status: Optional[StatusCallback] = None,
    ) -> SessionState:
        return self.recorder.record(
            session_name=name,
            kind=kind,
            start_paused=start_paused,
            on_status=on_status,
        )

    def train_model(
        self,
        name: str,
        config: Optional[PipelineConfig] = None,
        on_epoch_end: Optional[EpochCallback] = None,
        session_names: Optional[list[str]] = None,
    ) -> ModelState:
        return self.trainer.train_new(model_name=name, config=config, on_epoch_end=on_epoch_end,
                                      session_names=session_names)

    def finetune_model(
        self,
        parent_model: str,
        new_name: str,
        epochs: int = 10,
        learning_rate: float = 1e-4,
        early_stopping_patience: int = 5,
        correction_weight: float = 4.0,
        batch_size: Optional[int] = None,
        on_epoch_end: Optional[EpochCallback] = None,
        session_names: Optional[list[str]] = None,
    ) -> ModelState:
        parent_state = self.model_repository.load(parent_model)
        base_cfg = parent_state.config.model_copy() if parent_state else PipelineConfig()
        base_cfg.epochs = epochs
        base_cfg.learning_rate = learning_rate
        base_cfg.early_stopping_patience = early_stopping_patience
        base_cfg.correction_weight = correction_weight
        if batch_size is not None:
            base_cfg.batch_size = batch_size

        return self.trainer.train_new(
            model_name=new_name,
            config=base_cfg,
            parent_model=parent_model,
            on_epoch_end=on_epoch_end,
            session_names=session_names,
        )

    def resume_model(
        self,
        name: str,
        on_epoch_end: Optional[EpochCallback] = None,
    ) -> ModelState:
        return self.trainer.resume(model_name=name, on_epoch_end=on_epoch_end)

    def validate_model(self, name: str, session_names: Optional[list[str]] = None) -> ValidationReport:
        return ModelEvaluator().evaluate(
            name, self.workspace, self.session_repository, self.model_repository,
            session_names=session_names,
        )

    def replay_model(self, model_name: str, session_h5_path: Path) -> None:
        model, config, device = load_trained_model(model_name, self.workspace, self.model_repository)
        ReplayPlayer().play(model, config, device, model_name, session_h5_path)

    def run_agent(
        self,
        model_name: str,
        dry_run: bool = False,
        collect_corrections: bool = False,
        require_focus: bool = True,
        on_status: Optional[AgentCallback] = None,
        reset_config: Optional[MineResetConfig] = None,
        auto_click_interval_seconds: float = 0.0,
        auto_command: Optional[str] = None,
        auto_command_interval_seconds: float = 0.0,
    ) -> Optional[SessionState]:
        return self.agent.run(
            model_name=model_name,
            dry_run=dry_run,
            collect_corrections=collect_corrections,
            require_focus=require_focus,
            on_status=on_status,
            reset_config=reset_config,
            auto_click_interval_seconds=auto_click_interval_seconds,
            auto_command=auto_command,
            auto_command_interval_seconds=auto_command_interval_seconds,
        )

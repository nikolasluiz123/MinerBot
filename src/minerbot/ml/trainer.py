"""Engine de treinamento, retomada (checkpoints) e fine-tuning (DAgger)."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from minerbot.infrastructure.mc_options import read_mc_options
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.lock_manager import SessionLockManager
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import ModelState, PipelineConfig, SessionKind
from minerbot.ml.early_stopping import EarlyStopping
from minerbot.ml.splitter import SessionSplitter
from minerbot.ml.checkpoint import CheckpointManager
from minerbot.ml.training_components import TrainingDataBuilder, TrainingModelBuilder
from minerbot.ml.epoch_runner import EpochRunner
from minerbot.ml.batch_runner import TrainingBatchRunner
from minerbot.ml.training_run import TrainingRunCoordinator, TrainingResumer, TrainingSessionPlanner

EpochCallback = Callable[[int, int, float, float, float], None]


class Trainer:
    """Gerencia o treinamento, retomada e fine-tuning do MinerNet."""

    def __init__(self, workspace: WorkspaceManager, session_repository: SessionRepository,
                 model_repository: ModelRepository, lock_manager: SessionLockManager, *,
                 checkpoint_manager=None, session_splitter=None, early_stopping_factory=EarlyStopping,
                 data_builder=None, model_builder=None, epoch_runner_factory=EpochRunner,
                 batch_runner=None, session_planner=None, options_reader=read_mc_options) -> None:
        self.workspace = workspace
        self.session_repository = session_repository
        self.model_repository = model_repository
        self.lock_manager = lock_manager
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(self.device)
        self.session_splitter = session_splitter or SessionSplitter()
        self.session_planner = session_planner or TrainingSessionPlanner(
            self.session_splitter, self.model_repository, options_reader
        )
        self.data_builder = data_builder or TrainingDataBuilder()
        self.model_builder = model_builder or TrainingModelBuilder(early_stopping_factory)
        self.epoch_runner_factory = epoch_runner_factory
        self.batch_runner = batch_runner or TrainingBatchRunner(self.device)
        self.training_run = TrainingRunCoordinator(
            self.workspace, self.model_repository, self.device, self.checkpoint_manager,
            self.data_builder, self.model_builder, self.batch_runner, self.epoch_runner_factory,
        )

    def train_new(
        self,
        model_name: str,
        config: Optional[PipelineConfig] = None,
        parent_model: Optional[str] = None,
        on_epoch_end: Optional[EpochCallback] = None,
        session_names: Optional[list[str]] = None,
    ) -> ModelState:
        cfg = config or PipelineConfig()
        sessions = self.session_repository.list_recorded_paths(include_corrections=True)
        # DAgger data belongs to the model whose behavior was being corrected.
        # Keep ordinary sessions shared, but never carry another model's corrections forward.
        correction_prefix = "correcao:"
        eligible = []
        for label, path in sessions:
            if not label.startswith(correction_prefix):
                eligible.append((label, path))
                continue
            state = self.session_repository.load(path.parent.name, SessionKind.CORRECAO)
            owner = state.source_model if state else None
            if owner is None and state:
                # Backward compatibility for correction sessions created before source_model.
                legacy_name = state.name
                if legacy_name.startswith("corr_"):
                    owner = legacy_name[5:].rsplit("_", 2)[0]
            if owner == model_name:
                eligible.append((label, path))
        sessions = eligible
        sessions = self.session_planner.select_sessions(sessions, session_names)
        if not sessions:
            raise RuntimeError(
                "Nenhuma sessão gravada (RECORDED) encontrada no workspace. "
                "Execute 'minerbot gravar' primeiro."
            )

        state, train_items, _ = self.session_planner.plan(
            model_name, cfg, sessions, parent_model
        )
        with self.lock_manager.lock([label for label, _ in sessions]):
            self.model_repository.save(state)

            init_weights: Optional[dict] = None
            if parent_model is not None:
                best_parent = self.workspace.best_model_path(parent_model)
                if not best_parent.exists():
                    raise FileNotFoundError(f"Modelo pai '{parent_model}' não possui best_model.pt.")
                ckpt = self.checkpoint_manager.load(best_parent)
                init_weights = ckpt.get("model_state_dict", ckpt)

            return self.training_run.run(
                state=state,
                sessions=sessions,
                resume_ckpt=None,
                init_weights=init_weights,
                on_epoch_end=on_epoch_end,
            )

    def resume(
        self,
        model_name: str,
        on_epoch_end: Optional[EpochCallback] = None,
    ) -> ModelState:
        return TrainingResumer(self.workspace, self.session_repository, self.model_repository,
            self.lock_manager, self.checkpoint_manager, self.training_run.run).resume(
                model_name, on_epoch_end)

"""Coordenação da preparação de dados e execução do treino."""
import random
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from minerbot.ml.dataset import split_sessions_by_name
from minerbot.ml.epoch_runner import EpochRunner
from minerbot.models.domain import ModelState, RunStage
from minerbot.models.domain import PipelineConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainingSessionPlanner:
    """Escolhe sessões de treino/validação e cria o estado inicial do modelo."""

    def __init__(self, session_splitter, model_repository, options_reader) -> None:
        self.session_splitter = session_splitter
        self.model_repository = model_repository
        self.options_reader = options_reader

    @staticmethod
    def select_sessions(sessions: list[tuple[str, Path]], requested: list[str] | None):
        """Filtra sessões pelo nome; aceita identificador tipo:nome para nomes ambíguos."""
        if requested is None:
            return sessions
        selected = []
        errors = []
        for name in requested:
            matches = [(label, path) for label, path in sessions
                       if label == name or label.split(":", 1)[-1] == name]
            if len(matches) == 1:
                selected.extend(matches)
            elif not matches:
                errors.append(f"'{name}' não encontrada")
            else:
                errors.append(f"'{name}' é ambígua; use o identificador completo: "
                              + ", ".join(label for label, _ in matches))
        if errors:
            raise ValueError("Sessão(ões) inválida(s): " + "; ".join(errors)
                             + ". Sessões disponíveis: " + ", ".join(label for label, _ in sessions))
        return list(dict(selected).items())

    def plan(self, model_name: str, config: PipelineConfig, sessions: list[tuple[str, Path]],
             parent_model: Optional[str] = None) -> tuple[ModelState, list[tuple[str, Path]], list[tuple[str, Path]]]:
        prior_validation_sets = {
            frozenset(model.validation_sessions)
            for model in self.model_repository.list()
            if model.validation_sessions
        }
        corrections = [(label, path) for label, path in sessions if label.startswith("correcao:")]
        gameplay = [(label, path) for label, path in sessions if not label.startswith("correcao:")]
        train_items, val_items, split_seed = self.session_splitter.split(
            gameplay, model_name, config.seed, config.val_split, prior_validation_sets
        )
        train_items.extend(corrections)
        if not val_items:
            raise RuntimeError(
                "Validação por sessão exige pelo menos duas sessões gravadas. "
                "Grave outra sessão antes de treinar para evitar avaliar nos próprios dados de treino."
            )
        if not train_items:
            raise RuntimeError("Nenhuma sessão de treino disponível fora do conjunto fixo de validação.")
        state = ModelState(
            name=model_name, stage=RunStage.TRAINING, config=config,
            current_epoch=0, total_epochs=config.epochs,
            sessions_used=[label for label, _ in sessions],
            training_sessions=[label for label, _ in train_items],
            validation_sessions=[label for label, _ in val_items],
            split_seed=split_seed, parent_model=parent_model,
            mc_options=self.options_reader(),
        )
        return state, train_items, val_items


class TrainingRunCoordinator:
    def __init__(self, workspace, model_repository, device, checkpoint_manager,
                 data_builder, model_builder, batch_runner, epoch_runner_factory=EpochRunner):
        self.workspace = workspace
        self.model_repository = model_repository
        self.device = device
        self.checkpoint_manager = checkpoint_manager
        self.data_builder = data_builder
        self.model_builder = model_builder
        self.batch_runner = batch_runner
        self.epoch_runner_factory = epoch_runner_factory

    def run(self, state: ModelState, sessions: list[tuple[str, Path]],
            resume_ckpt: Optional[dict], init_weights: Optional[dict], on_epoch_end) -> ModelState:
        cfg = state.config
        set_seed(cfg.seed)
        train_items, val_items = self._resolve_items(state, sessions)
        train_paths = [path for _, path in train_items]
        val_paths = [path for _, path in val_items]
        data = self.data_builder.build(state, train_items, val_items, train_paths,
                                       val_paths, self.device, self.model_repository)
        try:
            model = self.model_builder.build(cfg, self.device, resume_ckpt, init_weights)
            if resume_ckpt is not None and resume_ckpt.get("best_epoch") is not None:
                state.best_epoch = int(resume_ckpt["best_epoch"])
            runner = self.epoch_runner_factory(self.checkpoint_manager, self.model_repository, self.workspace,
                self.batch_runner.train_epoch, self.batch_runner.validate_epoch)
            try:
                runner.run(state, cfg, data, model, on_epoch_end)
                state.stage = RunStage.TRAINED
                self.model_repository.save(state)
                return state
            except KeyboardInterrupt:
                state.stage = RunStage.INTERRUPTED
                self.model_repository.save(state)
                return state
            except Exception as exc:
                state.stage = RunStage.FAILED
                state.error_message = str(exc)
                self.model_repository.save(state)
                raise
        finally:
            data.close()

    @staticmethod
    def _resolve_items(state, sessions):
        if not state.validation_sessions:
            seed = state.config.seed if state.split_seed is None else state.split_seed
            return split_sessions_by_name(sessions, val_split=state.config.val_split, seed=seed)
        training = set(state.training_sessions)
        validation = set(state.validation_sessions)
        return ([(label, path) for label, path in sessions if label in training],
                [(label, path) for label, path in sessions if label in validation])


class TrainingResumer:
    def __init__(self, workspace, session_repository, model_repository, lock_manager,
                 checkpoint_manager, run_training):
        self.workspace = workspace
        self.session_repository = session_repository
        self.model_repository = model_repository
        self.lock_manager = lock_manager
        self.checkpoint_manager = checkpoint_manager
        self.run_training = run_training

    def resume(self, model_name, on_epoch_end=None):
        state = self.model_repository.load(model_name)
        if state is None:
            raise FileNotFoundError(f"Modelo '{model_name}' não encontrado.")
        checkpoint_path = self.workspace.last_checkpoint_path(model_name)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' não encontrado para retomada.")
        sessions = self.session_repository.list_recorded_paths(include_corrections=True)
        if not sessions:
            raise RuntimeError("Nenhuma sessão gravada encontrada para retomar o treino.")
        labels = [label for label, _ in sessions]
        with self.lock_manager.lock(labels):
            checkpoint = self.checkpoint_manager.load(checkpoint_path)
            state.stage = RunStage.TRAINING
            state.error_message = None
            self.model_repository.save(state)
            return self.run_training(state, sessions, checkpoint, None, on_epoch_end)

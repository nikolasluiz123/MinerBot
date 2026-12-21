"""Agente em tempo real: inferência incremental (<5ms), SendInput, Kill Switch e DAgger."""

from __future__ import annotations

from typing import Callable, Optional

from minerbot.capture.keyboard import is_vk_pressed, read_keys_state
from minerbot.capture.mouse import RawMouseTracker
from minerbot.capture.window import is_minecraft_focused
from minerbot.capture.screen import DxcamScreenCapturer
from minerbot.capture.sender import NullInputSender, Win32InputSender
from minerbot.infrastructure.mc_options import compare_mc_options, read_mc_options
from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.validator import load_trained_model
from minerbot.models.domain import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    SessionState,
    MineResetConfig,
)
from minerbot.pipeline.policy import ActionPolicy
from minerbot.pipeline.correction_collector import CorrectionCollector
from minerbot.pipeline.agent_loop import AgentLoop
from minerbot.pipeline.reset_policy import HybridResetController

AgentCallback = Callable[[str], None]


class MiningAgent:
    """Executa o modelo treinado no Minecraft com travas de segurança e modo DAgger."""

    def __init__(self, workspace: WorkspaceManager, session_repository: SessionRepository,
                 model_repository: ModelRepository, *,
                 capturer_factory=DxcamScreenCapturer, sender_factory=None,
                 mouse_tracker_factory=RawMouseTracker, hotkey_reader=is_vk_pressed,
                 focus_checker=is_minecraft_focused, key_reader=read_keys_state,
                 model_loader=load_trained_model, action_policy=None,
                 correction_collector_factory=CorrectionCollector, writer_factory=None,
                 win32_sender_factory=Win32InputSender, null_sender_factory=NullInputSender,
                 options_reader=read_mc_options, agent_loop_factory=AgentLoop,
                 pacer_factory=None, sleeper=None, reset_controller_factory=HybridResetController) -> None:
        self.workspace = workspace
        self.session_repository = session_repository
        self.model_repository = model_repository
        self.capturer_factory = capturer_factory
        self.sender_factory = sender_factory
        self.mouse_tracker_factory = mouse_tracker_factory
        self.hotkey_reader = hotkey_reader
        self.focus_checker = focus_checker
        self.key_reader = key_reader
        self.model_loader = model_loader
        self.action_policy = action_policy or ActionPolicy()
        self.correction_collector_factory = correction_collector_factory
        self.writer_factory = writer_factory
        self.reset_controller_factory = reset_controller_factory
        self.options_reader = options_reader
        self.win32_sender_factory = win32_sender_factory
        self.null_sender_factory = null_sender_factory
        loop_kwargs = {}
        if pacer_factory is not None:
            loop_kwargs["pacer_factory"] = pacer_factory
        if sleeper is not None:
            loop_kwargs["sleeper"] = sleeper
        self.agent_loop = agent_loop_factory(
            hotkey_reader, focus_checker, key_reader, self.action_policy, **loop_kwargs
        )

    def check_options_warnings(self, model_name: str) -> list[str]:
        model_state = self.model_repository.load(model_name)
        current = self.options_reader()
        recorded = model_state.mc_options if model_state is not None else None
        return compare_mc_options(recorded, current)

    def run(
        self,
        model_name: str,
        dry_run: bool = False,
        collect_corrections: bool = False,
        key_threshold: float = 0.5,
        require_focus: bool = True,
        on_status: Optional[AgentCallback] = None,
        reset_config: Optional[MineResetConfig] = None,
        auto_click_interval_seconds: float = 0.0,
        auto_command: Optional[str] = None,
        auto_command_interval_seconds: float = 0.0,
    ) -> Optional[SessionState]:
        def notify(msg: str) -> None:
            if on_status is not None:
                on_status(msg)

        model, cfg, device = self.model_loader(model_name, self.workspace, self.model_repository)
        capturer = self.capturer_factory(cfg.frame_width or FRAME_WIDTH, cfg.frame_height or FRAME_HEIGHT)
        if self.sender_factory is not None:
            sender = self.sender_factory(dry_run)
        else:
            sender = self.null_sender_factory() if dry_run else self.win32_sender_factory()

        collector = None
        reset_controller = None
        if reset_config is not None and reset_config.enabled:
            reset_controller = self.reset_controller_factory(reset_config)
        if collect_corrections:
            kwargs = {"mouse_tracker_factory": self.mouse_tracker_factory}
            if self.writer_factory is not None:
                kwargs["writer_factory"] = self.writer_factory
            collector = self.correction_collector_factory(
                model_name, self.workspace, self.session_repository, cfg, **kwargs
            )

        mode_label = "SHADOW MODE (--dry-run)" if dry_run else "ATIVO"
        notify(
            f"Agente '{model_name}' iniciado em {mode_label}. "
            + (f"Reset híbrido ativo: intervalo {reset_config.interval_seconds:.0f}s, ociosidade {reset_config.idle_timeout_seconds:.0f}s. " if reset_config and reset_config.enabled else "")
            + "[F6] Pausar/retomar | [F8] Kill Switch | "
            + ("[F9] Iniciar/parar correção DAgger" if collect_corrections else "")
        )

        try:
            if collector is not None:
                collector.start()
            capturer.start()
            self.agent_loop.run(
                model, cfg, device, capturer, sender, collector, require_focus,
                key_threshold, on_status,
                reset_controller=reset_controller,
                auto_click_interval_seconds=auto_click_interval_seconds,
                auto_command=auto_command,
                auto_command_interval_seconds=auto_command_interval_seconds,
            )
        finally:
            sender.release_all()
            capturer.close()
            corr_state = collector.stop() if collector is not None else None

        return corr_state

"""Agente em tempo real: inferência incremental (<5ms), SendInput, Kill Switch e DAgger."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Callable, Optional

import torch

from minerbot.capture.inputs import (
    InputSender,
    RawMouseTracker,
    VK_F8,
    VK_F9,
    is_minecraft_focused,
    is_vk_pressed,
    read_keys_state,
)
from minerbot.capture.screen import ScreenCapturer
from minerbot.infrastructure.mc_options import compare_mc_options, read_mc_options
from minerbot.infrastructure.state_store import StateStore
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.dataset import normalize_single_frame
from minerbot.ml.validator import load_trained_model
from minerbot.models.domain import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MOUSE_X_BUCKETS,
    MOUSE_Y_BUCKETS,
    RunStage,
    SessionKind,
    SessionState,
)
from minerbot.pipeline.recorder import AsyncH5Writer

AgentCallback = Callable[[str], None]


def _sample_mouse_bucket(logits: torch.Tensor, buckets: tuple[int, ...], temperature: float, top_k: int) -> int:
    k = min(top_k, logits.numel())
    top_vals, top_idx = torch.topk(logits, k=k)
    probs = torch.softmax(top_vals / temperature, dim=-1)
    choice = torch.multinomial(probs, num_samples=1)
    return buckets[int(top_idx[choice].item())]


class MiningAgent:
    """Executa o modelo treinado no Minecraft com travas de segurança e modo DAgger."""

    def __init__(self, workspace: WorkspaceManager, state_store: StateStore) -> None:
        self.workspace = workspace
        self.state_store = state_store

    def check_options_warnings(self, model_name: str) -> list[str]:
        model_state = self.state_store.load_model_state(model_name)
        current = read_mc_options()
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
    ) -> Optional[SessionState]:
        def notify(msg: str) -> None:
            if on_status is not None:
                on_status(msg)

        model, cfg, device = load_trained_model(model_name, self.workspace, self.state_store)
        capturer = ScreenCapturer(cfg.frame_width or FRAME_WIDTH, cfg.frame_height or FRAME_HEIGHT)
        sender = InputSender(dry_run=dry_run)

        corr_writer: Optional[AsyncH5Writer] = None
        corr_tracker: Optional[RawMouseTracker] = None
        corr_state: Optional[SessionState] = None

        if collect_corrections:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            corr_name = f"corr_{model_name}_{stamp}"
            h5_path = self.workspace.session_h5_path(corr_name, SessionKind.CORRECAO)
            corr_state = SessionState(
                name=corr_name,
                kind=SessionKind.CORRECAO,
                stage=RunStage.RECORDING,
                fps=cfg.fps,
                mc_options=read_mc_options(),
            )
            self.state_store.save_session_state(corr_state)
            corr_writer = AsyncH5Writer(h5_path, cfg.frame_width, cfg.frame_height)
            corr_writer.start()
            corr_tracker = RawMouseTracker()
            corr_tracker.start()

        capturer.start()
        hidden: Optional[torch.Tensor] = None
        interval = 1.0 / max(1, cfg.fps)
        was_focused = True
        was_correcting = False
        f9_was_pressed = False

        mode_label = "SHADOW MODE (--dry-run)" if dry_run else "ATIVO"
        notify(
            f"Agente '{model_name}' iniciado em {mode_label}. "
            "[F8] Kill Switch | "
            + ("[F9] Iniciar/parar correção DAgger" if collect_corrections else "")
        )

        try:
            while True:
                t0 = time.perf_counter()

                if is_vk_pressed(VK_F8):
                    notify("Kill Switch (F8) acionado! Soltando teclas e encerrando...")
                    break

                f9_pressed = is_vk_pressed(VK_F9)
                f9_just_pressed = f9_pressed and not f9_was_pressed
                f9_was_pressed = f9_pressed
                if collect_corrections and f9_just_pressed:
                    was_correcting = not was_correcting
                    if was_correcting:
                        sender.release_all()
                        hidden = None
                        if corr_tracker is not None:
                            corr_tracker.consume_delta()
                        notify("Intervenção manual (F9): gravando correção...")
                    else:
                        notify("F9 pressionado: devolvendo controle ao agente.")

                focused = True if not require_focus else is_minecraft_focused()
                if not focused:
                    if was_focused:
                        sender.release_all()
                        hidden = None
                        notify("Minecraft perdeu o foco: agente pausado automaticamente.")
                    was_focused = False
                    if corr_tracker is not None:
                        corr_tracker.consume_delta()
                    time.sleep(0.1)
                    continue

                if not was_focused:
                    notify("Minecraft em foco novamente: retomando agente.")
                was_focused = True

                frame = capturer.grab()
                if frame is None:
                    time.sleep(0.01)
                    continue

                # Modo intervenção DAgger alternado por toque em F9.
                if collect_corrections and was_correcting:
                    human_keys = read_keys_state()
                    dx, dy = corr_tracker.consume_delta() if corr_tracker else (0, 0)
                    if corr_writer is not None:
                        corr_writer.enqueue(frame, human_keys, dx, dy)
                else:
                    if corr_tracker is not None:
                        corr_tracker.consume_delta()

                    with torch.inference_mode():
                        inp = normalize_single_frame(frame).to(device)
                        lk, lmx, lmy, hidden = model.step(inp, hidden=hidden)
                        pred_keys = (torch.sigmoid(lk[0]) >= key_threshold).cpu().numpy()
                        pred_dx = _sample_mouse_bucket(lmx[0], MOUSE_X_BUCKETS, cfg.mouse_temperature, cfg.mouse_top_k)
                        pred_dy = _sample_mouse_bucket(lmy[0], MOUSE_Y_BUCKETS, cfg.mouse_temperature, cfg.mouse_top_k)

                    sender.apply_keys(pred_keys)
                    sender.send_mouse_move(pred_dx, pred_dy)

                elapsed = time.perf_counter() - t0
                sleep_for = interval - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except KeyboardInterrupt:
            notify("Ctrl+C recebido: encerrando agente com segurança...")
        finally:
            sender.release_all()
            capturer.close()
            if corr_tracker is not None:
                corr_tracker.stop()
            if corr_writer is not None and corr_state is not None:
                written = corr_writer.stop_and_wait()
                corr_state.frame_count = written
                corr_state.duration_seconds = round(written / max(1, cfg.fps), 2)
                corr_state.stage = RunStage.RECORDED if written > 0 else RunStage.FAILED
                if written == 0:
                    corr_state.error_message = "Nenhuma correção gravada nesta execução."
                self.state_store.save_session_state(corr_state)

        return corr_state

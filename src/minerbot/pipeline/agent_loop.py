"""Control de ciclo del agente, separado del bootstrap de MiningAgent."""
import time
from minerbot.pipeline.timing import LoopPacer
from minerbot.pipeline.hotkeys import HotkeyEdgeDetector
from minerbot.capture.keyboard import VK_F6, VK_F8, VK_F9


class AgentLoop:
    def __init__(self, hotkey_reader, focus_checker, key_reader, action_policy,
                 pacer_factory=LoopPacer, sleeper=time.sleep):
        self.hotkey_reader = hotkey_reader
        self.focus_checker = focus_checker
        self.key_reader = key_reader
        self.action_policy = action_policy
        self.pacer_factory = pacer_factory
        self.sleeper = sleeper

    def run(self, model, cfg, device, capturer, sender, collector,
            require_focus, key_threshold, on_status, reset_controller=None,
            auto_click_interval_seconds=0.0, auto_command=None,
            auto_command_interval_seconds=0.0) -> None:
        def notify(message):
            if on_status:
                on_status(message)

        hidden = None
        was_focused = True
        was_correcting = False
        paused = False
        next_auto_click = time.monotonic() + auto_click_interval_seconds if auto_click_interval_seconds > 0 else None
        auto_command_elapsed = 0.0
        last_auto_command_tick = time.monotonic()
        edges = HotkeyEdgeDetector()
        pacer = self.pacer_factory(cfg.fps)
        try:
            while True:
                pacer.tick()
                if self.hotkey_reader(VK_F8):
                    notify("Kill Switch (F8) acionado! Soltando teclas e encerrando...")
                    break
                if edges.just_pressed(VK_F6, self.hotkey_reader(VK_F6)):
                    paused = not paused
                    if paused:
                        sender.release_all()
                        hidden = None
                        if reset_controller:
                            reset_controller.pause()
                        notify("Agente pausado (F6).")
                    else:
                        notify("Agente retomado (F6).")
                if paused:
                    last_auto_command_tick = time.monotonic()
                    if collector:
                        collector.discard_mouse_delta()
                    self.sleeper(0.05)
                    continue
                just_pressed = edges.just_pressed(VK_F9, self.hotkey_reader(VK_F9))
                if collector and just_pressed:
                    was_correcting = not was_correcting
                    if was_correcting:
                        if reset_controller:
                            reset_controller.pause()
                        sender.release_all()
                        hidden = None
                        collector.discard_mouse_delta()
                        notify("Intervenção manual (F9): gravando correção...")
                    else:
                        notify("F9 pressionado: devolvendo controle ao agente.")
                focused = not require_focus or self.focus_checker()
                if not focused:
                    last_auto_command_tick = time.monotonic()
                    if reset_controller:
                        reset_controller.pause()
                    if was_focused:
                        sender.release_all()
                        hidden = None
                        notify("Minecraft perdeu o foco: agente pausado automaticamente.")
                    was_focused = False
                    if collector:
                        collector.discard_mouse_delta()
                    self.sleeper(0.1)
                    continue
                if not was_focused:
                    notify("Minecraft em foco novamente: retomando agente.")
                was_focused = True
                frame = capturer.grab()
                if frame is None:
                    self.sleeper(0.01)
                    continue
                if collector and was_correcting:
                    last_auto_command_tick = time.monotonic()
                    collector.record_frame(frame, self.key_reader())
                else:
                    if collector:
                        collector.discard_mouse_delta()
                    keys, dx, dy, hidden = self.action_policy.predict(
                        model, frame, hidden, device, cfg, key_threshold
                    )
                    sender.apply_keys(keys)
                    sender.send_mouse_move(dx, dy)
                    now = time.monotonic()
                    if auto_command and auto_command_interval_seconds > 0:
                        auto_command_elapsed += max(0.0, now - last_auto_command_tick)
                        if auto_command_elapsed >= auto_command_interval_seconds:
                            notify(f"Executando comando periódico '{auto_command}'...")
                            sender.send_chat_command(auto_command)
                            auto_command_elapsed = 0.0
                        last_auto_command_tick = now
                    if next_auto_click is not None and now >= next_auto_click:
                        sender.click_mouse()
                        next_auto_click = now + auto_click_interval_seconds
                    if reset_controller is not None:
                        reason = reset_controller.evaluate(frame, keys, dx, dy)
                        if reason is not None:
                            sender.release_all()
                            self.sleeper(0.08)
                            notify(f"Executando '{reset_controller.config.command}' (motivo: {reason})...")
                            sender.send_chat_command(reset_controller.config.command)
                            hidden = None
                            reset_controller.mark_executed()
                            if collector:
                                collector.discard_mouse_delta()
                            if self._wait_post_reset(reset_controller.config.post_reset_delay_seconds):
                                notify("Kill Switch (F8) acionado durante pausa pós-reset! Encerrando...")
                                break
                pacer.sleep_remaining()
        except KeyboardInterrupt:
            notify("Ctrl+C recebido: encerrando agente com segurança...")

    def _wait_post_reset(self, seconds: float) -> bool:
        remaining = seconds
        while remaining > 0:
            if self.hotkey_reader(VK_F8):
                return True
            step = min(0.05, remaining)
            self.sleeper(step)
            remaining -= step
        return bool(self.hotkey_reader(VK_F8))


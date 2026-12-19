"""Control de ciclo del agente, separado del bootstrap de MiningAgent."""
import time
from minerbot.pipeline.timing import LoopPacer
from minerbot.pipeline.hotkeys import HotkeyEdgeDetector
from minerbot.capture.keyboard import VK_F8, VK_F9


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
            require_focus, key_threshold, on_status) -> None:
        def notify(message):
            if on_status:
                on_status(message)

        hidden = None
        was_focused = True
        was_correcting = False
        edges = HotkeyEdgeDetector()
        pacer = self.pacer_factory(cfg.fps)
        try:
            while True:
                pacer.tick()
                if self.hotkey_reader(VK_F8):
                    notify("Kill Switch (F8) acionado! Soltando teclas e encerrando...")
                    break
                just_pressed = edges.just_pressed(VK_F9, self.hotkey_reader(VK_F9))
                if collector and just_pressed:
                    was_correcting = not was_correcting
                    if was_correcting:
                        sender.release_all()
                        hidden = None
                        collector.discard_mouse_delta()
                        notify("Intervenção manual (F9): gravando correção...")
                    else:
                        notify("F9 pressionado: devolvendo controle ao agente.")
                focused = not require_focus or self.focus_checker()
                if not focused:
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
                    collector.record_frame(frame, self.key_reader())
                else:
                    if collector:
                        collector.discard_mouse_delta()
                    keys, dx, dy, hidden = self.action_policy.predict(
                        model, frame, hidden, device, cfg, key_threshold
                    )
                    sender.apply_keys(keys)
                    sender.send_mouse_move(dx, dy)
                pacer.sleep_remaining()
        except KeyboardInterrupt:
            notify("Ctrl+C recebido: encerrando agente com segurança...")


"""Detecção de bordas de subida de teclas."""


class HotkeyEdgeDetector:
    def __init__(self) -> None:
        self._previous: dict[int, bool] = {}

    def just_pressed(self, key: int, pressed: bool) -> bool:
        previous = self._previous.get(key, False)
        self._previous[key] = pressed
        return pressed and not previous

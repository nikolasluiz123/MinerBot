"""Verificação de foco da janela Minecraft."""
from typing import Protocol
import ctypes
import sys

IS_WINDOWS = sys.platform == "win32"


def is_minecraft_focused() -> bool:
    if not IS_WINDOWS:
        return False
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return False
    title = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title, length + 1)
    return "minecraft" in title.value.lower()


class WindowFocusChecker(Protocol):
    def is_focused(self) -> bool: ...


class Win32WindowFocusChecker:
    def is_focused(self) -> bool:
        return is_minecraft_focused()

"""Contratos e implementação Win32 para leitura do teclado."""
import ctypes
import sys
from typing import Protocol
import numpy as np
from minerbot.models.domain import KEY_NAMES

IS_WINDOWS = sys.platform == "win32"
VK_CODES = {"W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44,
            "Space": 0x20, "Shift": 0x10, "LMB": 0x01}
VK_F6, VK_F7, VK_F8, VK_F9 = 0x75, 0x76, 0x77, 0x78


def is_vk_pressed(vk_code: int) -> bool:
    if not IS_WINDOWS:
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def read_keys_state() -> np.ndarray:
    state = np.zeros(len(KEY_NAMES), dtype=np.uint8)
    if IS_WINDOWS:
        user32 = ctypes.windll.user32
        for index, name in enumerate(KEY_NAMES):
            if user32.GetAsyncKeyState(VK_CODES[name]) & 0x8000:
                state[index] = 1
    return state


class KeyboardReader(Protocol):
    def read_keys_state(self) -> np.ndarray: ...
    def is_vk_pressed(self, vk_code: int) -> bool: ...


class Win32KeyboardReader:
    def read_keys_state(self) -> np.ndarray:
        return read_keys_state()

    def is_vk_pressed(self, vk_code: int) -> bool:
        return is_vk_pressed(vk_code)

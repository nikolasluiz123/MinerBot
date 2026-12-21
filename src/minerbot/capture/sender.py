"""Contratos e implementação de envio de ações via Win32 SendInput."""
import ctypes
import sys
import time
from ctypes import wintypes
from typing import Protocol
import numpy as np
from minerbot.models.domain import KEY_NAMES

IS_WINDOWS = sys.platform == "win32"
SCAN_CODES = {"W": 0x11, "A": 0x1E, "S": 0x1F, "D": 0x20, "Space": 0x39, "Shift": 0x2A}
INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 1, 2, 4
KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 2, 8
KEYEVENTF_UNICODE = 0x0004
CHAT_OPEN_SCANCODE, ENTER_SCANCODE = 0x14, 0x1C


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", INPUTUNION)]


class ActionSender(Protocol):
    def send_mouse_move(self, dx: int, dy: int) -> None: ...
    def click_mouse(self) -> None: ...
    def set_key_state(self, key_name: str, pressed: bool) -> None: ...
    def apply_keys(self, key_vector: np.ndarray | list[int] | list[bool]) -> None: ...
    def release_all(self) -> None: ...
    def send_chat_command(self, command: str) -> None: ...


class Win32InputSender:
    def __init__(self, sleeper=time.sleep) -> None:
        self._pressed = {name: False for name in KEY_NAMES}
        self._sleeper = sleeper

    def _send_scancode_tap(self, scancode: int) -> None:
        for flags in (KEYEVENTF_SCANCODE, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP):
            self._send(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, scancode, flags, 0, 0)))

    def _send_unicode_char(self, char: str) -> None:
        for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
            self._send(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, ord(char), flags, 0, 0)))

    def send_chat_command(self, command: str) -> None:
        if not IS_WINDOWS or not command.strip():
            return
        self._send_scancode_tap(CHAT_OPEN_SCANCODE)
        self._sleeper(0.08)
        for char in command:
            self._send_unicode_char(char)
        self._sleeper(0.03)
        self._send_scancode_tap(ENTER_SCANCODE)

    @staticmethod
    def _send(inp: INPUT) -> None:
        if IS_WINDOWS:
            ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def send_mouse_move(self, dx: int, dy: int) -> None:
        if IS_WINDOWS and (dx or dy):
            self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(int(dx), int(dy), 0,
                                                              MOUSEEVENTF_MOVE, 0, 0)))

    def click_mouse(self) -> None:
        was_pressed = self._pressed["LMB"]
        if was_pressed:
            self.set_key_state("LMB", False)
        self.set_key_state("LMB", True)
        self._sleeper(0.05)
        self.set_key_state("LMB", was_pressed)

    def set_key_state(self, key_name: str, pressed: bool) -> None:
        if key_name not in self._pressed or self._pressed[key_name] == pressed:
            return
        self._pressed[key_name] = pressed
        if not IS_WINDOWS:
            return
        if key_name == "LMB":
            flag = MOUSEEVENTF_LEFTDOWN if pressed else MOUSEEVENTF_LEFTUP
            self._send(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, flag, 0, 0)))
            return
        flags = KEYEVENTF_SCANCODE | (0 if pressed else KEYEVENTF_KEYUP)
        self._send(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, SCAN_CODES[key_name], flags, 0, 0)))

    def apply_keys(self, key_vector: np.ndarray | list[int] | list[bool]) -> None:
        for index, name in enumerate(KEY_NAMES):
            self.set_key_state(name, bool(key_vector[index]))

    def release_all(self) -> None:
        for name in KEY_NAMES:
            self.set_key_state(name, False)


class NullInputSender:
    """Implementação sem efeitos colaterais para dry-run e testes."""
    def send_mouse_move(self, dx: int, dy: int) -> None: pass
    def click_mouse(self) -> None: pass
    def set_key_state(self, key_name: str, pressed: bool) -> None: pass
    def apply_keys(self, key_vector: np.ndarray | list[int] | list[bool]) -> None: pass
    def release_all(self) -> None: pass
    def send_chat_command(self, command: str) -> None: pass

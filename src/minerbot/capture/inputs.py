"""Captura de teclado/mouse (GetAsyncKeyState + Raw Input WM_INPUT) e envio via SendInput."""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes
from typing import Optional

import numpy as np

from minerbot.models.domain import KEY_NAMES

IS_WINDOWS = sys.platform == "win32"

# Virtual-Key codes
VK_CODES: dict[str, int] = {
    "W": 0x57,
    "A": 0x41,
    "S": 0x53,
    "D": 0x44,
    "Space": 0x20,
    "Shift": 0x10,
    "LMB": 0x01,
}

VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78

# Hardware scan codes (set 1) para SendInput no Minecraft
SCAN_CODES: dict[str, int] = {
    "W": 0x11,
    "A": 0x1E,
    "S": 0x1F,
    "D": 0x20,
    "Space": 0x39,
    "Shift": 0x2A,
}


def is_vk_pressed(vk_code: int) -> bool:
    """Retorna True se a tecla virtual estiver pressionada no momento."""
    if not IS_WINDOWS:
        return False
    state = ctypes.windll.user32.GetAsyncKeyState(vk_code)
    return bool(state & 0x8000)


def read_keys_state() -> np.ndarray:
    """Lê o estado binário das 7 ações [W, A, S, D, Space, Shift, LMB]."""
    arr = np.zeros(len(KEY_NAMES), dtype=np.uint8)
    if not IS_WINDOWS:
        return arr
    user32 = ctypes.windll.user32
    for idx, key_name in enumerate(KEY_NAMES):
        vk = VK_CODES[key_name]
        if user32.GetAsyncKeyState(vk) & 0x8000:
            arr[idx] = 1
    return arr


def is_minecraft_focused() -> bool:
    """Verifica se a janela em primeiro plano contém 'Minecraft' no título."""
    if not IS_WINDOWS:
        return False
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return False
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return "minecraft" in buf.value.lower()


# =====================================================================
# Raw Input (WM_INPUT) para capturar deslocamento físico (dx, dy)
# =====================================================================

class RawMouseTracker:
    """Escuta eventos WM_INPUT em thread dedicada e acumula (dx, dy)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._hwnd: Optional[int] = None

    def start(self) -> None:
        if not IS_WINDOWS or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_message_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if IS_WINDOWS and self._hwnd is not None:
            try:
                import win32api
                import win32con

                win32api.PostMessage(self._hwnd, win32con.WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
            self._hwnd = None

    def consume_delta(self) -> tuple[int, int]:
        with self._lock:
            dx, dy = self._dx, self._dy
            self._dx = 0
            self._dy = 0
            return dx, dy

    def _add_delta(self, dx: int, dy: int) -> None:
        with self._lock:
            self._dx += dx
            self._dy += dy

    def _run_message_loop(self) -> None:
        import win32api
        import win32con
        import win32gui

        WM_INPUT = 0x00FF
        RIDEV_INPUTSINK = 0x00000100
        RID_INPUT = 0x10000003
        RIM_TYPEMOUSE = 0

        class RAWINPUTDEVICE(ctypes.Structure):
            _fields_ = [
                ("usUsagePage", wintypes.USHORT),
                ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD),
                ("hwndTarget", wintypes.HWND),
            ]

        class RAWINPUTHEADER(ctypes.Structure):
            _fields_ = [
                ("dwType", wintypes.DWORD),
                ("dwSize", wintypes.DWORD),
                ("hDevice", wintypes.HANDLE),
                ("wParam", wintypes.WPARAM),
            ]

        class _RAWMOUSE_BUTTONS(ctypes.Structure):
            _fields_ = [
                ("usButtonFlags", wintypes.USHORT),
                ("usButtonData", wintypes.USHORT),
            ]

        class _RAWMOUSE_UNION(ctypes.Union):
            _fields_ = [
                ("ulButtons", wintypes.ULONG),
                ("buttons", _RAWMOUSE_BUTTONS),
            ]

        class RAWMOUSE(ctypes.Structure):
            _anonymous_ = ("u",)
            _fields_ = [
                ("usFlags", wintypes.USHORT),
                ("u", _RAWMOUSE_UNION),
                ("ulRawButtons", wintypes.ULONG),
                ("lLastX", wintypes.LONG),
                ("lLastY", wintypes.LONG),
                ("ulExtraInformation", wintypes.ULONG),
            ]

        class RAWINPUT(ctypes.Structure):
            _fields_ = [
                ("header", RAWINPUTHEADER),
                ("mouse", RAWMOUSE),
            ]

        user32 = ctypes.windll.user32
        tracker = self

        def wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_INPUT:
                size = wintypes.UINT(0)
                user32.GetRawInputData(
                    wintypes.HANDLE(lparam),
                    RID_INPUT,
                    None,
                    ctypes.byref(size),
                    ctypes.sizeof(RAWINPUTHEADER),
                )
                if size.value > 0:
                    buf = (ctypes.c_ubyte * size.value)()
                    copied = user32.GetRawInputData(
                        wintypes.HANDLE(lparam),
                        RID_INPUT,
                        buf,
                        ctypes.byref(size),
                        ctypes.sizeof(RAWINPUTHEADER),
                    )
                    if copied == size.value:
                        raw = ctypes.cast(buf, ctypes.POINTER(RAWINPUT)).contents
                        if raw.header.dwType == RIM_TYPEMOUSE:
                            # Apenas deslocamento relativo (MOUSE_MOVE_RELATIVE == 0)
                            if (raw.mouse.usFlags & 0x01) == 0:
                                tracker._add_delta(int(raw.mouse.lLastX), int(raw.mouse.lLastY))
                return 0
            if msg == win32con.WM_DESTROY:
                win32gui.PostQuitMessage(0)
                return 0
            return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

        wc = win32gui.WNDCLASS()
        wc.lpfnWndProc = wnd_proc
        wc.lpszClassName = f"MinerBotRawInput_{id(self)}"
        wc.hInstance = win32api.GetModuleHandle(None)

        try:
            class_atom = win32gui.RegisterClass(wc)
        except Exception:
            class_atom = wc.lpszClassName

        HWND_MESSAGE = -3
        hwnd = win32gui.CreateWindow(
            class_atom,
            "MinerBotRawInputSink",
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            0,
            wc.hInstance,
            None,
        )
        self._hwnd = hwnd

        rid = RAWINPUTDEVICE()
        rid.usUsagePage = 0x01
        rid.usUsage = 0x02
        rid.dwFlags = RIDEV_INPUTSINK
        rid.hwndTarget = hwnd
        user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(rid))

        while not self._stop_event.is_set():
            win32gui.PumpWaitingMessages()
            self._stop_event.wait(0.005)

        try:
            win32gui.DestroyWindow(hwnd)
        except Exception:
            pass


# =====================================================================
# SendInput via ctypes (movimento relativo + teclado/clique)
# =====================================================================

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


class InputSender:
    """Envia ações de teclado, clique e mouse relativo ao sistema operacional."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._pressed: dict[str, bool] = {name: False for name in KEY_NAMES}

    def send_mouse_move(self, dx: int, dy: int) -> None:
        if self.dry_run or not IS_WINDOWS or (dx == 0 and dy == 0):
            return
        inp = _INPUT(
            type=INPUT_MOUSE,
            mi=_MOUSEINPUT(
                dx=int(dx),
                dy=int(dy),
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE,
                time=0,
                dwExtraInfo=0,
            ),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def set_key_state(self, key_name: str, pressed: bool) -> None:
        if key_name not in self._pressed:
            return
        if self._pressed[key_name] == pressed:
            return
        self._pressed[key_name] = pressed
        if self.dry_run or not IS_WINDOWS:
            return

        if key_name == "LMB":
            flag = MOUSEEVENTF_LEFTDOWN if pressed else MOUSEEVENTF_LEFTUP
            inp = _INPUT(
                type=INPUT_MOUSE,
                mi=_MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0),
            )
            ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
            return

        scan = SCAN_CODES[key_name]
        flags = KEYEVENTF_SCANCODE | (0 if pressed else KEYEVENTF_KEYUP)
        inp = _INPUT(
            type=INPUT_KEYBOARD,
            ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def apply_keys(self, key_vector: np.ndarray | list[int] | list[bool]) -> None:
        for idx, name in enumerate(KEY_NAMES):
            self.set_key_state(name, bool(key_vector[idx]))

    def release_all(self) -> None:
        for name in KEY_NAMES:
            self.set_key_state(name, False)

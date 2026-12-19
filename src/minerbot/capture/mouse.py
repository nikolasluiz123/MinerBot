"""Captura isolada de movimento relativo via Win32 Raw Input."""
import ctypes
import sys
import threading
from ctypes import wintypes
from typing import Optional, Protocol

from minerbot.capture.win32_structs import RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER

IS_WINDOWS = sys.platform == "win32"


class MouseTracker(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def consume_delta(self) -> tuple[int, int]: ...


class RawMouseTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dx = self._dy = 0
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._hwnd: Optional[int] = None

    def start(self) -> None:
        if IS_WINDOWS and self._thread is None:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_message_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if IS_WINDOWS and self._hwnd is not None:
            try:
                import win32api, win32con
                win32api.PostMessage(self._hwnd, win32con.WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = self._hwnd = None

    def consume_delta(self) -> tuple[int, int]:
        with self._lock:
            delta = self._dx, self._dy
            self._dx = self._dy = 0
            return delta

    def _add_delta(self, dx: int, dy: int) -> None:
        with self._lock:
            self._dx += dx
            self._dy += dy

    def _run_message_loop(self) -> None:
        import win32api, win32con, win32gui
        wm_input, ridev_inputsink, rid_input, rim_mouse = 0x00FF, 0x100, 0x10000003, 0
        user32 = ctypes.windll.user32

        def wnd_proc(hwnd, msg, wparam, lparam):
            if msg == wm_input:
                size = wintypes.UINT(0)
                user32.GetRawInputData(wintypes.HANDLE(lparam), rid_input, None,
                                       ctypes.byref(size), ctypes.sizeof(RAWINPUTHEADER))
                if size.value:
                    buf = (ctypes.c_ubyte * size.value)()
                    copied = user32.GetRawInputData(wintypes.HANDLE(lparam), rid_input, buf,
                                                    ctypes.byref(size), ctypes.sizeof(RAWINPUTHEADER))
                    if copied == size.value:
                        raw = ctypes.cast(buf, ctypes.POINTER(RAWINPUT)).contents
                        if raw.header.dwType == rim_mouse and raw.mouse.usFlags & 0x01 == 0:
                            self._add_delta(int(raw.mouse.lLastX), int(raw.mouse.lLastY))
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
            atom = win32gui.RegisterClass(wc)
        except Exception:
            atom = wc.lpszClassName
        hwnd = win32gui.CreateWindow(atom, "MinerBotRawInputSink", 0, 0, 0, 0, 0, 0,
                                     -3, 0, wc.hInstance, None)
        self._hwnd = hwnd
        device = RAWINPUTDEVICE(1, 2, ridev_inputsink, hwnd)
        user32.RegisterRawInputDevices(ctypes.byref(device), 1, ctypes.sizeof(device))
        while not self._stop_event.is_set():
            win32gui.PumpWaitingMessages()
            self._stop_event.wait(0.005)
        try:
            win32gui.DestroyWindow(hwnd)
        except Exception:
            pass

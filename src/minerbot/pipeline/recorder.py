"""Gravador assíncrono a 20 Hz com buffer de descarte (F7) e escrita em HDF5."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np

from minerbot.capture.inputs import (
    RawMouseTracker,
    VK_F6,
    VK_F7,
    VK_F8,
    is_vk_pressed,
    read_keys_state,
)
from minerbot.capture.screen import ScreenCapturer
from minerbot.infrastructure.mc_options import read_mc_options
from minerbot.infrastructure.state_store import StateStore
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    NUM_KEYS,
    RunStage,
    SessionKind,
    SessionState,
    TARGET_FPS,
)

StatusCallback = Callable[[str], None]


class AsyncH5Writer:
    """Thread dedicada para gravar lotes de frames e inputs em frames.h5 sem travar o jogo."""

    def __init__(
        self,
        h5_path: Path,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ) -> None:
        self.h5_path = h5_path
        self.width = width
        self.height = height
        self._queue: queue.Queue[Optional[tuple[np.ndarray, np.ndarray, int, int]]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self.frames_written = 0
        self.error: Optional[Exception] = None

    def start(self) -> None:
        self.h5_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, frame: np.ndarray, keys: np.ndarray, dx: int, dy: int) -> None:
        self._queue.put((frame, keys, dx, dy))

    def stop_and_wait(self) -> int:
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join()
        if self.error is not None:
            raise self.error
        return self.frames_written

    def _run(self) -> None:
        batch_frames: list[np.ndarray] = []
        batch_keys: list[np.ndarray] = []
        batch_dx: list[int] = []
        batch_dy: list[int] = []

        try:
            with h5py.File(self.h5_path, "w") as f:
                ds_frames = f.create_dataset(
                    "frames",
                    shape=(0, self.height, self.width, 3),
                    maxshape=(None, self.height, self.width, 3),
                    dtype="uint8",
                    chunks=(32, self.height, self.width, 3),
                    compression="lzf",
                )
                ds_keys = f.create_dataset(
                    "keys",
                    shape=(0, NUM_KEYS),
                    maxshape=(None, NUM_KEYS),
                    dtype="uint8",
                    chunks=(128, NUM_KEYS),
                )
                ds_dx = f.create_dataset(
                    "mouse_dx",
                    shape=(0,),
                    maxshape=(None,),
                    dtype="int32",
                    chunks=(256,),
                )
                ds_dy = f.create_dataset(
                    "mouse_dy",
                    shape=(0,),
                    maxshape=(None,),
                    dtype="int32",
                    chunks=(256,),
                )

                def flush() -> None:
                    if not batch_frames:
                        return
                    n = len(batch_frames)
                    cur = self.frames_written
                    new_total = cur + n
                    ds_frames.resize((new_total, self.height, self.width, 3))
                    ds_keys.resize((new_total, NUM_KEYS))
                    ds_dx.resize((new_total,))
                    ds_dy.resize((new_total,))

                    ds_frames[cur:new_total] = np.stack(batch_frames, axis=0)
                    ds_keys[cur:new_total] = np.stack(batch_keys, axis=0)
                    ds_dx[cur:new_total] = np.asarray(batch_dx, dtype=np.int32)
                    ds_dy[cur:new_total] = np.asarray(batch_dy, dtype=np.int32)

                    self.frames_written = new_total
                    batch_frames.clear()
                    batch_keys.clear()
                    batch_dx.clear()
                    batch_dy.clear()

                while True:
                    item = self._queue.get()
                    if item is None:
                        flush()
                        f.flush()
                        break
                    frame, keys, dx, dy = item
                    batch_frames.append(frame)
                    batch_keys.append(keys)
                    batch_dx.append(dx)
                    batch_dy.append(dy)
                    if len(batch_frames) >= 32:
                        flush()
        except Exception as exc:
            self.error = exc


class SessionRecorder:
    """Loop de gravação sincronizada (20 Hz) com atalhos F6/F7/F8."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        state_store: StateStore,
        fps: int = TARGET_FPS,
        discard_seconds: int = 5,
    ) -> None:
        self.workspace = workspace
        self.state_store = state_store
        self.fps = fps
        self.discard_capacity = max(1, discard_seconds * fps)

    def record(
        self,
        session_name: str,
        kind: SessionKind = SessionKind.SESSAO,
        start_paused: bool = False,
        on_status: Optional[StatusCallback] = None,
    ) -> SessionState:
        existing = any(item.name == session_name for item in self.state_store.list_sessions())
        if existing:
            raise ValueError(f"Já existe uma sessão com o nome '{session_name}'. Escolha outro nome.")
        h5_path = self.workspace.session_h5_path(session_name, kind)
        state = SessionState(
            name=session_name,
            kind=kind,
            stage=RunStage.RECORDING,
            fps=self.fps,
            mc_options=read_mc_options(),
        )
        self.state_store.save_session_state(state)

        capturer = ScreenCapturer(FRAME_WIDTH, FRAME_HEIGHT)
        mouse_tracker = RawMouseTracker()
        writer = AsyncH5Writer(h5_path, FRAME_WIDTH, FRAME_HEIGHT)

        ring_buffer: deque[tuple[np.ndarray, np.ndarray, int, int]] = deque(
            maxlen=self.discard_capacity
        )
        paused = start_paused
        prev_f6 = False
        prev_f7 = False

        def notify(msg: str) -> None:
            if on_status is not None:
                on_status(msg)

        writer.start()
        capturer.start()
        mouse_tracker.start()

        interval = 1.0 / self.fps
        notify(
            f"Gravação '{session_name}' iniciada ({'PAUSADA' if paused else 'GRAVANDO'}). "
            "[F6] Pausar/Retomar | [F7] Descartar 5s | [F8 / Ctrl+C] Finalizar"
        )

        try:
            while True:
                t0 = time.perf_counter()

                f8_now = is_vk_pressed(VK_F8)
                if f8_now:
                    notify("F8 pressionado: encerrando gravação...")
                    break

                f6_now = is_vk_pressed(VK_F6)
                if f6_now and not prev_f6:
                    paused = not paused
                    mouse_tracker.consume_delta()
                    notify("Gravação PAUSADA (F6)." if paused else "Gravação RETOMADA (F6).")
                prev_f6 = f6_now

                f7_now = is_vk_pressed(VK_F7)
                if f7_now and not prev_f7:
                    discarded = len(ring_buffer)
                    ring_buffer.clear()
                    notify(f"Buffer limpo (F7): {discarded} frames (~5s) descartados.")
                prev_f7 = f7_now

                if not paused:
                    frame = capturer.grab()
                    keys = read_keys_state()
                    dx, dy = mouse_tracker.consume_delta()
                    if frame is not None:
                        if len(ring_buffer) == self.discard_capacity:
                            oldest = ring_buffer.popleft()
                            writer.enqueue(*oldest)
                        ring_buffer.append((frame, keys, dx, dy))
                else:
                    mouse_tracker.consume_delta()

                elapsed = time.perf_counter() - t0
                sleep_for = interval - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except KeyboardInterrupt:
            notify("Ctrl+C recebido: finalizando gravação com segurança...")
        finally:
            while ring_buffer:
                writer.enqueue(*ring_buffer.popleft())
            total_frames = writer.stop_and_wait()
            mouse_tracker.stop()
            capturer.close()

            state.frame_count = total_frames
            state.duration_seconds = round(total_frames / max(1, self.fps), 2)
            state.stage = RunStage.RECORDED if total_frames > 0 else RunStage.FAILED
            if total_frames == 0:
                state.error_message = "Nenhum frame capturado."
            self.state_store.save_session_state(state)

        return state

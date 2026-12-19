"""Gravador assíncrono a 20 Hz com buffer de descarte (F7) e escrita em HDF5."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np

from minerbot.capture.keyboard import (
    VK_F6,
    VK_F7,
    VK_F8,
    is_vk_pressed,
    read_keys_state,
)
from minerbot.capture.mouse import RawMouseTracker
from minerbot.capture.screen import DxcamScreenCapturer
from minerbot.pipeline.timing import LoopPacer
from minerbot.pipeline.hotkeys import HotkeyEdgeDetector
from minerbot.pipeline.buffer import DiscardRingBuffer
from minerbot.infrastructure.mc_options import read_mc_options
from minerbot.infrastructure.session_repo import SessionRepository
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
        H5BatchWriter.write(self)


class H5BatchWriter:
    @staticmethod
    def write(writer) -> None:
        batch_frames: list[np.ndarray] = []
        batch_keys: list[np.ndarray] = []
        batch_dx: list[int] = []
        batch_dy: list[int] = []

        try:
            with h5py.File(writer.h5_path, "w") as f:
                ds_frames = f.create_dataset(
                    "frames",
                    shape=(0, writer.height, writer.width, 3),
                    maxshape=(None, writer.height, writer.width, 3),
                    dtype="uint8",
                    chunks=(32, writer.height, writer.width, 3),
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
                    cur = writer.frames_written
                    new_total = cur + n
                    ds_frames.resize((new_total, writer.height, writer.width, 3))
                    ds_keys.resize((new_total, NUM_KEYS))
                    ds_dx.resize((new_total,))
                    ds_dy.resize((new_total,))

                    ds_frames[cur:new_total] = np.stack(batch_frames, axis=0)
                    ds_keys[cur:new_total] = np.stack(batch_keys, axis=0)
                    ds_dx[cur:new_total] = np.asarray(batch_dx, dtype=np.int32)
                    ds_dy[cur:new_total] = np.asarray(batch_dy, dtype=np.int32)

                    writer.frames_written = new_total
                    batch_frames.clear()
                    batch_keys.clear()
                    batch_dx.clear()
                    batch_dy.clear()

                while True:
                    item = writer._queue.get()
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
            writer.error = exc


class SessionRecorder:
    """Loop de gravação sincronizada (20 Hz) com atalhos F6/F7/F8."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        session_repository: SessionRepository,
        fps: int = TARGET_FPS,
        discard_seconds: int = 5,
        capturer_factory=DxcamScreenCapturer,
        mouse_tracker_factory=RawMouseTracker,
        writer_factory=AsyncH5Writer,
        key_reader=read_keys_state,
        hotkey_reader=is_vk_pressed,
        options_reader=read_mc_options,
        capturer_starter=None,
        mouse_tracker_starter=None,
        pacer_factory=LoopPacer,
        ring_buffer_factory=DiscardRingBuffer,
    ) -> None:
        self.workspace = workspace
        self.session_repository = session_repository
        self.fps = fps
        self.discard_capacity = max(1, discard_seconds * fps)
        self.capturer_factory = capturer_factory
        self.mouse_tracker_factory = mouse_tracker_factory
        self.writer_factory = writer_factory
        self.key_reader = key_reader
        self.hotkey_reader = hotkey_reader
        self.options_reader = options_reader
        self.capturer_starter = capturer_starter or (lambda resource: resource.start())
        self.mouse_tracker_starter = mouse_tracker_starter or (lambda resource: resource.start())
        self.pacer_factory = pacer_factory
        self.ring_buffer_factory = ring_buffer_factory

    def record(self, session_name: str, kind: SessionKind = SessionKind.SESSAO,
               start_paused: bool = False,
               on_status: Optional[StatusCallback] = None) -> SessionState:
        self._ensure_name_available(session_name)
        state = self._create_session_state(session_name, kind)
        h5_path = self.workspace.session_h5_path(session_name, kind)
        self.session_repository.save(state)
        loop = SessionRecordingLoop(self, state, h5_path, start_paused, on_status)
        return loop.run()

    def _ensure_name_available(self, session_name: str) -> None:
        if any(item.name == session_name for item in self.session_repository.list()):
            raise ValueError(f"Já existe uma sessão com o nome '{session_name}'. Escolha outro nome.")

    def _create_session_state(self, session_name: str, kind: SessionKind) -> SessionState:
        return SessionState(name=session_name, kind=kind, stage=RunStage.RECORDING,
                            fps=self.fps, mc_options=self.options_reader())


class SessionRecordingLoop:
    """Executa um loop de gravação com recursos fornecidos pelo chamador."""

    def __init__(self, recorder, state: SessionState, h5_path: Path, start_paused: bool,
                 on_status: Optional[StatusCallback]) -> None:
        self.recorder = recorder
        self.state = state
        self.h5_path = h5_path
        self.paused = start_paused
        self.on_status = on_status
        self.capturer = recorder.capturer_factory(FRAME_WIDTH, FRAME_HEIGHT)
        self.mouse_tracker = recorder.mouse_tracker_factory()
        self.writer = recorder.writer_factory(h5_path, FRAME_WIDTH, FRAME_HEIGHT)
        self.ring_buffer = recorder.ring_buffer_factory(recorder.discard_capacity)
        self.edges = HotkeyEdgeDetector()

    def run(self) -> SessionState:
        self.writer.start()
        self.recorder.capturer_starter(self.capturer)
        self.recorder.mouse_tracker_starter(self.mouse_tracker)
        pacer = self.recorder.pacer_factory(self.recorder.fps)
        self._notify(
            f"Gravação '{self.state.name}' iniciada ({'PAUSADA' if self.paused else 'GRAVANDO'}). "
            "[F6] Pausar/Retomar | [F7] Descartar 5s | [F8 / Ctrl+C] Finalizar"
        )
        try:
            self._run_ticks(pacer)
        except KeyboardInterrupt:
            self._notify("Ctrl+C recebido: finalizando gravação com segurança...")
        finally:
            self._finalize()
        return self.state

    def _run_ticks(self, pacer) -> None:
        while True:
            pacer.tick()
            if self._finish_requested():
                break
            self._process_hotkeys()
            self._capture_tick()
            pacer.sleep_remaining()

    def _finish_requested(self) -> bool:
        if not self.recorder.hotkey_reader(VK_F8):
            return False
        self._notify("F8 pressionado: encerrando gravação...")
        return True

    def _process_hotkeys(self) -> None:
        if self.edges.just_pressed(VK_F6, self.recorder.hotkey_reader(VK_F6)):
            self.paused = not self.paused
            self.mouse_tracker.consume_delta()
            self._notify("Gravação PAUSADA (F6)." if self.paused else "Gravação RETOMADA (F6).")
        if self.edges.just_pressed(VK_F7, self.recorder.hotkey_reader(VK_F7)):
            discarded = len(self.ring_buffer)
            self.ring_buffer.clear()
            self._notify(f"Buffer limpo (F7): {discarded} frames (~5s) descartados.")

    def _capture_tick(self) -> None:
        if self.paused:
            self.mouse_tracker.consume_delta()
            return
        frame = self.capturer.grab()
        keys = self.recorder.key_reader()
        dx, dy = self.mouse_tracker.consume_delta()
        if frame is not None:
            oldest = self.ring_buffer.push((frame, keys, dx, dy))
            if oldest is not None:
                self.writer.enqueue(*oldest)

    def _finalize(self) -> None:
        for item in self.ring_buffer.drain():
            self.writer.enqueue(*item)
        total_frames = self.writer.stop_and_wait()
        self.mouse_tracker.stop()
        self.capturer.close()
        self.state.frame_count = total_frames
        self.state.duration_seconds = round(total_frames / max(1, self.recorder.fps), 2)
        self.state.stage = RunStage.RECORDED if total_frames > 0 else RunStage.FAILED
        if total_frames == 0:
            self.state.error_message = "Nenhum frame capturado."
        self.recorder.session_repository.save(self.state)

    def _notify(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)

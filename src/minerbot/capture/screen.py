"""Captura de tela via dxcam e pré-processamento compartilhado."""

from __future__ import annotations

from typing import Optional, Protocol

import cv2
import numpy as np

from minerbot.models.domain import FRAME_HEIGHT, FRAME_WIDTH


def preprocess_frame(
    frame: np.ndarray,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> np.ndarray:
    """Redimensiona frame RGB para a resolução de entrada da rede (uint8)."""
    if frame.shape[1] != width or frame.shape[0] != height:
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    else:
        resized = frame
    if resized.dtype != np.uint8:
        resized = np.clip(resized, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(resized)


class FrameCapturer(Protocol):
    def start(self) -> None: ...
    def grab(self) -> Optional[np.ndarray]: ...
    def close(self) -> None: ...


class DxcamScreenCapturer:
    """Wrapper sobre dxcam para captura rápida de tela em RGB."""

    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT, camera_factory=None) -> None:
        self.width = width
        self.height = height
        self._camera = None
        self._last_frame: Optional[np.ndarray] = None
        self._camera_factory = camera_factory

    def start(self) -> None:
        if self._camera is not None:
            return
        if self._camera_factory is None:
            import dxcam
            self._camera_factory = dxcam.create
        self._camera = self._camera_factory(output_color="RGB")

    def set_camera_factory(self, factory) -> None:
        """Injeta factory para testes antes de iniciar a captura."""
        self._camera_factory = factory

    def grab(self) -> Optional[np.ndarray]:
        if self._camera is None:
            self.start()
        frame = self._camera.grab()
        if frame is None:
            return self._last_frame
        processed = preprocess_frame(frame, self.width, self.height)
        self._last_frame = processed
        return processed

    def close(self) -> None:
        if self._camera is not None:
            try:
                del self._camera
            finally:
                self._camera = None
                self._last_frame = None

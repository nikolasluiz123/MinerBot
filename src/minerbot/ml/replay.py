"""Reprodução frame a frame de sessões HDF5."""
from pathlib import Path
import cv2
import h5py
import torch
from minerbot.ml.dataset import normalize_single_frame, discretize_value
from minerbot.ml.hud import HudRenderer
from minerbot.models.domain import MOUSE_X_BUCKETS, MOUSE_Y_BUCKETS


class ReplayPlayer:
    def __init__(self, renderer=None, cv_module=cv2) -> None:
        self.renderer = renderer or HudRenderer()
        self.cv = cv_module

    @torch.inference_mode()
    def play(self, model, cfg, device, model_name: str, path: Path,
             key_threshold: float = 0.5) -> None:
        hidden = None
        paused = False
        delay_ms = max(1, int(1000 / cfg.fps))
        with h5py.File(path, "r") as f:
            n_frames = int(f["frames"].shape[0])
            idx = 0
            while idx < n_frames:
                if not paused:
                    frame = f["frames"][idx]
                    keys = f["keys"][idx]
                    dx = MOUSE_X_BUCKETS[discretize_value(int(f["mouse_dx"][idx]), MOUSE_X_BUCKETS)]
                    dy = MOUSE_Y_BUCKETS[discretize_value(int(f["mouse_dy"][idx]), MOUSE_Y_BUCKETS)]
                    lk, lmx, lmy, hidden = model.step(normalize_single_frame(frame).to(device), hidden=hidden)
                    pred_keys = (torch.sigmoid(lk[0]) >= key_threshold).cpu().numpy().astype("uint8")
                    pred_dx = MOUSE_X_BUCKETS[int(lmx[0].argmax().item())]
                    pred_dy = MOUSE_Y_BUCKETS[int(lmy[0].argmax().item())]
                    canvas = self.renderer.render(frame, keys, dx, dy, pred_keys, pred_dx,
                                                  pred_dy, idx + 1, n_frames, model_name)
                    self.cv.imshow(f"MinerBot Replay - {model_name}", canvas)
                    idx += 1
                key = self.cv.waitKey(delay_ms) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
        self.cv.destroyAllWindows()

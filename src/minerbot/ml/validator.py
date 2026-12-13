"""Validação offline (F1-score e acurácia) e replay visual com HUD OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from minerbot.infrastructure.state_store import StateStore
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.ml.dataset import (
    MiningSequenceDataset,
    discretize_value,
    normalize_single_frame,
    split_sessions_by_name,
)
from minerbot.ml.model import MinerNet
from minerbot.models.domain import (
    KEY_NAMES,
    MOUSE_X_BUCKETS,
    MOUSE_Y_BUCKETS,
    NUM_KEYS,
    PipelineConfig,
)


@dataclass
class ValidationReport:
    model_name: str
    sessions_evaluated: list[str]
    key_f1: dict[str, float]
    mean_key_f1: float
    mouse_x_acc: float
    mouse_y_acc: float
    total_samples: int


def load_trained_model(
    model_name: str,
    workspace: WorkspaceManager,
    state_store: StateStore,
    device: Optional[torch.device] = None,
) -> tuple[MinerNet, PipelineConfig, torch.device]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_path = workspace.best_model_path(model_name)
    if not best_path.exists():
        raise FileNotFoundError(f"Checkpoint '{best_path}' não encontrado.")

    ckpt = torch.load(best_path, map_location=dev, weights_only=False)
    state = state_store.load_model_state(model_name)
    if state is not None:
        cfg = state.config
    elif "config" in ckpt:
        cfg = PipelineConfig.model_validate(ckpt["config"])
    else:
        cfg = PipelineConfig()

    model = MinerNet(backbone=cfg.backbone, pretrained=False).to(dev)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    return model, cfg, dev


@torch.inference_mode()
def evaluate_model(
    model_name: str,
    workspace: WorkspaceManager,
    state_store: StateStore,
    key_threshold: float = 0.5,
) -> ValidationReport:
    """Calcula F1-score por tecla e acurácia dos buckets de mouse nas sessões de validação."""
    model, cfg, device = load_trained_model(model_name, workspace, state_store)
    sessions = state_store.list_recorded_session_paths(include_corrections=True)
    if not sessions:
        raise RuntimeError("Nenhuma sessão gravada encontrada para validação.")

    _, val_items = split_sessions_by_name(sessions, val_split=cfg.val_split, seed=cfg.seed)
    val_paths = [p for _, p in val_items]
    val_names = [label for label, _ in val_items]

    ds = MiningSequenceDataset(val_paths, sequence_length=cfg.sequence_length, stride=cfg.sequence_length)
    if len(ds) == 0:
        ds = MiningSequenceDataset(val_paths, sequence_length=cfg.sequence_length, stride=1)
    if len(ds) == 0:
        raise RuntimeError("Sessões de validação insuficientes para o janelamento configurado.")

    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    tp = np.zeros(NUM_KEYS, dtype=np.int64)
    fp = np.zeros(NUM_KEYS, dtype=np.int64)
    fn = np.zeros(NUM_KEYS, dtype=np.int64)
    mx_correct = 0
    my_correct = 0
    total = 0

    try:
        for frames, keys_y, mx_y, my_y in loader:
            frames = frames.to(device)
            lk, lmx, lmy, _ = model(frames)

            pred_keys = (torch.sigmoid(lk) >= key_threshold).cpu().numpy().reshape(-1, NUM_KEYS)
            true_keys = (keys_y >= 0.5).numpy().reshape(-1, NUM_KEYS)

            tp += np.logical_and(pred_keys == 1, true_keys == 1).sum(axis=0)
            fp += np.logical_and(pred_keys == 1, true_keys == 0).sum(axis=0)
            fn += np.logical_and(pred_keys == 0, true_keys == 1).sum(axis=0)

            pred_mx = lmx.argmax(dim=-1).cpu().numpy().reshape(-1)
            true_mx = mx_y.numpy().reshape(-1)
            pred_my = lmy.argmax(dim=-1).cpu().numpy().reshape(-1)
            true_my = my_y.numpy().reshape(-1)

            mx_correct += int((pred_mx == true_mx).sum())
            my_correct += int((pred_my == true_my).sum())
            total += int(true_mx.shape[0])
    finally:
        ds.close()

    key_f1: dict[str, float] = {}
    for idx, name in enumerate(KEY_NAMES):
        denom = 2 * tp[idx] + fp[idx] + fn[idx]
        key_f1[name] = float((2 * tp[idx]) / denom) if denom > 0 else 0.0

    mean_f1 = float(np.mean(list(key_f1.values())))
    return ValidationReport(
        model_name=model_name,
        sessions_evaluated=val_names,
        key_f1=key_f1,
        mean_key_f1=mean_f1,
        mouse_x_acc=float(mx_correct / max(1, total)),
        mouse_y_acc=float(my_correct / max(1, total)),
        total_samples=total,
    )


def _format_active_keys(vec: np.ndarray | list[int]) -> str:
    active = [name for idx, name in enumerate(KEY_NAMES) if vec[idx]]
    return " ".join(active) if active else "-"


@torch.inference_mode()
def replay_session_with_hud(
    model_name: str,
    session_h5_path: Path,
    workspace: WorkspaceManager,
    state_store: StateStore,
    key_threshold: float = 0.5,
) -> None:
    """Abre janela OpenCV comparando ações reais (verde) vs previsões da IA (vermelho)."""
    model, cfg, device = load_trained_model(model_name, workspace, state_store)

    hidden: Optional[torch.Tensor] = None
    paused = False
    delay_ms = max(1, int(1000 / cfg.fps))

    with h5py.File(session_h5_path, "r") as f:
        frames = f["frames"]
        keys = f["keys"]
        mouse_dx = f["mouse_dx"]
        mouse_dy = f["mouse_dy"]
        n_frames = int(frames.shape[0])

        idx = 0
        while idx < n_frames:
            if not paused:
                frame_rgb = frames[idx]
                true_k = keys[idx]
                true_dx = MOUSE_X_BUCKETS[discretize_value(int(mouse_dx[idx]), MOUSE_X_BUCKETS)]
                true_dy = MOUSE_Y_BUCKETS[discretize_value(int(mouse_dy[idx]), MOUSE_Y_BUCKETS)]

                inp = normalize_single_frame(frame_rgb).to(device)
                lk, lmx, lmy, hidden = model.step(inp, hidden=hidden)

                pred_k = (torch.sigmoid(lk[0]) >= key_threshold).cpu().numpy().astype(np.uint8)
                pred_dx = MOUSE_X_BUCKETS[int(lmx[0].argmax().item())]
                pred_dy = MOUSE_Y_BUCKETS[int(lmy[0].argmax().item())]

                canvas = cv2.resize(
                    cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
                    (800, 450),
                    interpolation=cv2.INTER_NEAREST,
                )
                cv2.rectangle(canvas, (10, 10), (790, 95), (0, 0, 0), -1)
                cv2.putText(
                    canvas,
                    f"REAL (Verde): [{_format_active_keys(true_k)}]  dx={true_dx:+d} dy={true_dy:+d}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 230, 0),
                    2,
                )
                cv2.putText(
                    canvas,
                    f"IA   (Verm.): [{_format_active_keys(pred_k)}]  dx={pred_dx:+d} dy={pred_dy:+d}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 60, 255),
                    2,
                )
                cv2.putText(
                    canvas,
                    f"Frame {idx + 1}/{n_frames} | [Espaco] Pausa | [Q] Sair",
                    (20, 435),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 230, 230),
                    1,
                )
                cv2.imshow(f"MinerBot Replay - {model_name}", canvas)
                idx += 1

            key = cv2.waitKey(delay_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused

    cv2.destroyAllWindows()

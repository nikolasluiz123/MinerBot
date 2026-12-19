"""Execução de batches para treino e validação."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from minerbot.ml.loss import MultiHeadLoss
from minerbot.ml.model import MinerNet
from minerbot.models.domain import PipelineConfig


class TrainingBatchRunner:
    def __init__(self, device: torch.device):
        self.device = device

    @staticmethod
    def _loss(outputs, labels, criteria, cfg):
        return MultiHeadLoss(*criteria, cfg.lambda_x, cfg.lambda_y)(*outputs, *labels)

    def train_epoch(self, model: MinerNet, loader: DataLoader, optimizer,
                    scaler: torch.amp.GradScaler, key_criterion: nn.Module,
                    x_criterion: nn.Module, y_criterion: nn.Module,
                    cfg: PipelineConfig, amp_enabled: bool) -> float:
        model.train()
        total_loss = steps = 0
        criteria = (key_criterion, x_criterion, y_criterion)
        for frames, keys, mouse_x, mouse_y in loader:
            batch = [item.to(self.device, non_blocking=True)
                     for item in (frames, keys, mouse_x, mouse_y)]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                outputs = model(batch[0])[:3]
                loss = self._loss(outputs, batch[1:], criteria, cfg)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            steps += 1
        return total_loss / max(1, steps)

    @torch.inference_mode()
    def validate_epoch(self, model: MinerNet, loader: DataLoader,
                       key_criterion: nn.Module, x_criterion: nn.Module,
                       y_criterion: nn.Module, cfg: PipelineConfig,
                       amp_enabled: bool) -> float:
        if len(loader) == 0:
            return 0.0
        model.eval()
        total_loss = steps = 0
        criteria = (key_criterion, x_criterion, y_criterion)
        for frames, keys, mouse_x, mouse_y in loader:
            batch = [item.to(self.device, non_blocking=True)
                     for item in (frames, keys, mouse_x, mouse_y)]
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                outputs = model(batch[0])[:3]
                loss = self._loss(outputs, batch[1:], criteria, cfg)
            total_loss += float(loss.item())
            steps += 1
        return total_loss / max(1, steps)

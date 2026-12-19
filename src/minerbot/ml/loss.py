"""Loss multi-head combinada para teclas e buckets do mouse."""
import torch
import torch.nn as nn
from minerbot.models.domain import NUM_MOUSE_X, NUM_MOUSE_Y


class MultiHeadLoss:
    def __init__(self, key_criterion: nn.Module, mouse_x_criterion: nn.Module,
                 mouse_y_criterion: nn.Module, lambda_x: float, lambda_y: float) -> None:
        self.key_criterion = key_criterion
        self.mouse_x_criterion = mouse_x_criterion
        self.mouse_y_criterion = mouse_y_criterion
        self.lambda_x = lambda_x
        self.lambda_y = lambda_y

    def __call__(self, logits_keys: torch.Tensor, logits_mx: torch.Tensor, logits_my: torch.Tensor,
                 keys_y: torch.Tensor, mx_y: torch.Tensor, my_y: torch.Tensor) -> torch.Tensor:
        loss_keys = self.key_criterion(logits_keys, keys_y)
        loss_x = self.mouse_x_criterion(logits_mx.reshape(-1, NUM_MOUSE_X), mx_y.reshape(-1))
        loss_y = self.mouse_y_criterion(logits_my.reshape(-1, NUM_MOUSE_Y), my_y.reshape(-1))
        return loss_keys + self.lambda_x * loss_x + self.lambda_y * loss_y

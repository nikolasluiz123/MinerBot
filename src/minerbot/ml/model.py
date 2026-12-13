"""Arquitetura neural CNN + GRU + Multi-Head para controle em tempo real."""

from __future__ import annotations

from typing import Optional

import timm
import torch
import torch.nn as nn

from minerbot.models.domain import NUM_KEYS, NUM_MOUSE_X, NUM_MOUSE_Y


class MinerNet(nn.Module):
    """Encoder visual (timm) + GRU temporal + 3 cabeças de ação."""

    def __init__(
        self,
        backbone: str = "mobilenetv3_small_100",
        pretrained: bool = True,
        hidden_size: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.hidden_size = hidden_size

        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 90, 160)
            feature_dim = int(self.encoder(dummy).shape[-1])

        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.head_keys = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_KEYS),
        )
        self.head_mouse_x = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_MOUSE_X),
        )
        self.head_mouse_y = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_MOUSE_Y),
        )

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Executa forward para sequência (B, T, C, H, W) ou frame único (B, C, H, W)."""
        single_step = x.ndim == 4
        if single_step:
            x = x.unsqueeze(1)

        batch_size, seq_len, c, h, w = x.shape
        flat = x.reshape(batch_size * seq_len, c, h, w)
        feats = self.encoder(flat)
        feats = feats.reshape(batch_size, seq_len, -1)

        gru_out, next_hidden = self.gru(feats, hidden)
        logits_keys = self.head_keys(gru_out)
        logits_mx = self.head_mouse_x(gru_out)
        logits_my = self.head_mouse_y(gru_out)

        if single_step:
            logits_keys = logits_keys.squeeze(1)
            logits_mx = logits_mx.squeeze(1)
            logits_my = logits_my.squeeze(1)

        return logits_keys, logits_mx, logits_my, next_hidden

    @torch.inference_mode()
    def step(
        self,
        frame: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inferência incremental de 1 frame (1, C, H, W) mantendo estado oculto h_t."""
        return self.forward(frame, hidden=hidden)

"""Leitura e persistência de checkpoints de modelos."""
from pathlib import Path
import torch
from minerbot.ml.model import MinerNet
from minerbot.models.domain import PipelineConfig


class CheckpointManager:
    def __init__(self, map_location=None) -> None:
        self.map_location = map_location

    def load(self, path: Path, map_location=None) -> dict:
        return torch.load(path, map_location=map_location or self.map_location, weights_only=False)

    def save(self, path: Path, checkpoint: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)

    def create_model(self, checkpoint: dict, config: PipelineConfig, device: torch.device) -> MinerNet:
        model = MinerNet(backbone=config.backbone, pretrained=False,
                         frame_width=config.frame_width, frame_height=config.frame_height).to(device)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        model.eval()
        return model

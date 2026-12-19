"""Política de inferência e amostragem das ações do modelo."""
import torch
from minerbot.ml.dataset import normalize_single_frame
from minerbot.models.domain import MOUSE_X_BUCKETS, MOUSE_Y_BUCKETS


def sample_mouse_bucket(logits: torch.Tensor, buckets: tuple[int, ...], temperature: float, top_k: int) -> int:
    count = min(top_k, logits.numel())
    values, indices = torch.topk(logits, k=count)
    probabilities = torch.softmax(values / temperature, dim=-1)
    choice = torch.multinomial(probabilities, num_samples=1)
    return buckets[int(indices[choice].item())]


class ActionPolicy:
    def predict(self, model, frame, hidden, device, cfg, key_threshold: float):
        with torch.inference_mode():
            inp = normalize_single_frame(frame).to(device)
            key_logits, mouse_x_logits, mouse_y_logits, hidden = model.step(inp, hidden=hidden)
            keys = (torch.sigmoid(key_logits[0]) >= key_threshold).cpu().numpy()
            dx = sample_mouse_bucket(mouse_x_logits[0], MOUSE_X_BUCKETS,
                                     cfg.mouse_temperature, cfg.mouse_top_k)
            dy = sample_mouse_bucket(mouse_y_logits[0], MOUSE_Y_BUCKETS,
                                     cfg.mouse_temperature, cfg.mouse_top_k)
        return keys, dx, dy, hidden

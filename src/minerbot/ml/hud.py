"""Renderização do comparativo real e previsto no replay."""
import cv2
import numpy as np
from minerbot.models.domain import KEY_NAMES


class HudRenderer:
    @staticmethod
    def _keys(vec) -> str:
        active = [name for idx, name in enumerate(KEY_NAMES) if vec[idx]]
        return " ".join(active) if active else "-"

    def render(self, frame_rgb: np.ndarray, true_keys, true_dx: int, true_dy: int,
               pred_keys, pred_dx: int, pred_dy: int, index: int, total: int,
               model_name: str) -> np.ndarray:
        canvas = cv2.resize(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), (800, 450),
                            interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (10, 10), (790, 95), (0, 0, 0), -1)
        cv2.putText(canvas, f"REAL (Verde): [{self._keys(true_keys)}]  dx={true_dx:+d} dy={true_dy:+d}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 0), 2)
        cv2.putText(canvas, f"IA   (Verm.): [{self._keys(pred_keys)}]  dx={pred_dx:+d} dy={pred_dy:+d}",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 60, 255), 2)
        cv2.putText(canvas, f"Frame {index}/{total} | [Espaco] Pausa | [Q] Sair",
                    (20, 435), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        return canvas

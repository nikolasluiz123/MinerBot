"""Acumulação e cálculo das métricas de validação."""
import numpy as np
from minerbot.models.domain import KEY_NAMES, MOUSE_X_BUCKETS, MOUSE_Y_BUCKETS, NUM_KEYS


class MetricsAccumulator:
    def __init__(self) -> None:
        self.tp = np.zeros(NUM_KEYS, dtype=np.int64)
        self.fp = np.zeros(NUM_KEYS, dtype=np.int64)
        self.fn = np.zeros(NUM_KEYS, dtype=np.int64)
        self.mx_correct = self.my_correct = self.total = 0
        self.mx_error = self.my_error = 0.0
        self.sessions: dict[str, dict] = {}

    def add_batch(self, session: str, pred_keys, true_keys, pred_mx, true_mx, pred_my, true_my) -> None:
        tp = np.logical_and(pred_keys == 1, true_keys == 1).sum(axis=0)
        fp = np.logical_and(pred_keys == 1, true_keys == 0).sum(axis=0)
        fn = np.logical_and(pred_keys == 0, true_keys == 1).sum(axis=0)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        sx = np.abs(np.asarray(MOUSE_X_BUCKETS)[pred_mx] - np.asarray(MOUSE_X_BUCKETS)[true_mx])
        sy = np.abs(np.asarray(MOUSE_Y_BUCKETS)[pred_my] - np.asarray(MOUSE_Y_BUCKETS)[true_my])
        count = len(true_mx)
        self.mx_correct += int((pred_mx == true_mx).sum())
        self.my_correct += int((pred_my == true_my).sum())
        self.mx_error += float(sx.sum())
        self.my_error += float(sy.sum())
        self.total += count
        row = self.sessions.setdefault(session, {"tp": np.zeros(NUM_KEYS, dtype=np.int64),
            "fp": np.zeros(NUM_KEYS, dtype=np.int64), "fn": np.zeros(NUM_KEYS, dtype=np.int64),
            "x_ok": 0, "y_ok": 0, "x_error": 0.0, "y_error": 0.0, "samples": 0})
        row["tp"] += tp
        row["fp"] += fp
        row["fn"] += fn
        row["x_ok"] += int((pred_mx == true_mx).sum())
        row["y_ok"] += int((pred_my == true_my).sum())
        row["x_error"] += float(sx.sum())
        row["y_error"] += float(sy.sum())
        row["samples"] += count

    @staticmethod
    def _f1(tp, fp, fn):
        denominator = 2 * tp + fp + fn
        return np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float),
                         where=denominator > 0)

    def report(self):
        key_f1 = {name: float(value) for name, value in zip(KEY_NAMES, self._f1(self.tp, self.fp, self.fn))}
        session_metrics = {}
        for label, row in self.sessions.items():
            f1 = self._f1(row["tp"], row["fp"], row["fn"])
            n = max(1, row["samples"])
            session_metrics[label] = {"mean_key_f1": float(f1.mean()),
                "mouse_x_acc": row["x_ok"] / n, "mouse_y_acc": row["y_ok"] / n,
                "mouse_x_mae": row["x_error"] / n, "mouse_y_mae": row["y_error"] / n,
                "samples": float(row["samples"])}
        total = max(1, self.total)
        return {"key_f1": key_f1, "mean_key_f1": float(np.mean(list(key_f1.values()))),
                "mouse_x_acc": self.mx_correct / total, "mouse_y_acc": self.my_correct / total,
                "total_samples": self.total, "session_metrics": session_metrics,
                "mouse_x_mae": self.mx_error / total, "mouse_y_mae": self.my_error / total}

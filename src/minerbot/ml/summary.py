"""Montagem do resumo de frames e janelas usados no treino."""
from pathlib import Path
import h5py


class DatasetSummaryBuilder:
    @staticmethod
    def _frame_counts(items: list[tuple[str, Path]]) -> dict[str, int]:
        counts = {}
        for label, path in items:
            with h5py.File(path, "r") as h5:
                counts[label] = int(h5["frames"].shape[0])
        return counts

    def build(self, train_items, validation_items, train_dataset, validation_dataset,
              sequence_length: int) -> dict:
        train_counts = self._frame_counts(train_items)
        validation_counts = self._frame_counts(validation_items)
        return {
            "total_sessions": len(train_items) + len(validation_items),
            "training_session_count": len(train_items),
            "validation_session_count": len(validation_items),
            "training_frame_count": sum(train_counts.values()),
            "validation_frame_count": sum(validation_counts.values()),
            "training_window_count": len(train_dataset),
            "validation_window_count": len(validation_dataset),
            "sequence_length": sequence_length,
            "training_stride": train_dataset.stride,
            "validation_stride": validation_dataset.stride,
            "training_frames_by_session": train_counts,
            "validation_frames_by_session": validation_counts,
        }

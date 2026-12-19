"""Agregação da cobertura de sessões gravadas por range."""
from minerbot.ml.session_naming import session_range
from minerbot.models.domain import RunStage


class CoverageAnalyzer:
    def summarize(self, sessions):
        grouped: dict[str, dict[str, int | float]] = {}
        for session in sessions:
            if session.stage != RunStage.RECORDED:
                continue
            label = session_range(session.name)
            row = grouped.setdefault(label, {"sessions": 0, "frames": 0, "seconds": 0.0})
            row["sessions"] += 1
            row["frames"] += session.frame_count
            row["seconds"] += session.duration_seconds
        return grouped

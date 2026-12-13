"""Leitura e verificação de consistência do options.txt do Minecraft."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from minerbot.models.domain import McOptions


def default_minecraft_options_path() -> Optional[Path]:
    """Retorna o caminho padrão do options.txt no Windows/Linux se existir."""
    appdata = os.environ.get("APPDATA")
    candidates: list[Path] = []
    if appdata:
        candidates.append(Path(appdata) / ".minecraft" / "options.txt")
    candidates.append(Path.home() / ".minecraft" / "options.txt")
    for path in candidates:
        if path.exists():
            return path
    return None


def _parse_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_bool(value: str) -> Optional[bool]:
    low = value.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return None


def read_mc_options(options_path: Path | str | None = None) -> Optional[McOptions]:
    """Lê fov, mouseSensitivity, rawMouseInput, gamma e guiScale do options.txt."""
    path = Path(options_path) if options_path is not None else default_minecraft_options_path()
    if path is None or not path.exists():
        return None

    raw_map: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        raw_map[key.strip()] = val.strip()

    return McOptions(
        fov=_parse_float(raw_map.get("fov", "")),
        mouse_sensitivity=_parse_float(raw_map.get("mouseSensitivity", "")),
        raw_mouse_input=_parse_bool(raw_map.get("rawMouseInput", "")),
        gamma=_parse_float(raw_map.get("gamma", "")),
        gui_scale=_parse_int(raw_map.get("guiScale", "")),
        source_path=str(path),
    )


def compare_mc_options(
    recorded: Optional[McOptions],
    current: Optional[McOptions],
    tolerance: float = 1e-3,
) -> list[str]:
    """Compara o perfil salvo no modelo com o options.txt atual e retorna alertas."""
    if recorded is None or current is None:
        return []

    warnings: list[str] = []
    if (
        recorded.mouse_sensitivity is not None
        and current.mouse_sensitivity is not None
        and abs(recorded.mouse_sensitivity - current.mouse_sensitivity) > tolerance
    ):
        warnings.append(
            f"mouseSensitivity divergente: modelo={recorded.mouse_sensitivity:.3f}, "
            f"atual={current.mouse_sensitivity:.3f}"
        )

    if (
        recorded.fov is not None
        and current.fov is not None
        and abs(recorded.fov - current.fov) > tolerance
    ):
        warnings.append(
            f"fov divergente: modelo={recorded.fov:.3f}, atual={current.fov:.3f}"
        )

    if (
        recorded.raw_mouse_input is not None
        and current.raw_mouse_input is not None
        and recorded.raw_mouse_input != current.raw_mouse_input
    ):
        warnings.append(
            f"rawMouseInput divergente: modelo={recorded.raw_mouse_input}, "
            f"atual={current.raw_mouse_input}"
        )

    return warnings

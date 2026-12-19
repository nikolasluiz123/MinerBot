"""Utilitários puros para nomes e ranges de sessão."""
import re


def session_range(name: str) -> str:
    match = re.search(r"_(\d+)_(\d+)(?:_\d+)?$", name)
    return f"{match.group(1)}_{match.group(2)}" if match else "sem range"

"""Testes da CLI Typer do MinerBot."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from minerbot.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("workflow", "record", "train", "finetune", "resume", "status", "validate", "play", "sessions"):
        assert cmd in result.stdout


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_sessions_help() -> None:
    result = runner.invoke(app, ["sessions", "--help"])
    assert result.exit_code == 0
    assert "coverage" in result.stdout
    assert "unlock" in result.stdout


def test_unlock_requires_names_or_all() -> None:
    result = runner.invoke(app, ["sessions", "unlock"])
    assert result.exit_code == 2


def test_cli_status_empty_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MINERBOT_WORKSPACE", str(tmp_path / "ws"))
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "Sessões Gravadas" in result.stdout
    assert "Modelos Treinados" in result.stdout

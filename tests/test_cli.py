"""Testes da CLI Typer do MinerBot."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from minerbot.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("iniciar", "gravar", "treinar", "retreinar", "continuar", "status", "validar", "jogar"):
        assert cmd in result.stdout


def test_cli_status_empty_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MINERBOT_WORKSPACE", str(tmp_path / "ws"))
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "Sessões Gravadas" in result.stdout
    assert "Modelos Treinados" in result.stdout

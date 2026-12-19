"""Interface de linha de comando (Typer + Rich) do MinerBot."""

from __future__ import annotations

from datetime import datetime
from io import StringIO
import subprocess
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from minerbot.models.domain import ModelState, PipelineConfig, RunStage
from minerbot.ml.dataset import session_range
from minerbot.pipeline.orchestrator import Orchestrator

app = typer.Typer(
    name="minerbot",
    help="Agente autônomo de mineração no Minecraft via Imitation Learning.",
    no_args_is_help=True,
)
console = Console()


def _get_orchestrator() -> Orchestrator:
    return Orchestrator()


def _choose_model_interactively(orch: Orchestrator, only_pending: bool = False) -> ModelState:
    models = orch.state_store.list_pending_models() if only_pending else orch.state_store.list_models()
    if not models:
        msg = (
            "Nenhum treino interrompido ou pendente encontrado."
            if only_pending
            else "Nenhum modelo treinado encontrado no workspace."
        )
        console.print(f"[yellow]{msg}[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title="Modelos Disponíveis" if not only_pending else "Treinos Pendentes")
    table.add_column("#", style="cyan", justify="right")
    table.add_column("Nome", style="bold")
    table.add_column("Estágio")
    table.add_column("Época")
    table.add_column("Melhor Val Loss")

    for idx, m in enumerate(models, start=1):
        val_str = f"{m.best_val_loss:.4f}" if m.best_val_loss is not None else "-"
        table.add_row(str(idx), m.name, m.stage.value, f"{m.current_epoch}/{m.total_epochs}", val_str)

    console.print(table)
    choice = IntPrompt.ask("Escolha o número do modelo", default=1)
    if choice < 1 or choice > len(models):
        console.print("[red]Seleção inválida.[/red]")
        raise typer.Exit(code=1)
    return models[choice - 1]


def _epoch_printer(epoch: int, total: int, train_loss: float, val_loss: float, best_val: float) -> None:
    console.print(
        f"[cyan]Época {epoch}/{total}[/cyan] | "
        f"train_loss=[bold]{train_loss:.4f}[/bold] | "
        f"val_loss=[bold]{val_loss:.4f}[/bold] | "
        f"best=[green]{best_val:.4f}[/green]"
    )


def _shutdown_after_training(enabled: bool, state: ModelState) -> None:
    """Solicita o desligamento do Windows após um treino concluído com sucesso."""
    if not enabled or state.stage != RunStage.TRAINED:
        return
    console.print("[yellow]Treinamento concluído. Desligando a máquina...[/yellow]")
    subprocess.run(["shutdown", "/s", "/t", "0"], check=True)


def _parse_shutdown(value: str) -> bool:
    normalized = value.casefold()
    if normalized not in {"true", "false"}:
        raise typer.BadParameter("use 'true' ou 'false'")
    return normalized == "true"


@app.command()
def unlock(nome: str = typer.Argument(..., help="'all', nome ou identificador tipo:nome da sessão.")) -> None:
    """Desbloqueia todas as sessões ou uma sessão específica."""
    try:
        unlocked = _get_orchestrator().state_store.unlock_named_sessions(
            None if nome.casefold() == "all" else [nome]
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if not unlocked:
        console.print("[yellow]Nenhuma sessão bloqueada encontrada.[/yellow]")
        return
    console.print(f"[green]{len(unlocked)} sessão(ões) desbloqueada(s):[/green] " + ", ".join(unlocked))


@app.command()
def gravar(
    nome: Optional[str] = typer.Option(None, "--nome", "-n", help="Nome da sessão de gravação."),
    pausado: bool = typer.Option(False, "--pausado", help="Inicia a gravação pausada (F6 para iniciar)."),
) -> None:
    """Grava tela + teclado + mouse (20 Hz) sem consumir VRAM."""
    orch = _get_orchestrator()
    default_name = f"mina_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_name = nome or Prompt.ask("Nome da sessão de gravação", default=default_name)

    console.print(Panel.fit(f"Preparando gravação: [bold]{session_name}[/bold]", border_style="cyan"))
    state = orch.record_session(
        name=session_name,
        start_paused=pausado,
        on_status=lambda msg: console.print(f"[dim]{msg}[/dim]"),
    )
    console.print(
        f"[green]Sessão '{state.name}' salva ({state.stage.value}): "
        f"{state.frame_count} frames ({state.duration_seconds:.1f}s).[/green]"
    )


@app.command()
def treinar(
    nome: Optional[str] = typer.Option(None, "--nome", "-n", help="Nome do experimento/modelo."),
    epocas: int = typer.Option(20, "--epocas", "-e", help="Número de épocas de treinamento."),
    batch_size: int = typer.Option(16, "--batch-size", "-b", help="Tamanho do batch."),
    backbone: str = typer.Option("resnet18", "--backbone", help="Backbone timm."),
    peso_correcao: float = typer.Option(4.0, "--peso-correcao", min=1.0, help="Peso das janelas de correção DAgger."),
    lr: float = typer.Option(3e-4, "--lr", help="Taxa de aprendizado inicial."),
    paciencia: int = typer.Option(5, "--paciencia", help="Épocas sem melhora na validação antes de parar."),
    shutdown: str = typer.Option("false", "--shutdown", help="Desliga a máquina após o treino concluído: true ou false (padrão: false)."),
) -> None:
    """Treina um novo modelo CNN + GRU a partir das sessões gravadas."""
    orch = _get_orchestrator()
    default_name = f"v1_{datetime.now().strftime('%Y%m%d_%H%M')}"
    model_name = nome or Prompt.ask("Nome do modelo/experimento", default=default_name)

    cfg = PipelineConfig(
        backbone=backbone,
        epochs=epocas,
        batch_size=batch_size,
        learning_rate=lr,
        early_stopping_patience=paciencia,
        correction_weight=peso_correcao,
    )
    console.print(Panel.fit(f"Iniciando treino: [bold]{model_name}[/bold]", border_style="green"))
    state = orch.train_model(name=model_name, config=cfg, on_epoch_end=_epoch_printer)
    console.print(
        f"[bold green]Treino finalizado ({state.stage.value})![/bold green] "
        f"Melhor val_loss: {state.best_val_loss}. "
        f"Épocas executadas: {state.current_epoch}/{state.total_epochs}. "
        f"{'Parada antecipada.' if state.stopped_early else ''}"
    )
    _shutdown_after_training(_parse_shutdown(shutdown), state)


@app.command()
def iniciar(
    sessao: Optional[str] = typer.Option(None, "--sessao", help="Nome da sessão a gravar."),
    modelo: Optional[str] = typer.Option(None, "--modelo", help="Nome do modelo a treinar."),
    epocas: int = typer.Option(20, "--epocas", "-e", help="Épocas de treino após gravação."),
    paciencia: int = typer.Option(5, "--paciencia", help="Épocas sem melhora na validação antes de parar."),
    shutdown: str = typer.Option("false", "--shutdown", help="Desliga a máquina após o treino concluído: true ou false (padrão: false)."),
) -> None:
    """Grava gameplay até Ctrl+C/F8 e emenda automaticamente o treinamento."""
    orch = _get_orchestrator()
    sess_name = sessao or Prompt.ask(
        "Nome da sessão de gravação",
        default=f"mina_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    model_name = modelo or Prompt.ask(
        "Nome do modelo a treinar em seguida",
        default=f"v1_{datetime.now().strftime('%Y%m%d_%H%M')}",
    )

    sess_state = orch.record_session(
        name=sess_name,
        on_status=lambda msg: console.print(f"[dim]{msg}[/dim]"),
    )
    if sess_state.stage != RunStage.RECORDED:
        console.print("[red]Gravação sem frames válidos. Treinamento cancelado.[/red]")
        raise typer.Exit(code=1)

    cfg = PipelineConfig(epochs=epocas, early_stopping_patience=paciencia)
    console.print(Panel.fit(f"Iniciando treino automático: [bold]{model_name}[/bold]", border_style="green"))
    model_state = orch.train_model(name=model_name, config=cfg, on_epoch_end=_epoch_printer)
    console.print(
        f"[bold green]Pipeline concluído ({model_state.stage.value})![/bold green]"
    )
    _shutdown_after_training(_parse_shutdown(shutdown), model_state)


@app.command()
def retreinar(
    modelo: Optional[str] = typer.Option(None, "--modelo", "-m", help="Modelo base para fine-tuning."),
    novo_nome: Optional[str] = typer.Option(None, "--novo-nome", help="Nome do novo modelo gerado."),
    epocas: int = typer.Option(10, "--epocas", "-e", help="Épocas de fine-tuning."),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate reduzido para fine-tuning."),
    paciencia: int = typer.Option(5, "--paciencia", help="Épocas sem melhora na validação antes de parar."),
    peso_correcao: float = typer.Option(4.0, "--peso-correcao", min=1.0, help="Peso de amostragem das janelas de correção DAgger."),
    shutdown: str = typer.Option("false", "--shutdown", help="Desliga a máquina após o treino concluído: true ou false (padrão: false)."),
) -> None:
    """Faz fine-tuning em um modelo existente somando novas sessões e correções (DAgger)."""
    orch = _get_orchestrator()
    parent = modelo or _choose_model_interactively(orch, only_pending=False).name
    target_name = novo_nome or Prompt.ask(
        "Nome do novo modelo",
        default=f"{parent}_ft_{datetime.now().strftime('%H%M')}",
    )
    console.print(
        Panel.fit(
            f"Fine-tuning de [bold]{parent}[/bold] -> [bold green]{target_name}[/bold green]",
            border_style="magenta",
        )
    )
    state = orch.finetune_model(
        parent_model=parent,
        new_name=target_name,
        epochs=epocas,
        learning_rate=lr,
        early_stopping_patience=paciencia,
        correction_weight=peso_correcao,
        on_epoch_end=_epoch_printer,
    )
    console.print(
        f"[bold green]Fine-tuning concluído ({state.stage.value})![/bold green] "
        f"Épocas executadas: {state.current_epoch}/{state.total_epochs}. "
        f"{'Parada antecipada.' if state.stopped_early else ''}"
    )
    _shutdown_after_training(_parse_shutdown(shutdown), state)


@app.command()
def continuar(
    modelo: Optional[str] = typer.Option(None, "--modelo", "-m", help="Nome do treino interrompido."),
    shutdown: str = typer.Option("false", "--shutdown", help="Desliga a máquina após o treino concluído: true ou false (padrão: false)."),
) -> None:
    """Lista execuções interrompidas e retoma exatamente do último checkpoint."""
    orch = _get_orchestrator()
    target = modelo or _choose_model_interactively(orch, only_pending=True).name
    console.print(Panel.fit(f"Retomando treino: [bold]{target}[/bold]", border_style="yellow"))
    state = orch.resume_model(name=target, on_epoch_end=_epoch_printer)
    console.print(f"[bold green]Treino retomado e concluído ({state.stage.value})![/bold green]")
    _shutdown_after_training(_parse_shutdown(shutdown), state)


@app.command()
def status() -> None:
    """Exibe sessões gravadas, correções DAgger e modelos treinados."""
    orch = _get_orchestrator()
    sessions = orch.state_store.list_sessions(include_corrections=True)
    models = orch.state_store.list_models()

    t_sess = Table(title="Sessões Gravadas & Correções")
    t_sess.add_column("Tipo", style="magenta")
    t_sess.add_column("Nome", style="bold")
    t_sess.add_column("Estágio")
    t_sess.add_column("Frames", justify="right")
    t_sess.add_column("Duração", justify="right")

    for s in sessions:
        t_sess.add_row(
            s.kind.value,
            s.name,
            s.stage.value,
            str(s.frame_count),
            f"{s.duration_seconds:.1f}s",
        )
    console.print(t_sess)

    t_mod = Table(title="Modelos Treinados")
    t_mod.add_column("Nome", style="bold")
    t_mod.add_column("Estágio")
    t_mod.add_column("Época", justify="right")
    t_mod.add_column("Melhor Val Loss", justify="right")
    t_mod.add_column("Pai")

    for m in models:
        best_str = f"{m.best_val_loss:.4f}" if m.best_val_loss is not None else "-"
        t_mod.add_row(
            m.name,
            m.stage.value,
            f"{m.current_epoch}/{m.total_epochs}",
            best_str,
            m.parent_model or "-",
        )
    console.print(t_mod)


@app.command()
def cobertura() -> None:
    """Resume sessões, frames e duração por range inferido do sufixo do nome."""
    orch = _get_orchestrator()
    sessions = orch.state_store.list_sessions(include_corrections=True)
    grouped: dict[str, dict[str, int | float]] = {}
    for session in sessions:
        if session.stage != RunStage.RECORDED:
            continue
        label = session_range(session.name)
        row = grouped.setdefault(label, {"sessions": 0, "frames": 0, "seconds": 0.0})
        row["sessions"] += 1
        row["frames"] += session.frame_count
        row["seconds"] += session.duration_seconds
    table = Table(title="Cobertura de Dados por Range")
    table.add_column("Range", style="cyan")
    table.add_column("Sessões", justify="right")
    table.add_column("Frames", justify="right")
    table.add_column("Duração", justify="right")
    for label, row in sorted(grouped.items()):
        table.add_row(label, str(row["sessions"]), str(row["frames"]), f"{row['seconds'] / 60:.1f} min")
    if not grouped:
        console.print("[yellow]Nenhuma sessão gravada disponível.[/yellow]")
    else:
        console.print(table)


@app.command()
def validar(
    modelo: Optional[str] = typer.Option(None, "--modelo", "-m", help="Modelo a validar."),
    sessoes: Optional[str] = typer.Option(None, "--sessoes", help="Sessões separadas por vírgula (nome ou TIPO:nome)."),
    replay: bool = typer.Option(False, "--replay", help="Abre janela OpenCV com HUD comparativo."),
    salvar_md: bool = typer.Option(False, "--salvar-md", help="Salva o relatório exibido no console em Markdown."),
) -> None:
    """Avalia F1-score por tecla e acurácia do mouse; opcionalmente abre replay visual."""
    orch = _get_orchestrator()
    model_name = modelo or _choose_model_interactively(orch, only_pending=False).name

    selected_sessions = None
    if sessoes is not None:
        selected_sessions = [name.strip() for name in sessoes.split(",") if name.strip()]
        if not selected_sessions:
            raise typer.BadParameter("Informe ao menos um nome de sessão.", param_hint="--sessoes")
    try:
        report = orch.validate_model(model_name, session_names=selected_sessions)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    table = Table(title=f"Métricas Offline - {report.model_name}")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", justify="right", style="bold")

    for key_name, f1 in report.key_f1.items():
        table.add_row(f"F1 ({key_name})", f"{f1:.3f}")
    table.add_row("F1 Médio (Teclas)", f"{report.mean_key_f1:.3f}")
    table.add_row("Acurácia Mouse X", f"{report.mouse_x_acc:.3f}")
    table.add_row("Acurácia Mouse Y", f"{report.mouse_y_acc:.3f}")
    table.add_row("Erro médio Mouse X (px bucket)", f"{report.mouse_x_mae:.1f}")
    table.add_row("Erro médio Mouse Y (px bucket)", f"{report.mouse_y_mae:.1f}")
    table.add_row("Amostras Avaliadas", str(report.total_samples))
    report_output: list[str] = []

    def print_report(item: object) -> None:
        console.print(item)
        buffer = StringIO()
        report_console = Console(file=buffer, width=120, color_system=None, force_terminal=False)
        report_console.print(item)
        report_output.append(buffer.getvalue().rstrip())

    print_report(table)

    detail = Table(title="Validação por Sessão")
    detail.add_column("Sessão", style="cyan")
    detail.add_column("Range")
    detail.add_column("F1 Teclas", justify="right")
    detail.add_column("Mouse X", justify="right")
    detail.add_column("Mouse Y", justify="right")
    detail.add_column("Amostras", justify="right")
    for label, metrics in report.session_metrics.items():
        name = label.split(":", 1)[-1]
        detail.add_row(name, session_range(name), f"{metrics['mean_key_f1']:.3f}",
                       f"{metrics['mouse_x_acc']:.3f}", f"{metrics['mouse_y_acc']:.3f}",
                       str(int(metrics['samples'])))
    print_report(detail)

    by_range: dict[str, list[dict[str, float]]] = {}
    for label, metrics in report.session_metrics.items():
        by_range.setdefault(session_range(label.split(":", 1)[-1]), []).append(metrics)
    ranges = Table(title="Resumo por Range")
    ranges.add_column("Range", style="cyan")
    ranges.add_column("Sessões", justify="right")
    ranges.add_column("F1 Teclas", justify="right")
    ranges.add_column("Mouse X acc/MAE", justify="right")
    ranges.add_column("Mouse Y acc/MAE", justify="right")
    for range_name, rows in sorted(by_range.items()):
        n = sum(row["samples"] for row in rows)
        weighted = lambda key: sum(row[key] * row["samples"] for row in rows) / max(1, n)
        ranges.add_row(range_name, str(len(rows)), f"{weighted('mean_key_f1'):.3f}",
                       f"{weighted('mouse_x_acc'):.3f} / {weighted('mouse_x_mae'):.1f}",
                       f"{weighted('mouse_y_acc'):.3f} / {weighted('mouse_y_mae'):.1f}")
    print_report(ranges)

    if salvar_md:
        report_path = orch.workspace.model_dir(model_name) / "validacao.md"
        report_path.write_text(
            f"# Validação: {report.model_name}\n\n"
            "```text\n" + "\n\n".join(report_output) + "\n```\n",
            encoding="utf-8",
        )
        console.print(f"[green]Relatório Markdown salvo em: {report_path}[/green]")

    if replay:
        sessions = orch.state_store.list_recorded_session_paths(include_corrections=True)
        val_names = set(report.sessions_evaluated)
        sessions = [(label, path) for label, path in sessions if label in val_names]
        if not sessions:
            console.print("[red]Nenhuma sessão do conjunto de validação disponível para replay.[/red]")
            raise typer.Exit(code=1)
        _, first_h5 = sessions[-1]
        console.print(f"[cyan]Abrindo replay visual: {first_h5}[/cyan]")
        orch.replay_model(model_name, first_h5)


@app.command()
def jogar(
    modelo: Optional[str] = typer.Option(None, "--modelo", "-m", help="Modelo treinado a executar."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Shadow Mode: roda inferência sem enviar inputs."),
    corrigir: bool = typer.Option(False, "--corrigir", help="F9 alterna entre o bot e a gravação de correção DAgger."),
    sem_foco: bool = typer.Option(False, "--sem-foco", help="Não exige foco na janela do Minecraft (útil em testes)."),
) -> None:
    """Executa o agente treinado no Minecraft em tempo real."""
    orch = _get_orchestrator()
    model_name = modelo or _choose_model_interactively(orch, only_pending=False).name

    warnings = orch.agent.check_options_warnings(model_name)
    if warnings:
        console.print(
            Panel(
                "\n".join(f"• {w}" for w in warnings),
                title="Alerta de Divergência no options.txt",
                border_style="yellow",
            )
        )

    corr_state = orch.run_agent(
        model_name=model_name,
        dry_run=dry_run,
        collect_corrections=corrigir,
        require_focus=not sem_foco,
        on_status=lambda msg: console.print(f"[dim]{msg}[/dim]"),
    )
    if corr_state is not None and corr_state.frame_count > 0:
        console.print(
            f"[green]Correções DAgger salvas em '{corr_state.name}': "
            f"{corr_state.frame_count} frames.[/green]"
        )

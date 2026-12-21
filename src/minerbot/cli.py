"""Interface de linha de comando (Typer + Rich) do MinerBot."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from minerbot.models.domain import MineResetConfig, ModelState, PipelineConfig, RunStage
from minerbot import __version__
from minerbot.pipeline.orchestrator import Orchestrator
from minerbot.infrastructure.power import SystemPowerManager
from minerbot.pipeline.coverage import CoverageAnalyzer
from minerbot.cli_formatters import validation_tables, render_plain, save_markdown_report, replay_session_path

_workspace: Optional[Path] = None
app = typer.Typer(
    name="minerbot",
    help="Autonomous Minecraft mining agent trained with imitation learning.",
    no_args_is_help=True,
    invoke_without_command=True,
)
console = Console()
sessions_app = typer.Typer(help="Manage recorded sessions.", no_args_is_help=True)
app.add_typer(sessions_app, name="sessions")


@app.callback()
def main(
    ctx: typer.Context,
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace directory."),
    version: bool = typer.Option(False, "--version", "-V", help="Show package version and exit."),
) -> None:
    global _workspace
    _workspace = workspace
    if version:
        console.print(__version__)
        raise typer.Exit()


def _get_orchestrator() -> Orchestrator:
    return Orchestrator(_workspace)


def _choose_model_interactively(orch: Orchestrator, only_pending: bool = False) -> ModelState:
    models = orch.model_repository.list_pending() if only_pending else orch.model_repository.list()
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
    choice = IntPrompt.ask("Select model number", default=1)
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


def _shutdown_after_training(enabled: bool, state: ModelState, power_manager=None) -> None:
    """Solicita o desligamento do Windows após um treino concluído com sucesso."""
    if not enabled or state.stage != RunStage.TRAINED:
        return
    console.print("[yellow]Treinamento concluído. Desligando a máquina...[/yellow]")
    (power_manager or SystemPowerManager()).shutdown()


def _prompt_or_fail(prompt: str, default: str) -> str:
    import sys
    if not sys.stdin.isatty():
        raise typer.BadParameter(f"{prompt} is required in non-interactive mode; pass it as an option.")
    return Prompt.ask(prompt, default=default)


def _parse_session_names(value: Optional[str]) -> Optional[list[str]]:
    if value is None:
        return None
    names = [name.strip() for name in value.split(";") if name.strip()]
    if not names:
        raise typer.BadParameter("Provide at least one session name.", param_hint="--sessions")
    return names


@sessions_app.command()
def unlock(names: Optional[str] = typer.Option(None, "--sessions", help="Semicolon-separated session names or type:name identifiers."), all_sessions: bool = typer.Option(False, "--all", help="Unlock every locked session.")) -> None:
    """Desbloqueia todas as sessões ou uma sessão específica."""
    try:
        selected_names = _parse_session_names(names)
        if all_sessions and selected_names:
            raise typer.BadParameter("--all cannot be combined with --sessions.")
        if not all_sessions and not selected_names:
            raise typer.BadParameter("Provide --sessions or use --all.")
        unlocked = _get_orchestrator().session_locks.unlock_named_sessions(None if all_sessions else selected_names)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if not unlocked:
        console.print("[yellow]Nenhuma sessão bloqueada encontrada.[/yellow]")
        return
    console.print(f"[green]{len(unlocked)} sessão(ões) desbloqueada(s):[/green] " + ", ".join(unlocked))


@sessions_app.command("rename")
def rename_sessions(renames: str = typer.Argument(..., help="Semicolon-separated old=new session name pairs.")) -> None:
    """Rename sessions and update model references."""
    pairs = []
    for item in renames.split(";"):
        if item.count("=") != 1:
            raise typer.BadParameter("Each rename must use old=new, separated by semicolons.")
        old, new = (part.strip() for part in item.split("=", 1))
        if not old or not new:
            raise typer.BadParameter("Both old and new session names are required in each pair.")
        pairs.append((old, new))
    try:
        completed = _get_orchestrator().session_repository.rename_many(pairs)
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    for old, new in completed:
        console.print(f"[green]Renamed session '{old}' to '{new}'.[/green]")


@sessions_app.command("after")
def sessions_after(date_time: str = typer.Argument(..., help="Data/hora inicial no formato DD/MM/AAAA HH:MM (horário de Brasília).")) -> None:
    """Lista sessões criadas na data/hora informada ou depois."""
    try:
        cutoff = datetime.strptime(date_time, "%d/%m/%Y %H:%M").replace(tzinfo=ZoneInfo("America/Sao_Paulo"))
    except ValueError as exc:
        raise typer.BadParameter("Use o formato DD/MM/AAAA HH:MM, por exemplo: 21/12/2026 14:30.") from exc

    states = _get_orchestrator().session_repository.list(include_corrections=True)
    def local_created_at(state):
        return state.created_at.replace(tzinfo=state.created_at.tzinfo or ZoneInfo("UTC")).astimezone(cutoff.tzinfo)

    matches = sorted((state for state in states if local_created_at(state) >= cutoff), key=local_created_at)
    if not matches:
        console.print("[yellow]Nenhuma sessão encontrada a partir dessa data e hora.[/yellow]")
        return
    table = Table(title="Sessões criadas a partir de " + cutoff.strftime("%d/%m/%Y %H:%M"))
    table.add_column("Tipo")
    table.add_column("Nome")
    table.add_column("Criada em")
    table.add_column("Estado")
    for state in matches:
        created = local_created_at(state)
        table.add_row(state.kind.value, state.name, created.strftime("%d/%m/%Y %H:%M:%S"), state.stage.value)
    console.print(table)


@app.command("record")
def record(
    nome: Optional[str] = typer.Option(None, "--name", "-n", help="Recording session name."),
    pausado: bool = typer.Option(False, "--paused", help="Start recording paused (press F6 to begin)."),
) -> None:
    """Grava tela + teclado + mouse (20 Hz) sem consumir VRAM."""
    orch = _get_orchestrator()
    default_name = f"mina_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_name = nome or _prompt_or_fail("Session name", default_name)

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


@app.command("train")
def train(
    nome: Optional[str] = typer.Option(None, "--name", "-n", help="Experiment/model name."),
    epocas: int = typer.Option(20, "--epochs", "-e", help="Number of training epochs."),
    batch_size: int = typer.Option(16, "--batch-size", "-b", help="Tamanho do batch."),
    backbone: str = typer.Option("resnet18", "--backbone", help="Backbone timm."),
    peso_correcao: float = typer.Option(4.0, "--correction-weight", min=1.0, help="DAgger correction window weight."),
    lr: float = typer.Option(3e-4, "--lr", help="Taxa de aprendizado inicial."),
    paciencia: int = typer.Option(5, "--patience", help="Epochs without validation improvement before stopping."),
    sessoes: Optional[str] = typer.Option(None, "--sessions", help="Semicolon-separated session names to include."),
    shutdown: bool = typer.Option(False, "--shutdown/--no-shutdown", help="Shut down after successful training."),
) -> None:
    """Treina um novo modelo CNN + GRU a partir das sessões gravadas."""
    orch = _get_orchestrator()
    default_name = f"v1_{datetime.now().strftime('%Y%m%d_%H%M')}"
    model_name = nome or _prompt_or_fail("Model/experiment name", default_name)

    cfg = PipelineConfig(
        backbone=backbone,
        epochs=epocas,
        batch_size=batch_size,
        learning_rate=lr,
        early_stopping_patience=paciencia,
        correction_weight=peso_correcao,
    )
    console.print(Panel.fit(f"Iniciando treino: [bold]{model_name}[/bold]", border_style="green"))
    try:
        state = orch.train_model(name=model_name, config=cfg, on_epoch_end=_epoch_printer,
                                 session_names=_parse_session_names(sessoes))
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print(
        f"[bold green]Treino finalizado ({state.stage.value})![/bold green] "
        f"Melhor val_loss: {state.best_val_loss}. "
        f"Épocas executadas: {state.current_epoch}/{state.total_epochs}. "
        f"{'Parada antecipada.' if state.stopped_early else ''}"
    )
    _shutdown_after_training(shutdown, state)


@app.command("workflow")
def workflow(
    sessao: Optional[str] = typer.Option(None, "--session-name", help="Recording session name."),
    modelo: Optional[str] = typer.Option(None, "--model-name", help="Model name to train."),
    epocas: int = typer.Option(20, "--epochs", "-e", help="Épocas de treino após gravação."),
    paciencia: int = typer.Option(5, "--patience", help="Épocas sem melhora na validação antes de parar."),
    shutdown: bool = typer.Option(False, "--shutdown/--no-shutdown", help="Shut down after successful training."),
) -> None:
    """Grava gameplay até Ctrl+C/F8 e emenda automaticamente o treinamento."""
    orch = _get_orchestrator()
    sess_name = sessao or _prompt_or_fail(
        "Nome da sessão de gravação",
        default=f"mina_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    model_name = modelo or _prompt_or_fail(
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
    _shutdown_after_training(shutdown, model_state)


@app.command("finetune")
def finetune(
    modelo: Optional[str] = typer.Option(None, "--model", "-m", help="Modelo base para fine-tuning."),
    novo_nome: Optional[str] = typer.Option(None, "--name", help="Nome do novo modelo gerado."),
    epocas: int = typer.Option(10, "--epochs", "-e", help="Épocas de fine-tuning."),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate reduzido para fine-tuning."),
    paciencia: int = typer.Option(5, "--patience", help="Épocas sem melhora na validação antes de parar."),
    peso_correcao: float = typer.Option(4.0, "--correction-weight", min=1.0, help="Peso de amostragem das janelas de correção DAgger."),
    sessoes: Optional[str] = typer.Option(None, "--sessions", help="Semicolon-separated session names to include."),
    shutdown: bool = typer.Option(False, "--shutdown/--no-shutdown", help="Shut down after successful training."),
) -> None:
    """Faz fine-tuning em um modelo existente somando novas sessões e correções (DAgger)."""
    orch = _get_orchestrator()
    parent = modelo or _choose_model_interactively(orch, only_pending=False).name
    target_name = novo_nome or _prompt_or_fail(
        "Nome do novo modelo",
        default=f"{parent}_ft_{datetime.now().strftime('%H%M')}",
    )
    console.print(
        Panel.fit(
            f"Fine-tuning de [bold]{parent}[/bold] -> [bold green]{target_name}[/bold green]",
            border_style="magenta",
        )
    )
    try:
        state = orch.finetune_model(
            parent_model=parent,
            new_name=target_name,
            epochs=epocas,
            learning_rate=lr,
            early_stopping_patience=paciencia,
            correction_weight=peso_correcao,
            session_names=_parse_session_names(sessoes),
            on_epoch_end=_epoch_printer,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print(
        f"[bold green]Fine-tuning concluído ({state.stage.value})![/bold green] "
        f"Épocas executadas: {state.current_epoch}/{state.total_epochs}. "
        f"{'Parada antecipada.' if state.stopped_early else ''}"
    )
    _shutdown_after_training(shutdown, state)


@app.command("resume")
def resume(
    modelo: Optional[str] = typer.Option(None, "--model", "-m", help="Nome do treino interrompido."),
    shutdown: bool = typer.Option(False, "--shutdown/--no-shutdown", help="Shut down after successful training."),
) -> None:
    """Lista execuções interrompidas e retoma exatamente do último checkpoint."""
    orch = _get_orchestrator()
    target = modelo or _choose_model_interactively(orch, only_pending=True).name
    console.print(Panel.fit(f"Retomando treino: [bold]{target}[/bold]", border_style="yellow"))
    state = orch.resume_model(name=target, on_epoch_end=_epoch_printer)
    console.print(f"[bold green]Treino retomado e concluído ({state.stage.value})![/bold green]")
    _shutdown_after_training(shutdown, state)


@app.command()
def status() -> None:
    """Exibe sessões gravadas, correções DAgger e modelos treinados."""
    orch = _get_orchestrator()
    sessions = orch.session_repository.list(include_corrections=True)
    models = orch.model_repository.list()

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


@sessions_app.command("coverage")
def coverage() -> None:
    """Resume sessões, frames e duração por range inferido do sufixo do nome."""
    orch = _get_orchestrator()
    sessions = orch.session_repository.list(include_corrections=True)
    grouped = CoverageAnalyzer().summarize(sessions)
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


@app.command("validate")
def validate(
    modelo: Optional[str] = typer.Option(None, "--model", "-m", help="Model to validate."),
    sessoes: Optional[str] = typer.Option(None, "--sessions", help="Semicolon-separated session names to evaluate."),
    replay: bool = typer.Option(False, "--replay", help="Abre janela OpenCV com HUD comparativo."),
    salvar_md: bool = typer.Option(False, "--save-md", help="Salva o relatório exibido no console em Markdown."),
) -> None:
    """Avalia F1-score por tecla e acurácia do mouse; opcionalmente abre replay visual."""
    orch = _get_orchestrator()
    model_name = modelo or _choose_model_interactively(orch, only_pending=False).name

    selected_sessions = None
    if sessoes is not None:
        selected_sessions = _parse_session_names(sessoes)
    try:
        report = orch.validate_model(model_name, session_names=selected_sessions)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    summary, detail, ranges = validation_tables(report)
    rendered_sections = []
    for section in (summary, detail, ranges):
        console.print(section)
        rendered_sections.append(render_plain(section))

    if salvar_md:
        report_path = orch.workspace.model_dir(model_name) / "validacao.md"
        save_markdown_report(report_path, report.model_name, rendered_sections)
        console.print(f"[green]Relatório Markdown salvo em: {report_path}[/green]")

    if replay:
        sessions = orch.session_repository.list_recorded_paths(include_corrections=True)
        replay_path = replay_session_path(sessions, set(report.sessions_evaluated))
        if replay_path is None:
            console.print("[red]Nenhuma sessão do conjunto de validação disponível para replay.[/red]")
            raise typer.Exit(code=1)
        console.print(f"[cyan]Abrindo replay visual: {replay_path}[/cyan]")
        orch.replay_model(model_name, replay_path)


@app.command("play")
def play(
    modelo: Optional[str] = typer.Option(None, "--model", "-m", help="Modelo treinado a executar."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Shadow Mode: roda inferência sem enviar inputs."),
    corrigir: bool = typer.Option(False, "--correct", help="F9 alterna entre o bot e a gravação de correção DAgger."),
    require_focus: bool = typer.Option(True, "--require-focus/--no-require-focus", help="Require the Minecraft window to be focused."),
    auto_reset: bool = typer.Option(False, "--auto-reset/--no-auto-reset", help="Habilita o envio automático do comando de reset da mina."),
    reset_command: str = typer.Option("/mina resetar", "--reset-command", help="Comando de chat enviado ao disparar o reset."),
    reset_interval: float = typer.Option(300.0, "--reset-interval", min=1.0, help="Intervalo máximo em segundos entre resets periódicos."),
    idle_timeout: float = typer.Option(12.0, "--idle-timeout", min=1.0, help="Tempo em segundos de ociosidade/travamento para reset antecipado."),
    reset_cooldown: float = typer.Option(15.0, "--reset-cooldown", min=0.0, help="Cooldown mínimo em segundos após um reset."),
    auto_click: float = typer.Option(0.0, "--auto-click", min=0.0, help="Envia um clique esquerdo periodicamente, no intervalo informado em segundos; 0 desativa."),
    auto_command: Optional[str] = typer.Option(None, "--auto-command", help="Comando de chat repetido periodicamente; exige --command-interval."),
    command_interval: float = typer.Option(60.0, "--command-interval", min=1.0, help="Intervalo em segundos entre comandos de --auto-command."),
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
        require_focus=require_focus,
        on_status=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        reset_config=MineResetConfig(
            enabled=True, command=reset_command, interval_seconds=reset_interval,
            idle_timeout_seconds=idle_timeout, cooldown_seconds=reset_cooldown,
        ) if auto_reset else None,
        auto_click_interval_seconds=auto_click,
        auto_command=auto_command,
        auto_command_interval_seconds=command_interval if auto_command else 0.0,
    )
    if corr_state is not None and corr_state.frame_count > 0:
        console.print(
            f"[green]Correções DAgger salvas em '{corr_state.name}': "
            f"{corr_state.frame_count} frames.[/green]"
        )

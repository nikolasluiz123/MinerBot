"""Renderização do relatório offline da validação."""
from io import StringIO
from pathlib import Path
from rich.console import Console
from rich.table import Table
from minerbot.ml.session_naming import session_range


def validation_tables(report):
    summary = Table(title=f"Métricas Offline - {report.model_name}")
    summary.add_column("Métrica", style="cyan")
    summary.add_column("Valor", justify="right", style="bold")
    for name, f1 in report.key_f1.items():
        summary.add_row(f"F1 ({name})", f"{f1:.3f}")
    summary.add_row("F1 Médio (Teclas)", f"{report.mean_key_f1:.3f}")
    summary.add_row("Acurácia Mouse X", f"{report.mouse_x_acc:.3f}")
    summary.add_row("Acurácia Mouse Y", f"{report.mouse_y_acc:.3f}")
    summary.add_row("Erro médio Mouse X (px bucket)", f"{report.mouse_x_mae:.1f}")
    summary.add_row("Erro médio Mouse Y (px bucket)", f"{report.mouse_y_mae:.1f}")
    summary.add_row("Amostras Avaliadas", str(report.total_samples))

    detail = Table(title="Validação por Sessão")
    for column, style, justify in (("Sessão", "cyan", None), ("Range", None, None),
        ("F1 Teclas", None, "right"), ("Mouse X", None, "right"),
        ("Mouse Y", None, "right"), ("Amostras", None, "right")):
        detail.add_column(column, style=style, justify=justify)
    grouped = {}
    for label, metrics in report.session_metrics.items():
        name = label.split(":", 1)[-1]
        detail.add_row(name, session_range(name), f"{metrics['mean_key_f1']:.3f}",
                       f"{metrics['mouse_x_acc']:.3f}", f"{metrics['mouse_y_acc']:.3f}",
                       str(int(metrics["samples"])))
        grouped.setdefault(session_range(name), []).append(metrics)

    ranges = Table(title="Resumo por Range")
    for column, style, justify in (("Range", "cyan", None), ("Sessões", None, "right"),
        ("F1 Teclas", None, "right"), ("Mouse X acc/MAE", None, "right"),
        ("Mouse Y acc/MAE", None, "right")):
        ranges.add_column(column, style=style, justify=justify)
    for label, rows in sorted(grouped.items()):
        total = sum(row["samples"] for row in rows)
        weighted = lambda key: sum(row[key] * row["samples"] for row in rows) / max(1, total)
        ranges.add_row(label, str(len(rows)), f"{weighted('mean_key_f1'):.3f}",
            f"{weighted('mouse_x_acc'):.3f} / {weighted('mouse_x_mae'):.1f}",
            f"{weighted('mouse_y_acc'):.3f} / {weighted('mouse_y_mae'):.1f}")
    return summary, detail, ranges


def markdown_report(model_name: str, rendered_sections: list[str]) -> str:
    return f"# Validação: {model_name}\n\n```text\n" + "\n\n".join(rendered_sections) + "\n```\n"


def render_plain(item) -> str:
    buffer = StringIO()
    Console(file=buffer, width=120, color_system=None, force_terminal=False).print(item)
    return buffer.getvalue().rstrip()


def save_markdown_report(path: Path, model_name: str, rendered_sections: list[str]) -> Path:
    path.write_text(markdown_report(model_name, rendered_sections), encoding="utf-8")
    return path


def replay_session_path(sessions, evaluated_names: set[str]):
    matching = [(label, path) for label, path in sessions if label in evaluated_names]
    return matching[-1][1] if matching else None

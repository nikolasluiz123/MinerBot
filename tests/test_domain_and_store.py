"""Testes para schemas de domínio, workspace, state_store e options.txt."""

from __future__ import annotations

from pathlib import Path

from minerbot.infrastructure.mc_options import compare_mc_options, read_mc_options
from minerbot.infrastructure.state_store import StateStore
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import McOptions, ModelState, RunStage, SessionKind, SessionState


def test_workspace_and_state_store(tmp_path: Path) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    store = StateStore(ws)

    assert ws.sessoes_dir.exists()
    assert ws.correcoes_dir.exists()
    assert ws.modelos_dir.exists()

    sess = SessionState(name="mina_01", kind=SessionKind.SESSAO, stage=RunStage.RECORDED, frame_count=100)
    store.save_session_state(sess)
    loaded_sess = store.load_session_state("mina_01", SessionKind.SESSAO)
    assert loaded_sess is not None
    assert loaded_sess.frame_count == 100
    assert loaded_sess.stage == RunStage.RECORDED

    model = ModelState(name="v1_base", stage=RunStage.INTERRUPTED, current_epoch=3, total_epochs=10)
    store.save_model_state(model)
    # Sem last_checkpoint.pt não aparece como pendente retomável
    assert store.list_pending_models() == []

    ws.last_checkpoint_path("v1_base").write_bytes(b"stub")
    pending = store.list_pending_models()
    assert len(pending) == 1
    assert pending[0].name == "v1_base"


def test_mc_options_read_and_compare(tmp_path: Path) -> None:
    opts_file = tmp_path / "options.txt"
    opts_file.write_text(
        "fov:0.5\nmouseSensitivity:0.42\nrawMouseInput:true\ngamma:1.0\nguiScale:3\n",
        encoding="utf-8",
    )
    parsed = read_mc_options(opts_file)
    assert parsed is not None
    assert parsed.fov == 0.5
    assert parsed.mouse_sensitivity == 0.42
    assert parsed.raw_mouse_input is True
    assert parsed.gui_scale == 3

    other = McOptions(fov=0.5, mouse_sensitivity=0.80, raw_mouse_input=False)
    warnings = compare_mc_options(parsed, other)
    assert len(warnings) == 2
    assert any("mouseSensitivity" in w for w in warnings)
    assert any("rawMouseInput" in w for w in warnings)

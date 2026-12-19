"""Testes para schemas, repositórios, workspace e options.txt."""

from __future__ import annotations

from pathlib import Path

from minerbot.infrastructure.mc_options import compare_mc_options, read_mc_options
from minerbot.infrastructure.session_repo import SessionRepository
from minerbot.infrastructure.model_repo import ModelRepository
from minerbot.infrastructure.lock_manager import SessionLockManager
from minerbot.infrastructure.workspace import WorkspaceManager
from minerbot.models.domain import McOptions, ModelState, RunStage, SessionKind, SessionState


def test_workspace_and_repositories(tmp_path: Path) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    sessions = SessionRepository(ws)
    models = ModelRepository(ws)

    assert ws.sessoes_dir.exists()
    assert ws.correcoes_dir.exists()
    assert ws.modelos_dir.exists()

    sess = SessionState(name="mina_01", kind=SessionKind.SESSAO, stage=RunStage.RECORDED, frame_count=100)
    sessions.save(sess)
    loaded_sess = sessions.load("mina_01", SessionKind.SESSAO)
    assert loaded_sess is not None
    assert loaded_sess.frame_count == 100
    assert loaded_sess.stage == RunStage.RECORDED

    model = ModelState(name="v1_base", stage=RunStage.INTERRUPTED, current_epoch=3, total_epochs=10)
    models.save(model)
    # Sem last_checkpoint.pt não aparece como pendente retomável
    assert models.list_pending() == []

    ws.last_checkpoint_path("v1_base").write_bytes(b"stub")
    pending = models.list_pending()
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


def test_session_lock_manager_restores_and_unlocks_sessions(tmp_path: Path) -> None:
    workspace = WorkspaceManager(tmp_path / "lock-ws")
    sessions = SessionRepository(workspace)
    locks = SessionLockManager(sessions)
    sessions.save(SessionState(name="mine", kind=SessionKind.SESSAO,
                               stage=RunStage.RECORDED, frame_count=5))
    with locks.lock(["sessao:mine"]):
        assert sessions.load("mine").stage == RunStage.LOCKED
    assert sessions.load("mine").stage == RunStage.RECORDED
    locks.lock_sessions(["sessao:mine"])
    assert locks.unlock_named_sessions(["mine"]) == ["sessao:mine"]
    assert sessions.load("mine").stage == RunStage.RECORDED


def test_legacy_state_store_delegates_to_repositories(tmp_path: Path) -> None:
    from minerbot.infrastructure.state_store import StateStore

    store = StateStore(WorkspaceManager(tmp_path / "legacy-ws"))
    session = SessionState(name="legacy", kind=SessionKind.SESSAO,
                           stage=RunStage.RECORDED, frame_count=3)
    store.save_session_state(session)
    assert store.load_session_state("legacy").frame_count == 3
    assert store.list_sessions()[0].name == "legacy"

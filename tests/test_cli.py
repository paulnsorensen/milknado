import importlib
import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import typer
from typer.testing import CliRunner

from milknado.cli import app
from milknado.cli.tools import (
    _write_claude_worker_settings,  # pyright: ignore[reportPrivateUsage]
    _write_gemini_worker_settings,  # pyright: ignore[reportPrivateUsage]
    _write_worker_hooks,  # pyright: ignore[reportPrivateUsage]
)
from milknado.domains.common import NodeKind, NodeSpec, TerminalRunOutcome, default_config
from milknado.domains.common.agent_argv import WORKER_ALLOWED_TOOLS

runner = CliRunner()


def _unique_run_factory() -> MagicMock:
    counter = itertools.count(1)

    def _create_run(*_args: object, **kwargs: object) -> MagicMock:
        run = MagicMock()
        run.state.run_id = kwargs.get("run_id") or f"run-{next(counter)}"  # pyright: ignore[reportAny]
        return run

    mock = MagicMock(side_effect=_create_run)
    return mock


def _configure_loop_mocks(
    loop_cls: MagicMock,
    project_dir: Path,
    *,
    unique: bool = False,
) -> None:
    if unique:
        loop_cls.return_value.create_run = _unique_run_factory()  # pyright: ignore[reportAny]
    else:

        def _create_run(*_args: object, **kwargs: object) -> MagicMock:
            run = MagicMock()
            run.state.run_id = kwargs.get("run_id") or "run-1"  # pyright: ignore[reportAny]
            return run

        loop_cls.return_value.create_run.side_effect = _create_run  # pyright: ignore[reportAny]
    loop_cls.return_value.generate_loop_md.return_value = project_dir / "LOOP.md"  # pyright: ignore[reportAny]

    def _wait_for_next_completion(
        active_run_ids: set[str],
        timeout: float | None = None,
    ) -> tuple[str, TerminalRunOutcome]:
        _ = timeout
        return next(iter(active_run_ids)), TerminalRunOutcome("completed")

    loop_cls.return_value.wait_for_next_completion.side_effect = _wait_for_next_completion  # pyright: ignore[reportAny]


def _disable_review_for_test(project_dir: Path) -> None:
    with (project_dir / "milknado.toml").open("a", encoding="utf-8") as config:
        _ = config.write("\n[milknado.flavor.implement]\nreview = false\n")


@pytest.fixture()
def project_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def mock_adapters():
    with (
        patch("milknado.adapters.LoopAdapter") as loop,
        patch("milknado.adapters.GitAdapter") as git,
    ):
        git.return_value.branch_exists.return_value = False  # pyright: ignore[reportAny]
        yield loop, git


class TestInit:
    def test_creates_config_and_db(self, project_dir: Path) -> None:
        result = runner.invoke(app, ["init", str(project_dir)])
        assert result.exit_code == 0
        assert (project_dir / "milknado.toml").exists()
        assert (project_dir / ".milknado" / "milknado.db").exists()

    def test_idempotent(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(app, ["init", str(project_dir)])
        assert result.exit_code == 0
        assert "already exists" in result.output

    def test_config_has_defaults(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        content = (project_dir / "milknado.toml").read_text()
        assert "agent_family" in content
        assert "execution_agent" in content
        assert "concurrency_limit" in content
        # No project type detected in empty dir → quality_gates not written (fail-closed)

    def test_init_detects_python_project_gates(self, tmp_path: Path) -> None:
        """init writes quality_gates when pyproject.toml is present."""
        _ = (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
        result = runner.invoke(app, ["init", str(tmp_path)])
        assert result.exit_code == 0
        content = (tmp_path / "milknado.toml").read_text()
        assert "quality_gates" in content
        assert "uv run pytest" in content

    def test_init_no_detection_prints_fail_closed_notice(self, project_dir: Path) -> None:
        """Empty dir → no gates detected → output warns about fail-closed."""
        result = runner.invoke(app, ["init", str(project_dir)])
        assert result.exit_code == 0
        assert "quality_gates" in result.output

    def test_init_needs_no_code_intelligence_tool(
        self, project_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
        result = runner.invoke(app, ["init", str(project_dir)])
        assert result.exit_code == 0, result.output
        assert (project_dir / ".milknado" / "milknado.db").exists()


class TestStatus:
    def test_empty_graph(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "No nodes" in result.output
        assert "milknado add-node" in result.output

    def test_shows_nodes(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        _ = runner.invoke(
            app,
            ["add-node", "root goal", "--project-root", str(project_dir)],
        )
        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "root goal" in result.output
        assert "1/1" not in result.output  # pending, not done
        assert "0/1" in result.output

    def test_shows_progress(self, project_dir: Path) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        _ = graph.add_node("root")
        child = graph.add_node("child", parent_id=1)
        graph.mark_running(child.id)
        graph.mark_done(child.id)
        graph.close()

        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "1/2" in result.output
        assert "50%" in result.output

    def test_shows_tree_structure(self, project_dir: Path) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("Root goal")
        _ = graph.add_node("Leaf A", parent_id=root.id)
        _ = graph.add_node("Leaf B", parent_id=root.id)
        graph.close()

        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "Root goal" in result.output
        assert "Leaf A" in result.output
        assert "Leaf B" in result.output
        assert "Ready" in result.output

    def test_shows_file_conflicts(self, project_dir: Path) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("Root")
        a = graph.add_node("Node A", parent_id=root.id)
        b = graph.add_node("Node B", parent_id=root.id)
        graph.files.claim(a.id, ["shared.py"])
        graph.files.claim(b.id, ["shared.py"])
        graph.close()

        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "Conflict" in result.output
        assert "shared.py" in result.output

    def test_shows_running_worktree(self, project_dir: Path) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("Root")
        c = graph.add_node("Worker", parent_id=root.id)
        graph.mark_running(c.id)
        _ = graph._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "UPDATE nodes SET worktree_path = ? WHERE id = ?",
            ("/tmp/milknado-wt", c.id),
        )
        graph._conn.commit()  # pyright: ignore[reportPrivateUsage]
        graph.close()

        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "/tmp/milknado-wt" in result.output

    @patch("milknado.adapters.loop.LoopAdapter")
    def test_enriches_running_node_with_run_state(
        self, mock_loop_cls: MagicMock, project_dir: Path
    ) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("Root")
        worker = graph.add_node("Worker", parent_id=root.id)
        graph.mark_running(worker.id, run_id="run-42")
        graph.close()

        fake_run = MagicMock()
        fake_run.status = "in_progress"
        mock_loop_cls.return_value.get_run.return_value = fake_run  # pyright: ignore[reportAny]

        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        mock_loop_cls.return_value.get_run.assert_called_once_with("run-42")  # pyright: ignore[reportAny]

    @patch("milknado.adapters.loop.LoopAdapter")
    def test_run_state_enrichment_is_best_effort(
        self, mock_loop_cls: MagicMock, project_dir: Path
    ) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("Root")
        worker = graph.add_node("Worker", parent_id=root.id)
        graph.mark_running(worker.id, run_id="run-99")
        graph.close()

        mock_loop_cls.return_value.get_run.side_effect = RuntimeError("loop down")  # pyright: ignore[reportAny]

        result = runner.invoke(app, ["status", str(project_dir)])
        assert result.exit_code == 0
        assert "Worker" in result.output
        assert "Degraded status: 1 run state unavailable" in result.output
        assert "run-99: RuntimeError: loop down" in result.output


class TestAddNode:
    def test_add_root(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(
            app,
            ["add-node", "my goal", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "Added node" in result.output

    def test_add_child(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        _ = runner.invoke(
            app,
            ["add-node", "parent", "--project-root", str(project_dir)],
        )
        result = runner.invoke(
            app,
            [
                "add-node",
                "child",
                "--parent",
                "1",
                "--project-root",
                str(project_dir),
            ],
        )
        assert result.exit_code == 0
        assert "Added node 2" in result.output

    def test_add_with_files(self, project_dir: Path) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(
            app,
            [
                "add-node",
                "refactor auth",
                "--files",
                "src/auth.py",
                "--files",
                "src/login.py",
                "--project-root",
                str(project_dir),
            ],
        )
        assert result.exit_code == 0

        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        files = graph.files.for_node(1)
        graph.close()
        assert set(files) == {"src/auth.py", "src/login.py"}

    def test_add_with_escaping_file_fails_fast(self, project_dir: Path) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(
            app,
            [
                "add-node",
                "bad paths",
                "--files",
                "../outside.py",
                "--project-root",
                str(project_dir),
            ],
        )
        assert result.exit_code != 0
        assert "escapes" in (result.output + str(result.exception))

    def test_blocks_running_parent(self, project_dir: Path) -> None:
        from milknado.domains.common import NodeStatus, default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        _ = runner.invoke(
            app,
            ["add-node", "parent", "--project-root", str(project_dir)],
        )

        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        graph.mark_running(1)
        graph.close()

        result = runner.invoke(
            app,
            [
                "add-node",
                "prereq",
                "--parent",
                "1",
                "--project-root",
                str(project_dir),
            ],
        )
        assert result.exit_code == 0
        assert "blocked" in result.output

        graph = MikadoGraph(config.db_path)
        parent = graph.get_node(1)
        graph.close()
        assert parent is not None
        assert parent.status == NodeStatus.BLOCKED


class TestToolsCheck:
    @patch("milknado.cli.tools.get_required_tool_status")
    def test_all_installed_exits_zero(self, mock_status: MagicMock) -> None:
        from milknado.domains.common.toolchain import ToolStatus

        mock_status.return_value = [
            ToolStatus(name="mergiraf", installed=True, path="/usr/bin/mergiraf"),
            ToolStatus(name="rtk", installed=True, path="/usr/bin/rtk"),
        ]
        result = runner.invoke(app, ["tools", "check"])
        assert result.exit_code == 0
        assert "mergiraf" in result.output
        assert "rtk" in result.output

    @patch("milknado.cli.tools.get_required_tool_status")
    def test_missing_tool_exits_nonzero(self, mock_status: MagicMock) -> None:
        from milknado.domains.common.toolchain import ToolStatus

        mock_status.return_value = [
            ToolStatus(name="mergiraf", installed=False, path=None),
            ToolStatus(name="rtk", installed=True, path="/usr/bin/rtk"),
        ]
        result = runner.invoke(app, ["tools", "check"])
        assert result.exit_code != 0
        assert "mergiraf" in result.output


class TestToolsInstall:
    @patch("milknado.cli.tools.install_missing_rust_tools")
    @patch("milknado.cli.tools.get_required_tool_status")
    def test_success_exits_zero(self, mock_status: MagicMock, mock_install: MagicMock) -> None:
        from milknado.domains.common.toolchain import ToolStatus

        mock_install.return_value = (["mergiraf"], [])
        mock_status.return_value = [
            ToolStatus(name="mergiraf", installed=True, path="/usr/bin/mergiraf"),
        ]
        result = runner.invoke(app, ["tools", "install"])
        assert result.exit_code == 0
        assert "mergiraf" in result.output

    @patch("milknado.cli.tools.install_missing_rust_tools")
    def test_failure_exits_nonzero(self, mock_install: MagicMock) -> None:
        mock_install.return_value = ([], ["mergiraf"])
        result = runner.invoke(app, ["tools", "install"])
        assert result.exit_code != 0
        assert "mergiraf" in result.output


class TestInitWithInstallRustTools:
    @patch("milknado.cli.tools.install_missing_rust_tools")
    @patch("milknado.cli.tools.get_required_tool_status")
    def test_flag_triggers_install_on_success(
        self,
        mock_status: MagicMock,
        mock_install: MagicMock,
        project_dir: Path,
    ) -> None:
        from milknado.domains.common.toolchain import ToolStatus

        mock_install.return_value = (["mergiraf"], [])
        mock_status.return_value = [
            ToolStatus(name="mergiraf", installed=True, path="/usr/bin/mergiraf"),
        ]
        result = runner.invoke(app, ["init", str(project_dir), "--install-rust-tools"])
        assert result.exit_code == 0
        mock_install.assert_called_once()

    @patch("milknado.cli.tools.install_missing_rust_tools")
    def test_flag_exits_nonzero_on_install_failure(
        self,
        mock_install: MagicMock,
        project_dir: Path,
    ) -> None:
        mock_install.return_value = ([], ["mergiraf"])
        result = runner.invoke(app, ["init", str(project_dir), "--install-rust-tools"])
        assert result.exit_code != 0
        assert "mergiraf" in result.output


class TestAgentsCheck:
    def test_agents_check_prints_agent_fields(
        self,
        project_dir: Path,
    ) -> None:
        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(
            app,
            ["agents", "check", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "agent_family" in result.output
        assert "claude --model sonnet" in result.output


class TestRunCommand:
    def test_no_nodes_ready(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        # The protected-branch guard now runs before the no-nodes check, so the
        # branch must resolve to a valid, non-protected name for this path.
        _mock_loop_cls, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "feature-x"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "No nodes ready" in result.output

    def test_no_nodes_ready_all_done(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _mock_loop_cls, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "feature-x"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        _ = graph.add_node("root")
        graph.mark_running(1)
        graph.mark_done(1)
        graph.close()

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "No nodes ready" in result.output

    def test_dispatches_ready_nodes(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Run ready nodes without requiring an exported controller secret."""
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, _mock_git_cls = mock_adapters
        _ = (project_dir / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        _ = runner.invoke(app, ["init", str(project_dir)])
        _disable_review_for_test(project_dir)
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root goal")
        _ = graph.add_node("leaf task", parent_id=root.id)
        graph.close()
        monkeypatch.delenv("MILKNADO_CONTROLLER_MASTER")
        _configure_loop_mocks(mock_loop_cls, project_dir)

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "Starting execution loop" in result.output
        assert "All nodes complete. Root goal achieved." in result.output

    def test_controller_storage_error_is_cli_failure(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Report controller credential storage failures through the run CLI."""
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _mock_loop_cls, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "feature-x"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        _disable_review_for_test(project_dir)
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root goal")
        _ = graph.add_node("leaf task", parent_id=root.id)
        graph.close()
        monkeypatch.delenv("MILKNADO_CONTROLLER_MASTER", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", "relative-state")
        _configure_loop_mocks(_mock_loop_cls, project_dir)

        result = runner.invoke(app, ["run", "--project-root", str(project_dir)])

        assert result.exit_code == 2
        assert "XDG_STATE_HOME must be an absolute path" in result.output

    def test_dispatches_multiple_parallel_leaves(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, _mock_git_cls = mock_adapters
        _ = (project_dir / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        _ = runner.invoke(app, ["init", str(project_dir)])
        _disable_review_for_test(project_dir)
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        _ = graph.add_node("leaf-a", parent_id=root.id)
        _ = graph.add_node("leaf-b", parent_id=root.id)
        graph.close()

        _configure_loop_mocks(mock_loop_cls, project_dir, unique=True)

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "All nodes complete. Root goal achieved." in result.output

    def test_skips_conflicting_nodes(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, _mock_git_cls = mock_adapters
        _ = (project_dir / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        _ = runner.invoke(app, ["init", str(project_dir)])
        _disable_review_for_test(project_dir)
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        a = graph.add_node("leaf-a", parent_id=root.id)
        b = graph.add_node("leaf-b", parent_id=root.id)
        graph.files.claim(a.id, ["shared.py"])
        graph.files.claim(b.id, ["shared.py"])
        graph.close()

        _configure_loop_mocks(mock_loop_cls, project_dir, unique=True)

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert "All nodes complete. Root goal achieved." in result.output

    def test_strict_flag_maps_strict_exit_to_exit_1(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """US-102.1 — a strict-drain result must map to CLI exit code 1.

        The drain behaviour itself is covered by TestStrictDrain; this asserts
        the CLI wiring: --strict is threaded into loop.run and a True
        strict_exit becomes typer.Exit(code=1).
        """
        from milknado.domains.common import default_config
        from milknado.domains.execution.run_loop import RunLoopResult
        from milknado.domains.graph import MikadoGraph

        _, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "feature-x"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        _ = graph.add_node("leaf-a", parent_id=root.id)
        graph.close()

        strict_result = RunLoopResult(
            root_done=False,
            dispatched_total=1,
            completed_total=0,
            failed_total=1,
            strict_exit=True,
        )
        with patch("milknado.domains.execution.RunLoop") as mock_loop_cls:
            mock_loop_cls.return_value.run.return_value = strict_result  # pyright: ignore[reportAny]
            result = runner.invoke(
                app,
                ["run", "--strict", "--project-root", str(project_dir)],
            )

        assert result.exit_code == 1
        assert mock_loop_cls.return_value.run.call_args.kwargs["strict"] is True  # pyright: ignore[reportAny]

    def test_non_strict_failure_does_not_exit_1(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """--strict is opt-in: a mid-run failure without the flag still exits 0.

        Guards against a naive ``failed_total -> exit 1`` regression that would
        break the opt-in contract; only strict_exit may force exit 1.
        """
        from milknado.domains.common import default_config
        from milknado.domains.execution.run_loop import RunLoopResult
        from milknado.domains.graph import MikadoGraph

        _, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "feature-x"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        _ = graph.add_node("leaf-a", parent_id=root.id)
        graph.close()

        failed_result = RunLoopResult(
            root_done=False,
            dispatched_total=1,
            completed_total=0,
            failed_total=1,
            strict_exit=False,
        )
        with patch("milknado.domains.execution.RunLoop") as mock_loop_cls:
            mock_loop_cls.return_value.run.return_value = failed_result  # pyright: ignore[reportAny]
            result = runner.invoke(
                app,
                ["run", "--project-root", str(project_dir)],
            )

        assert result.exit_code == 0
        assert mock_loop_cls.return_value.run.call_args.kwargs["strict"] is False  # pyright: ignore[reportAny]

    def test_protected_branch_exits_2_without_dispatch(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """US-102.2 — running on a protected branch exits 2 with no side effects."""
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "main"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        _ = graph.add_node("leaf-a", parent_id=root.id)
        graph.close()

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )

        assert result.exit_code == 2
        assert "Refusing to run on protected branch" in result.output
        # No executor/worktree constructed: the adapter class is never instantiated.
        mock_loop_cls.assert_not_called()
        mock_loop_cls.return_value.create_run.assert_not_called()  # pyright: ignore[reportAny]

    def test_allow_protected_bypasses_guard_on_protected_branch(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """US-102.2 — --allow-protected is the explicit opt-in past the guard."""
        from milknado.domains.common import default_config
        from milknado.domains.execution.run_loop import RunLoopResult
        from milknado.domains.graph import MikadoGraph

        _, mock_git_cls = mock_adapters
        mock_git_cls.return_value.current_branch.return_value = "main"  # pyright: ignore[reportAny]
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        _ = graph.add_node("leaf-a", parent_id=root.id)
        graph.close()

        ok_result = RunLoopResult(
            root_done=True,
            dispatched_total=1,
            completed_total=1,
            failed_total=0,
        )
        with patch("milknado.domains.execution.RunLoop") as mock_loop_cls:
            mock_loop_cls.return_value.run.return_value = ok_result  # pyright: ignore[reportAny]
            result = runner.invoke(
                app,
                ["run", "--allow-protected", "--project-root", str(project_dir)],
            )

        assert result.exit_code == 0
        assert "Starting execution loop" in result.output
        mock_loop_cls.return_value.run.assert_called_once()  # pyright: ignore[reportAny]


# ── runnability gate on milknado run ────────────────────────────────────


class TestRunRunnabilityGate:
    """milknado run gates on goal-subtree shape before dispatching."""

    def test_run_refuses_when_root_goal_has_pending_zero_child_subgoal(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """Exit 1 + errors printed when a root GOAL subtree contains a PENDING
        zero-child sub-goal (undecomposed stub)."""
        _ = mock_adapters
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        # Root GOAL with a sub-goal that has no children (undecomposed stub)
        root = graph.add_node("root goal", spec=NodeSpec(kind=NodeKind.GOAL))
        _ = graph.add_node("sub-goal", parent_id=root.id, spec=NodeSpec(kind=NodeKind.GOAL))
        graph.close()

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )

        assert result.exit_code == 1, (
            f"expected exit 1; got {result.exit_code}; output:\n{result.output}"
        )
        assert (
            "undecomposed" in result.output.lower() or "zero children" in result.output.lower()
        ), f"expected error message in output; got:\n{result.output}"

    def test_run_proceeds_when_all_leaves_are_tasks(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """run proceeds (no runnability error) when root GOAL has all leaf tasks."""
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, _mock_git_cls = mock_adapters
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root goal", spec=NodeSpec(kind=NodeKind.GOAL))
        _ = graph.add_node("task", parent_id=root.id, spec=NodeSpec(kind=NodeKind.TASK))
        graph.close()

        _configure_loop_mocks(mock_loop_cls, project_dir)

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )

        assert result.exit_code == 0, (
            f"expected exit 0; got {result.exit_code}; output:\n{result.output}"
        )
        assert "Starting execution loop" in result.output

    def test_run_returns_when_interactive_tui_exits_without_result(
        self,
        project_dir: Path,
        mock_adapters: tuple[MagicMock, MagicMock],
    ) -> None:
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        _mock_loop, mock_git = mock_adapters
        mock_git.return_value.current_branch.return_value = "feature/tui"  # pyright: ignore[reportAny]

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("Build TUI")
        _ = graph.add_node("Render run", parent_id=root.id)
        graph.close()
        controller = object()
        result = None

        with (
            patch("milknado.cli.run._is_interactive_terminal", return_value=True),
            patch(
                "milknado.app.run.build_execution_controller",
                return_value=controller,
            ) as build_controller,
            patch(
                "milknado.app.run_tui.run_execution_tui",
                return_value=result,
            ) as run_tui,
            patch("milknado.app.run.run_execution_loop") as run_legacy,
            patch("milknado.cli.run._print_run_result") as print_result,
        ):
            run_module = importlib.import_module("milknado.cli.run")
            run_module.run(  # pyright: ignore[reportAny]
                project_root=project_dir,
                strict=False,
                allow_protected=False,
            )
        build_controller.assert_called_once()
        run_tui.assert_called_once_with(
            controller,
            feature_branch="feature/tui",
            strict=False,
            allow_protected=False,
        )
        run_legacy.assert_not_called()
        print_result.assert_not_called()

    def test_run_bare_task_root_graph_skips_validation(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """Bare TASK-root graphs (no GOAL at root) run without runnability validation."""
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, _mock_git_cls = mock_adapters
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        # Default kind=TASK — no GOAL roots, no validation should run
        root = graph.add_node("root task")
        _ = graph.add_node("leaf task", parent_id=root.id)
        graph.close()

        _configure_loop_mocks(mock_loop_cls, project_dir)

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )

        assert result.exit_code == 0, (
            f"expected exit 0; got {result.exit_code}; output:\n{result.output}"
        )
        assert "Starting execution loop" in result.output

    def test_run_prints_warnings_but_does_not_block(
        self,
        mock_adapters: tuple[MagicMock, MagicMock],
        project_dir: Path,
    ) -> None:
        """implement-task without file hints emits a warning but run proceeds."""
        from milknado.domains.common import default_config
        from milknado.domains.graph import MikadoGraph

        mock_loop_cls, _mock_git_cls = mock_adapters
        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root goal", spec=NodeSpec(kind=NodeKind.GOAL))
        # IMPLEMENT task (default flavor) without file hints → warning only
        _ = graph.add_node("task", parent_id=root.id, spec=NodeSpec(kind=NodeKind.TASK))
        graph.close()

        _configure_loop_mocks(mock_loop_cls, project_dir)

        result = runner.invoke(
            app,
            ["run", "--project-root", str(project_dir)],
        )

        assert result.exit_code == 0, (
            f"expected exit 0; got {result.exit_code}; output:\n{result.output}"
        )
        assert "Starting execution loop" in result.output
        # Warning must be printed
        assert "hint" in result.output.lower() or "file hints" in result.output.lower(), (
            f"expected warning about file hints; got:\n{result.output}"
        )


# ── worker hook writers ───────────────────────────────────────────────────────


def test_write_claude_worker_settings_writes_resolved_tools(tmp_path: Path) -> None:
    _write_claude_worker_settings(tmp_path, tools=("Read", "Edit"))
    settings = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
    # The resolved tool tuple is what lands in the worker's allowlist.
    assert settings["permissions"]["allow"] == ["Read", "Edit"]
    pre = settings["hooks"]["PreToolUse"][0]  # pyright: ignore[reportAny]
    assert pre["matcher"] == "Bash"
    assert pre["hooks"][0]["command"] == "rtk hook claude"


def test_write_gemini_worker_settings_writes_resolved_tools(tmp_path: Path) -> None:
    _write_gemini_worker_settings(tmp_path, tools=("find_symbol", "read_file"))
    settings = json.loads((tmp_path / ".gemini" / "settings.json").read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
    assert settings["includeTools"] == ["find_symbol", "read_file"]
    before = settings["hooks"]["BeforeTool"][0]  # pyright: ignore[reportAny]
    assert before["matcher"] == "run_shell_command"
    assert before["hooks"][0]["command"] == "rtk hook gemini"


def test_write_worker_hooks_dispatches_to_family_writer(tmp_path: Path) -> None:
    # With rtk present and a default claude config, the dispatcher resolves the
    # family allowlist and routes to the claude writer.
    config = default_config(tmp_path)
    with patch("milknado.cli.tools.shutil.which", return_value="/usr/bin/rtk"):
        _write_worker_hooks(tmp_path, config)
    settings = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
    assert settings["permissions"]["allow"] == list(WORKER_ALLOWED_TOOLS["claude"])


def test_write_worker_hooks_skips_when_rtk_missing(tmp_path: Path) -> None:
    # No rtk on PATH → early return, no settings file written.
    config = default_config(tmp_path)
    with patch("milknado.cli.tools.shutil.which", return_value=None):
        _write_worker_hooks(tmp_path, config)
    assert not (tmp_path / ".claude").exists()


def test_write_worker_hooks_dispatches_to_gemini(tmp_path: Path) -> None:
    config = msgspec.structs.replace(default_config(tmp_path), agent_family="gemini")
    with patch("milknado.cli.tools.shutil.which", return_value="/usr/bin/rtk"):
        _write_worker_hooks(tmp_path, config)
    settings = json.loads((tmp_path / ".gemini" / "settings.json").read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
    assert settings["includeTools"] == list(WORKER_ALLOWED_TOOLS["gemini"])


def test_write_worker_hooks_dispatches_to_cursor(tmp_path: Path) -> None:
    config = msgspec.structs.replace(default_config(tmp_path), agent_family="cursor")
    with patch("milknado.cli.tools.shutil.which", return_value="/usr/bin/rtk"):
        _write_worker_hooks(tmp_path, config)
    hooks = json.loads((tmp_path / "hooks" / "hooks.json").read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
    assert hooks["hooks"][0]["command"] == "rtk hook cursor"


class TestPrintRunResult:
    def test_root_done_prints_success(self, capsys: pytest.CaptureFixture[str]) -> None:
        from milknado.cli.run import _print_run_result  # pyright: ignore[reportPrivateUsage]
        from milknado.domains.execution.run_loop import RunLoopResult

        _print_run_result(
            RunLoopResult(
                root_done=True,
                dispatched_total=1,
                completed_total=1,
                failed_total=0,
            )
        )
        assert "Root goal achieved" in capsys.readouterr().out

    def test_verification_gap_is_rendered(self, capsys: pytest.CaptureFixture[str]) -> None:
        from milknado.cli.run import _print_run_result  # pyright: ignore[reportPrivateUsage]
        from milknado.domains.execution.run_loop import RunLoopResult
        from milknado.domains.execution.run_loop._result import VerifyOutcome

        _print_run_result(
            RunLoopResult(
                root_done=False,
                dispatched_total=0,
                completed_total=0,
                failed_total=0,
                verify_outcome=VerifyOutcome(
                    done=False,
                    goal_delta="verification unavailable: no agent configured",
                ),
            )
        )

        assert "Verification incomplete: verification unavailable: no agent configured" in (
            capsys.readouterr().out
        )

    @pytest.mark.parametrize("delta", ["<b>literal</b>", "[not valid Rich markup"])
    def test_verification_delta_is_rendered_literally(
        self, delta: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from milknado.cli.run import _print_run_result  # pyright: ignore[reportPrivateUsage]
        from milknado.domains.execution.run_loop import RunLoopResult
        from milknado.domains.execution.run_loop._result import VerifyOutcome

        _print_run_result(
            RunLoopResult(
                root_done=False,
                dispatched_total=0,
                completed_total=0,
                failed_total=0,
                verify_outcome=VerifyOutcome(done=False, goal_delta=delta),
            )
        )

        assert f"Verification incomplete: {delta}" in capsys.readouterr().out

    def test_rebase_conflicts_rendered(self, capsys: pytest.CaptureFixture[str]) -> None:
        from milknado.cli.run import _print_run_result  # pyright: ignore[reportPrivateUsage]
        from milknado.domains.execution._models import RebaseConflict
        from milknado.domains.execution.run_loop import RunLoopResult

        conflict = RebaseConflict(
            node_id=3,
            description="merge node 3",
            conflicting_files=("a.py", "b.py"),
            detail="rebase aborted",
        )
        _print_run_result(
            RunLoopResult(
                root_done=False,
                dispatched_total=2,
                completed_total=1,
                failed_total=1,
                rebase_conflicts=(conflict,),
            )
        )
        out = capsys.readouterr().out
        assert "Loop ended: 2 dispatched, 1 completed, 1 failed" in out
        assert "Rebase conflict — node 3" in out
        assert "a.py" in out
        assert "b.py" in out
        assert "rebase aborted" in out


def test_write_worker_hooks_unknown_family_skips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = msgspec.structs.replace(default_config(tmp_path), agent_family="acme")
    with patch("milknado.cli.tools.shutil.which", return_value="/usr/bin/rtk"):
        _write_worker_hooks(tmp_path, config)
    assert "No hook template for family 'acme'" in capsys.readouterr().out
    assert not (tmp_path / ".claude").exists()


def test_merge_json_recovers_from_corrupt_file(tmp_path: Path) -> None:
    from milknado.cli.tools import _merge_json  # pyright: ignore[reportPrivateUsage]

    target = tmp_path / "settings.json"
    _ = target.write_text("{not valid json", encoding="utf-8")
    _merge_json(target, {"key": "value"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"key": "value"}


def test_ensure_plugins_loaded_announces_each_plugin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from milknado.cli._helpers import _ensure_plugins_loaded

    config = default_config(tmp_path)
    local_plugin = MagicMock()
    local_plugin.meta.name = "local-hook"  # pyright: ignore[reportAny]
    ep_plugin = MagicMock()
    ep_plugin.meta.name = "entry-hook"  # pyright: ignore[reportAny]

    with patch(
        "milknado.cli._helpers.load_project_plugins",
        return_value=(local_plugin, ep_plugin),
    ):
        loaded = _ensure_plugins_loaded(config)

    assert loaded == [local_plugin, ep_plugin]
    out = capsys.readouterr().out
    assert "Plugin loaded: local-hook" in out
    assert "Plugin loaded: entry-hook" in out


def test_open_project_announces_loaded_plugins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from milknado.cli._helpers import _open_project

    plugin = MagicMock()
    plugin.meta.name = "loaded-hook"  # pyright: ignore[reportAny]
    opened = MagicMock()
    opened.plugins = (plugin,)

    with patch("milknado.cli._helpers.open_project", return_value=opened) as open_mock:
        result = _open_project(tmp_path)

    assert result is opened
    open_mock.assert_called_once_with(tmp_path, None)
    assert capsys.readouterr().out.strip() == "Plugin loaded: loaded-hook"


class TestEdgeAdd:
    def test_adds_edge(self, project_dir: Path) -> None:
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        parent = graph.add_node("parent")
        child = graph.add_node("child")
        graph.close()

        result = runner.invoke(
            app,
            ["edge", "add", str(parent.id), str(child.id), "--project-root", str(project_dir)],
        )
        assert result.exit_code == 0
        assert f"Added edge {parent.id} -> {child.id}" in result.output

        graph = MikadoGraph(config.db_path)
        assert child.id in {n.id for n in graph.get_children(parent.id)}
        graph.close()

    def test_rejects_cycle(self, project_dir: Path) -> None:
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        child = graph.add_node("child", parent_id=root.id)
        graph.close()

        result = runner.invoke(
            app,
            ["edge", "add", str(child.id), str(root.id), "--project-root", str(project_dir)],
        )
        assert result.exit_code == 1
        assert "cycle" in result.output

    def test_rejects_missing_node(self, project_dir: Path) -> None:
        from milknado.domains.graph import MikadoGraph

        _ = runner.invoke(app, ["init", str(project_dir)])
        config = default_config(project_dir)
        graph = MikadoGraph(config.db_path)
        root = graph.add_node("root")
        graph.close()

        result = runner.invoke(
            app,
            ["edge", "add", str(root.id), "999", "--project-root", str(project_dir)],
        )
        assert result.exit_code == 1
        assert "does not exist" in result.output


def test_add_node_accepts_custom_flavor_artifact_and_repeatable_prereqs(
    project_dir: Path,
) -> None:
    from milknado.domains.common import load_config, save_config
    from milknado.domains.graph import MikadoGraph

    config_path = project_dir / "milknado.toml"
    save_config(default_config(project_dir), config_path)
    _ = config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "\n[milknado.flavor.triage]\nquality_gates = []\n",
        encoding="utf-8",
    )

    first = runner.invoke(
        app,
        ["add-node", "first prerequisite", "--project-root", str(project_dir)],
    )
    second = runner.invoke(
        app,
        ["add-node", "second prerequisite", "--project-root", str(project_dir)],
    )
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output

    result = runner.invoke(
        app,
        [
            "add-node",
            "triage issue 42",
            "--flavor",
            "triage",
            "--artifact",
            "results/issue-42.md",
            "--prereq",
            "1",
            "--prereq",
            "2",
            "--project-root",
            str(project_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    cfg = load_config(config_path, include_global=False)
    graph = MikadoGraph(cfg.db_path)
    try:
        node = graph.get_node(3)
        assert node is not None
        assert node.flavor == "triage"
        assert node.artifact_path == "results/issue-42.md"
        assert [child.id for child in graph.get_children(3)] == [1, 2]
    finally:
        graph.close()


def test_run_cli_reports_detached_head_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    cli_run = importlib.import_module("milknado.cli.run")
    from milknado.domains.common import default_config

    cfg = default_config(tmp_path)
    monkeypatch.setattr(cli_run, "_load_or_default", lambda _root: (cfg, None))  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]
    monkeypatch.setattr("milknado.app.run.resolve_feature_branch", lambda _root: "HEAD")  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]

    with pytest.raises(typer.Exit) as error:
        cli_run.run(tmp_path)  # pyright: ignore[reportAny]
    assert error.value.exit_code == 2
    assert not cfg.db_path.exists()

"""Every checkout of one repository opens the one graph in the main checkout."""

from __future__ import annotations

import json
import subprocess
from contextlib import closing
from pathlib import Path
from typing import NamedTuple, cast

import pytest
from typer.testing import CliRunner

from milknado.app.project import open_graph, resolve_project_root
from milknado.app.rebalance import rebalance
from milknado.cli import app
from milknado.domains.graph import MikadoGraph
from milknado.project import load_project_config

pytestmark = pytest.mark.real_process

_DB = Path(".milknado") / "milknado.db"


class Checkouts(NamedTuple):
    main: Path
    first: Path
    second: Path

    @property
    def shared_db(self) -> Path:
        return self.main / _DB


def _git(cwd: Path, *args: str) -> None:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    _ = subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True)


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "commit", "--allow-empty", "-qm", "initial")


@pytest.fixture
def checkouts(tmp_path: Path) -> Checkouts:
    root = tmp_path.resolve()
    found = Checkouts(root / "main", root / "first", root / "second")
    _init_repo(found.main)
    _git(found.main, "worktree", "add", "-q", str(found.first))
    _git(found.main, "worktree", "add", "-q", str(found.second))
    return found


def _cli(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def _descriptions(db: Path) -> list[str]:
    with closing(MikadoGraph(db)) as graph:
        return [node.description for node in graph.get_all_nodes()]


def _mcp_db(explicit: Path | None) -> Path:
    graph, _config = open_graph(resolve_project_root(str(explicit) if explicit else None))
    with closing(graph):
        return graph.db_path


def test_cli_and_mcp_share_the_main_checkout_graph(
    checkouts: Checkouts, monkeypatch: pytest.MonkeyPatch
) -> None:
    for worktree in (checkouts.first, checkouts.second):
        monkeypatch.chdir(worktree)
        _ = _cli("add-node", f"from {worktree.name}")
        assert _mcp_db(None) == checkouts.shared_db
        assert _mcp_db(worktree) == checkouts.shared_db
        assert not (worktree / _DB).exists()

    assert _descriptions(checkouts.shared_db) == ["from first", "from second"]


def test_init_in_a_worktree_creates_the_shared_database(
    checkouts: Checkouts, monkeypatch: pytest.MonkeyPatch
) -> None:
    def skip_index(_self: object, _root: Path) -> None:
        return None

    monkeypatch.setattr("milknado.adapters.crg.CrgAdapter.ensure_graph", skip_index)
    _ = _cli("init", str(checkouts.first))

    assert checkouts.shared_db.is_file()
    assert not (checkouts.first / _DB).exists()
    assert 'db_path = ".milknado/milknado.db"' in (checkouts.first / "milknado.toml").read_text()


def test_config_show_reports_the_shared_database(checkouts: Checkouts) -> None:
    output = _cli("config", "show", "--resolved", "--project-root", str(checkouts.first))

    shown = cast(dict[str, object], json.loads(output))
    assert shown["db_path"] == str(checkouts.shared_db)


def test_rebalance_in_a_worktree_uses_the_shared_database(checkouts: Checkouts) -> None:
    _ = _cli("add-node", "orphan", "--project-root", str(checkouts.main))

    assert rebalance(checkouts.first).inbox_created
    assert len(_descriptions(checkouts.shared_db)) == 2


def test_only_the_database_location_moves_to_the_main_checkout(checkouts: Checkouts) -> None:
    _ = (checkouts.main / "milknado.toml").write_text(
        '[milknado]\ndb_path = "state/graph.db"\nconcurrency_limit = 2\n'
    )
    _ = (checkouts.first / "milknado.toml").write_text(
        '[milknado]\ndb_path = "elsewhere.db"\nconcurrency_limit = 7\nquality_gates = []\n'
    )

    config = load_project_config(checkouts.first)

    assert config.db_path == checkouts.main / "state" / "graph.db"
    assert config.project_root == checkouts.first
    assert (config.concurrency_limit, config.quality_gates) == (7, ())


def test_subdirectories_share_the_main_checkout_graph(checkouts: Checkouts) -> None:
    for checkout in checkouts:
        nested = checkout / "src" / "pkg"
        nested.mkdir(parents=True)
        assert load_project_config(nested).db_path == checkouts.shared_db


def test_relative_worktree_links_reach_the_main_checkout(checkouts: Checkouts) -> None:
    _ = (checkouts.first / ".git").write_text("gitdir: ../main/.git/worktrees/first\n")

    assert load_project_config(checkouts.first).db_path == checkouts.shared_db


def test_submodule_keeps_its_own_graph(checkouts: Checkouts, tmp_path: Path) -> None:
    library = tmp_path.resolve() / "library"
    _init_repo(library)
    allow_file = ("-c", "protocol.file.allow=always")
    _git(checkouts.main, *allow_file, "submodule", "add", "-q", str(library), "vendored")

    submodule = checkouts.main / "vendored"
    assert load_project_config(submodule).db_path == submodule / _DB


def test_directory_outside_git_keeps_its_own_graph(tmp_path: Path) -> None:
    assert load_project_config(tmp_path).db_path == tmp_path.resolve() / _DB


def test_empty_git_directory_is_not_a_repository(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    nested = tmp_path.resolve() / "nested"
    nested.mkdir()

    assert load_project_config(nested).db_path == nested / _DB


@pytest.mark.parametrize("link", ["", "gitdir: /nonexistent/.git/worktrees/gone\n"])
def test_broken_worktree_link_fails_instead_of_splitting_the_graph(
    tmp_path: Path, link: str
) -> None:
    _ = (tmp_path / ".git").write_text(link)

    with pytest.raises(ValueError, match="does not name a Git directory"):
        _ = load_project_config(tmp_path)

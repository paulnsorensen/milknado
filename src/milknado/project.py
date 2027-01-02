from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from msgspec import structs

from milknado.domains.common import (
    LoadedConfig,
    MilknadoConfig,
    PluginHook,
    default_config,
    load_config_details,
)
from milknado.domains.graph import MikadoGraph
from milknado.plugins import discover_entry_point_plugins, load_plugins


@dataclass(frozen=True)
class OpenProject:
    graph: MikadoGraph
    config: MilknadoConfig
    plugins: tuple[PluginHook, ...]


def _is_checkout(path: Path) -> bool:
    # Git ignores a `.git` directory without HEAD; sandboxes leave empty ones in /tmp.
    return (path / ".git").is_file() or (path / ".git" / "HEAD").exists()


def resolve_graph_root(path: Path) -> Path:
    """Return the directory that owns the graph database for `path`.

    Inside a Git repository this is the main checkout, also when `path` is a linked
    worktree or a subdirectory. Outside Git it is `path` itself. A submodule is its own
    repository. The Git metadata files are read directly, so the answer cannot change
    with a slow or missing `git` or an inherited GIT_DIR.
    """
    path = path.resolve()
    checkout = next((top for top in (path, *path.parents) if _is_checkout(top)), None)
    if checkout is None:
        return path
    link = checkout / ".git"
    if link.is_dir():
        return checkout
    target = link.read_text(encoding="utf-8").strip()
    git_dir = checkout / target.removeprefix("gitdir: ")
    if not target.startswith("gitdir: ") or not git_dir.is_dir():
        raise ValueError(f"cannot locate the shared graph: {link} does not name a Git directory")
    common_dir = git_dir / "commondir"  # Git writes this file only for a linked worktree.
    if not common_dir.exists():
        return checkout
    return (git_dir / common_dir.read_text(encoding="utf-8").strip()).resolve().parent


def _load_checkout_details(root: Path) -> LoadedConfig:
    config_path = root / "milknado.toml"
    if config_path.exists():
        return load_config_details(config_path)
    return LoadedConfig(default_config(root), {}, {})


def load_project_details(root: Path) -> LoadedConfig:
    """Load the config of the checkout at `root`, with `db_path` from its graph root."""
    root = root.resolve()
    details = _load_checkout_details(root)
    graph_root = resolve_graph_root(root)
    if graph_root == root:
        return details
    shared = _load_checkout_details(graph_root)
    key = ("db_path",)
    origins = {path: source for path, source in details.origins.items() if path != key}
    if key in shared.origins:
        origins[key] = shared.origins[key]
    config = structs.replace(details.config, db_path=shared.config.db_path)
    return replace(details, config=config, origins=origins)


def load_project_config(root: Path) -> MilknadoConfig:
    return load_project_details(root).config


def load_project_plugins(config: MilknadoConfig) -> tuple[PluginHook, ...]:
    return (*load_plugins(config.plugins), *discover_entry_point_plugins())


def open_project_graph(
    config: MilknadoConfig,
    plugins: tuple[PluginHook, ...] = (),
) -> MikadoGraph:
    config.db_path.parent.mkdir(parents=True, exist_ok=True)
    return MikadoGraph(config.db_path, plugins=plugins, concurrency_limit=config.concurrency_limit)


def open_project(root: Path) -> OpenProject:
    config = load_project_config(root)
    plugins = load_project_plugins(config)
    return OpenProject(open_project_graph(config, plugins), config, plugins)

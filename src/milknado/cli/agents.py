"""agents sub-commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from milknado.cli._helpers import (
    DEFAULT_PROJECT_ROOT,
    typer_option,
)
from milknado.cli._helpers import (
    load_or_default as _load_or_default,
)

console = Console()

agents_app = typer.Typer(name="agents", help="Agent CLI compatibility")


@agents_app.command("check")
def agents_check(
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Print the resolved agent family and execution command."""
    project_root = project_root.resolve()
    config, _ = _load_or_default(project_root)
    console.print(f"[bold]agent_family[/bold]: {config.agent_family}")
    console.print(f"[bold]execution (loop)[/bold]: {config.execution_agent}")

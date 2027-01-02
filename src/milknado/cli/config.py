"""Configuration-inspection commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from milknado.cli._helpers import DEFAULT_PROJECT_ROOT, typer_option
from milknado.domains.common import explain_view, resolved_view
from milknado.project import load_project_details

config_app = typer.Typer(name="config", help="Inspect effective configuration")


@config_app.command("show")
def show(
    resolved: Annotated[
        bool, typer_option("--resolved", help="Print effective runtime config.")
    ] = False,
    explain: Annotated[
        bool, typer_option("--explain", help="Print values with their source layer.")
    ] = False,
    flavor: Annotated[
        str | None, typer_option("--flavor", help="Show one resolved flavor profile.")
    ] = None,
    project_root: Annotated[
        Path, typer_option("--project-root", help="Project root directory")
    ] = DEFAULT_PROJECT_ROOT,
) -> None:
    """Print resolved configuration or source-attributed effective values."""
    if resolved == explain:
        raise typer.BadParameter("choose exactly one of --resolved or --explain")
    details = load_project_details(project_root)
    view = explain_view(details, flavor) if explain else resolved_view(details, flavor)
    typer.echo(json.dumps(view, indent=2, sort_keys=True))

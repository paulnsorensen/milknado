# Path contracts

`domains.common.paths` is the single crust for project-local path normalization: `resolve_project_path` follows filesystem resolution and confines ordinary values to the resolved project root. Absolute paths, traversal, and symlink escapes fail; `TrustedGlobalPath`, created only by `trust_global_path`, explicitly carries the global-config exception.[^1]

Resolution validates the target at the instant it runs. It is not a promise about a later open or write; security-sensitive wiki I/O uses descriptor-relative, no-symlink operations at the use point instead.[^2]

`slugify` is lexical only: blank or punctuation-only input is the empty string, and truncation is deterministic but never makes a slug unique. Naming callers supply their own fallback or collision strategy. Planning owns its separate materialized-spec identifier normalizer because its filenames preserve dots and underscores.[^3]

## Graph root and work root

Every checkout of one Git repository opens one graph database.[^4]

- The **work root** is the directory the caller names. MCP without a `project_root` uses the current directory, or the main checkout when that directory is in a linked worktree. The work root supplies `milknado.toml`, quality gates, worktree creation, run logs, and cancel sentinels.
- The **graph root** supplies only `db_path`. `milknado.project.resolve_graph_root` returns the main checkout for a linked worktree or a subdirectory, a submodule's own checkout for a submodule, and the path itself outside Git.
- The `db_path` setting is read from the graph root's `milknado.toml`. A different value in a worktree or subdirectory has no effect, so a branch cannot split the graph.
- `load_project_config` applies this rule for the CLI, MCP, and workers. Do not open a graph from `load_config(...).db_path` or a hard-coded `.milknado/milknado.db`; both miss the rule.
- A `.git` file that names a missing Git directory raises an error. A silent fallback would create a second graph.
- For worktrees of a bare repository, the graph root is the directory that contains the bare repository. Two bare repositories in one directory therefore share a graph.

Run files stay under the work root. A poll or an async cancel must name the same project root as the run's start: a poll from another checkout shows no log tail, and an async cancel there raises an error and leaves the run alive.

[^1]: src/milknado/domains/common/paths.py:35-68
[^2]: src/milknado/domains/wiki/_locate.py:89-151
[^3]: src/milknado/domains/common/paths.py:7-15; src/milknado/domains/planning/source_material.py:20-27
[^4]: src/milknado/project.py:26-80; tests/test_shared_graph_root.py

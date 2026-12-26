# Changelog

## 0.2.0 (pincher-core, pincher-cli)

### Changed (breaking)

- A shell action runs only in a working bwrap sandbox. Otherwise nothing runs,
  unless `--run-without-sandbox` (`set_run_without_sandbox`) is given.
- `do` and `run` show an action that came from a bundle and need `--yes`.
- `compile` and `mature` return an error: they never did the work.
- Bundles may hold only the four files `pack` writes, at most 1 GiB, and must
  have a manifest and a database.

### Fixed

- Built-ins received `{{path}}` itself instead of the argument.
- Shell output was replaced by "Sandboxed command executed"; output is now
  returned, capped at 64 KiB, with a 30 s time limit.
- The sandbox runs the command with a minimal environment.
- SQL actions return all rows; a failing query is an error. Commands such as
  `update-grub` are no longer read as SQL.
- `file.write` checks the target folder more strictly.
- `pack` left out writes still in the write-ahead log.
- `spectral_clustering`, `modularity` (now signed modularity) and
  `label_propagation` gave wrong answers.
- Resource state became Critical on a steadily half-full machine. PID gains now
  have no effect.
- The veto list matched `/dev` inside `~/development`.
- Confidence now changes when `do` runs a reflex.

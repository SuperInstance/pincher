# pincher-cli

The `pincher` command-line interface, over the [pincher-core](../pincher-core) reflex engine.

Commands: `status` (engine status, reflex count, resource state), `teach` (store a reflex from a pattern and an
action), `match` (look an intent up and print the reflex it matches, without running it), `do` (execute an intent
through the engine) and `run` (a bundle's action, shown first, run with `--yes`). `compile` and `mature` are not supported and
return an error. Shell actions need bubblewrap; `--run-without-sandbox` runs them with no isolation. `--db` and `--log-level` are read from
`PINCHER_DB` and `PINCHER_LOG_LEVEL`.

Licensed under the [MIT License](LICENSE).

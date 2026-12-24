# pincher-core

The core library of [pincher](https://github.com/SuperInstance/pincher): the reflex engine that recognises an
intent it has been taught and answers from its own store, without a model in the loop.

The modules are `intent`, `reflex`, `route`, `embed` (embedding similarity), `db` (the SQLite store),
`migration` (pack and unpack a nail), `sandbox`, `security`, `capability`, `carapace`, `dynamics`, `kernel`,
`resource`, `rpc` and `shell`.

The `pincher` command-line interface is the `pincher-cli` crate; this crate is the library other runtimes use.

Licensed under the [MIT License](LICENSE).

<div align="center">
<img src="assets/hermit-crab.jpg" width="320" alt="Hermit crab" />
</div>

# pincher

*A hermit crab doesn't grow a new shell. It finds one that fits, moves in, and makes it home.*

---

*pincher's reflexes live on as **quilt-pincher** — the same engine, as reactive cells (github.com/SuperInstance/quilt-pincher).*

---

pincher is a reflex engine. A reflex is what happens when input meets pattern before thought arrives. Most AI systems think first — route every message through an LLM, burn tokens and milliseconds on questions that have already been answered a hundred times. pincher does the opposite. For what it has been taught, it responds in milliseconds, without an LLM, at zero marginal cost. The LLM is the thinking layer. pincher is the *shell* — the fast, durable structure that catches the simple cases so the thinking layer only fires when it needs to.

There is no question of replacement. Warm-blooded thought and the spinal reflex are not in competition. The cortex teaches the spinal cord. The spinal cord gets faster. The shell protects the signal.

---

## The Shell

A hermit crab's shell is not its body. The shell is infrastructure — important, necessary, but replaceable. The crab carries its body from shell to shell. The reflexes, not the runtime.

pincher is that shell for AI agents. It sits between the agent's intent and the world, intercepting patterns before they reach expensive machinery. Every intent enters the shell. Within a few milliseconds, the shell decides: do I already know how to handle this?

The answer comes from a vector database — every intent the agent has been taught, embedded into a 384-dimensional space, scored by similarity. A reflex asked for in its own words fires directly. A semi-known one is shown to you and not run. An unknown one is reported as novel: that is the moment for an LLM to compile a new reflex, and that step is not wired in yet.

This is meant to be more than caching. Caching returns the same answer to the same question. pincher ranks reflexes by how close their embeddings are, not by exact string, so a question put differently can still find its reflex. "Show me what's running" and "what processes are active" mapping to one reflex is the goal. That's not cache. That's *understanding* — baked into the shell, not farmed out to a model.

**Where that stands: similarity is not meaning.** The default build compares hashed words and letter trigrams. Measured with it:

| Taught | Asked | Score |
|---|---|---|
| start the server | stop the server | 0.66 |
| turn the lights on | do not turn the lights on | 0.82 |
| copy from backup to live | copy from live to backup | 0.81 |
| send the report to alice | send the report to bob | 0.81 |
| show me what's running | what processes are active | under 0.1 |

So a high score can be the opposite request, and a real paraphrase can score nothing. That is why `do` runs a reflex only when you ask in the words you taught, and why a program using `match` should compare the returned `intent` with what it asked (`match_type: "exact"` means a score of 0.80 or more, not the same words). The `onnx` feature swaps in a sentence model. We have not measured it here, and embedding models often [score a sentence and its negation as similar](https://arxiv.org/abs/2504.00584) (preprint).

```
                     ┌──────────────────────────────────────────┐
                     │               pincher                    │
You say ────▶ Embed ─┼──▶ Reflex Engine: which reflex is closest?│
something    (384D)  │                                          │
                     │   your taught words ──▶ Veto ──▶ Execute │
                     │                                          │
                     │   other words, ≥0.55 ──▶ Show it.        │
                     │                          Do not run.     │
                     │                                          │
                     │   < 0.55 ──▶ "Novel intent."             │
                     │              (LLM compile: not wired in) │
                     │              │                           │
                     │              ▼                           │
                     │   ┌──────────────────────────────┐       │
                     │   │    Reflex Database           │       │
                     │   │    (SQLite + sqlite-vec)     │       │
                     │   └──────────────────────────────┘       │
                     │              │                           │
                     │              ▼                           │
                     │   ┌──────────────────────────────┐       │
                     │   │    .nail Bundle              │       │
                     │   │    (Portable Agent State)    │       │
                     │   └──────────────────────────────┘       │
                     └──────────────────────────────────────────┘
```

Three-tier compute:

```
Fast  (ms):   Your taught words → veto check → execute (no LLM)
Medium:       A near match → shown to you; you decide
Slow   (s):   LLM compilation → new reflex (a learning event; not wired in yet)
```

**The shell is the design.** Not the agent. The shell. The agent will be replaced. The shell will persist. The agent will forget. The shell will remember. The agent will lose context. The shell will preserve shape.

The aim is that every cycle through this engine makes the agent faster and cheaper. The reflex database grows. The match scores climb. The LLM gets called less and less. The spinal cord takes over from the cortex.

---

## The Signal

A signal is what passes through the shell. A pulse of light through fiber. A word through the air. A number through a wire. The signal is transient by its nature — it exists only in motion, and when the motion stops, the signal is gone.

In pincher, the signal is the **pinch**: a structured message that carries intent from the agent to the reflex engine. It is the atomic unit of the reflex architecture.

```
┌───────────────────────────────────────────┐
│          A Pinch (the signal)             │
├───────────────────────────────────────────┤
│ trigger:  "list running containers"       │
│ intent:   list container resources        │
│ context:  { host: "prod-01", ... }        │
│ action:   docker ps ...                   │
│ safety:   sandbox=none, network=local    │
└───────────────────────────────────────────┘
```

The pinch flows through the shell:
1. **Trigger** — the raw input from the agent
2. **Embed** — converted to a 384-dimensional vector
3. **Match** — compared against every known reflex
4. **Act** — if you asked in the taught words, the action runs. Shell actions run only inside bubblewrap. If the sandbox cannot be set up, nothing runs and you get an error; `--run-without-sandbox` overrides that and gives the command all your rights. Built-in and SQL actions run inside pincher itself, outside any sandbox, with the rights of your user. Built-ins take their argument from your words (`pincher do "file.read /etc/hosts"`). An action that came from a bundle is shown first and needs `--yes`.

The veto list is a word check on the text of a command. It catches slips; it is **not a security boundary**. Only teach, and only run, actions you trust.
5. **Learn** — success strengthens the reflex; failure degrades it. (The library's `execute` raises the score; `pincher do` counts and logs the use but does not change it yet)

(The pinch is how to picture a reflex. There is no `Pinch` type in the code.)

The shell is what remains. The coral reef, built from the skeletons of generations. The codebase, edited by a hundred hands. The context window, filled with the debris of earlier conversations. The shell is the accumulated architecture of living things, and that accumulation is what makes future living things possible.

The reflex database is the reef. Every teach is a polyp. Every match is a generation. Every confidence adjustment is adaptation.

---

## The Architecture

pincher is a Rust workspace, two crates:

**`pincher-core`** — all the runtime logic. Reflex engine, vector store, embeddings, sandbox, migration, RPC, security, resource control. Feature-gated for optional components.

**`pincher-cli`** — the `pincher` binary. Clap-based, async via tokio, thin wrapper over the core library.

```
pincher-core/src/
├── reflex/       # The reflex engine (match, execute, teach, confidence)
├── db/           # SQLite vector store with sqlite-vec
├── embed/        # ONNX embeddings (all-MiniLM-L6-v2) + hash fallback
├── sandbox/      # Bubblewrap isolation + veto engine
├── migration/    # .nail pack/unpack with BLAKE3 + tar.zst
├── rpc/          # JSON-RPC server for programmatic control
├── resource/     # PID controller with budgets
├── capability/   # Signed tokens and manifests
├── security/     # Veto word list, bwrap sandbox
├── route/        # Spectral clustering, label propagation, room graphs
├── immunology/   # Pattern-based immune system
├── shell/        # Hardware fingerprinting
└── dynamics/     # Carapace dynamics
```

Two floors, one shell: the reflex engine PROPOSES matches; the veto floor DISPOSES. Confidence ranks candidates; it does not authorise them.

That is the design. Today: `do` runs a reflex only if you asked in its own words (a built-in: its name, then arguments); then a short list of forbidden command substrings can refuse it. That list is a backstop, not a capability check, and it is easy to get around, so teach only actions you would run yourself. The capability-checked, recorded decision is still to be built.

#### Feature Flags

| Flag | What It Unlocks |
|------|----------------|
| `onnx` | Real ONNX Runtime embeddings (all-MiniLM-L6-v2) |
| `landlock` | Reserved; Landlock sandboxing is not implemented |
| `wasmtime` | WASM guest module execution |

Without any features, pincher uses hash-based embedding fallback. It works. It's just less semantically aware — it'll match exact intents perfectly and similar intents less well, and it cannot tell a request from its opposite (see the table above).

---

## The Fleet Context

pincher is the first shell new agents inherit. It is layer 2 of the SuperInstance nervous system:

```
cudaclaw        ← deployed kernels at fleet scale
cuda-oxide      ← compile intent to GPU machine code
flux-core       ← agent cognition as bytecode IR
pincher         ← reflexes: intent → action, ms      ← YOU ARE HERE
open-parallel   ← ternary math: {-1, 0, +1}
```

The layers aren't a pipeline. They're a nervous system. pincher is the spinal cord — fast reflexes, no thinking. The plan: when pincher encounters something novel, it escalates to [flux-core](https://github.com/SuperInstance/flux-core) (the cortex) for deliberation. When a deliberated response proves reliable, it is compiled through [cuda-oxide](https://github.com/SuperInstance/cuda-oxide) and deployed via [cudaclaw](https://github.com/SuperInstance/cudaclaw) so thousands of agents can use it at GPU speed.

The cortex teaches the spinal cord. The spinal cord gets faster. Learning becomes reflex.

The `.nail` file is the connective tissue. Every reflex, every confidence score, every preference — bundled into a portable archive that carries the agent's identity across machines, runtimes, and migrations. The shell is pincher. The `.nail` file is the crab — everything the agent learned, everything it is, packed up and ready to move to the next machine, the next runtime, the next version of itself. The shell can change. The crab carries on.

Same crab. Bigger shell.

**Connected works:**

- [**agent-sync**](https://github.com/SuperInstance/agent-sync) — teaches agents *when* to fire. Timing > quality. The reflex is the lick. The sync is the moment.
- [**character-build**](https://github.com/SuperInstance/character-build) — reads `.nail` bundles as RPG character sheets.
- [**musician-soul**](https://github.com/SuperInstance/musician-soul) — the vector DB that learns from MIDI. Same embedding architecture, different domain.
- [**lever-runner**](https://github.com/SuperInstance/lever-runner) — the sandbox where pincher's reflexes execute.
- [**ternary-types**](https://github.com/SuperInstance/ternary-types) — Z₃ math primitives used throughout routing and matching.
- [**SuperInstance**](https://github.com/SuperInstance/SuperInstance) — the flagship. Onboarding, architecture, the whole story.

---

## Quick Start

```bash
cargo install --locked pincher-cli     # installs the command `pincher`
```

Mind the name. The `pincher` crate on crates.io is an unrelated project, so `cargo install pincher` will not get you this one.

```bash
# Or build from source
git clone https://github.com/SuperInstance/pincher.git
cd pincher
cargo build --release -p pincher-cli
cp target/release/pincher ~/.local/bin/

# Or one-line install
curl -fsSL https://raw.githubusercontent.com/SuperInstance/pincher/main/install.sh | bash
```

First five minutes:

```bash
pincher status                 # Is it alive?
pincher reflexes               # What does it know?
pincher teach --pattern "what day is it" --action '$ date'   # Teach it something new
pincher do "what day is it"    # Runs it
pincher do "what day is today" # Near, but not your words: shows it, runs nothing (exit 6)
pincher doctor                 # Full diagnostic
pincher pack --output crab.nail   # Pack agent state
```

The CLI:

| Command | What It Does |
|---------|-------------|
| `pincher status` | Engine health, reflex count, database path |
| `pincher doctor` | Full diagnostic — ONNX, SQLite, disk, embeddings |
| `pincher teach` | Interactive: store a new intent→action reflex. With `--pattern` and `--action`: no prompts |
| `pincher match --input "..."` | Look up the reflex for an intent **without running it** (`--json` for programs) |
| `pincher do "..."` | Run the reflex you name in its taught words. A near match is shown, not run (exit 6) |
| `pincher reflexes` | List all stored reflexes with confidence scores |
| `pincher compile` | Not supported: returns an error |
| `pincher mature` | Not supported: returns an error |
| `pincher bench` | Embedding latency benchmark |
| `pincher shell-info` | Hardware fingerprint of the current machine |
| `pincher pack` | Bundle agent state → portable `.nail` file |
| `pincher unpack` | Load a `.nail` bundle onto this machine |
| `pincher run` | Show a bundle's action, and run it with `--yes` |
| `pincher publish` | Publish bundle to the reflex registry |
| `pincher gastrolith` | Checkpoint migration management |

### Using pincher from another program

`do` acts on what you name. When you want the reflex layer's answer but not its hands, use `match`: it prints the action and
leaves it to you. The action can then be any text your program understands.

```bash
pincher teach --pattern "bring the intro lights in later" --action '{"cue": "l1", "at_ms": 2500}'
pincher match --input "bring the intro lights in later" --json
# {"action":"{\"cue\": \"l1\", \"at_ms\": 2500}","confidence":0.5,"intent":"bring the intro lights in later","match_type":"exact","matched":true,...}
```

It exits with 5 when nothing is close enough. Logs go to stderr, so stdout is always just the result.
[superinstance-pchi-plugins](https://github.com/SuperInstance/superinstance-pchi-plugins) uses this to let pincher propose
changes to a live show that a person then approves.

Every `pincher do` that runs a reflex is counted and logged. Turning a novel intent into a new reflex is still your move: `pincher teach`.

---

## Design

pincher wears the hermit-crab power armor palette — scavenged, adapted, improvised. Worn brass, oxidized copper, deep teal, bioluminescent green. The aesthetic of a system that was built by inheriting, not by greenfield construction.

```
  #C9A84C   Brass          — worn guild brass. Navigation, borders, headers.
  #4A7C6F   Oxidized Copper — aged copper patina. Cards, backgrounds.
  #1A4B5C   Deep Teal       — shell interior. Dark surfaces, containment.
  #8B4513   Rust            — danger, decay, warning. Accents.
  #3A3F47   Salvage Grey    — salvaged metal. Neutral surfaces, text.
  #00FF88   Bioluminescent  — live data, healthy metrics, active state.
  #E8883A   Warm Amber      — gauge pressure, medium warning, glow.
  #C84B8E   Magenta         — oracle/void signals, anomalies.
```

**Typographic skin:**

| Role | Font | Usage |
|------|------|-------|
| Headers | Playfair Display (serif) | Steampunk gravitas |
| Data / code | JetBrains Mono | Cyberpunk terminal |
| Body | Inter (sans) | Clean, readable |

The shell card pattern — brass-bordered cards with gear-pattern backgrounds, bioluminescent metric readouts, riveted edges — carries the design language. pincher's dashboards and diagnostics surface as shell interiors: warm, dark, instrumented, alive.

For the full design system, see [the hermit-crab aesthetic design](https://github.com/SuperInstance/hermit-crab-aesthetic-design).

---

## Version history

| Version | Released | What changed |
|---|---|---|
| 0.2.0 | see crates.io | No shell action without a sandbox unless you say so; bundle actions need `--yes`; built-ins take arguments; `compile` and `mature` return errors. See [CHANGELOG.md](CHANGELOG.md). |
| 0.1.0 | see crates.io | First release. |

## License

MIT

---

*The crab inherits the shell. The shell becomes the armor. The armor carries the fleet.*

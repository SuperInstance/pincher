//! Reflex engine — the heart of PincherOS
//!
//! The ReflexEngine coordinates intent matching, reflex execution,
//! confidence tracking, and the teach/learn cycle.

use crate::db::schema::{self, ReflexRow};
use crate::embed::Embedder;
use crate::reflex::matcher::{
    match_reflex, match_reflex_with_thresholds, MatchResult, MatchThresholds,
};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;
use tracing::{debug, info, instrument, warn};

/// Reflex engine errors.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Database error: {0}")]
    Db(#[from] rusqlite::Error),

    #[error("Embedding error: {0}")]
    Embed(#[from] crate::embed::EmbedError),

    #[error("Match error: {0}")]
    Match(#[from] crate::reflex::matcher::MatchError),

    #[error("Execution error: {0}")]
    Execution(String),

    #[error("Reflex not found: {0}")]
    ReflexNotFound(String),

    #[error("Vetoed: {0}")]
    Vetoed(String),

    #[error("Resource constraint: {0}")]
    ResourceConstraint(String),
}

/// Result type for engine operations.
pub type EngineResult<T> = Result<T, EngineError>;

/// Interval between automatic WAL checkpoints (seconds).
const WAL_CHECKPOINT_INTERVAL_SECS: u64 = 30;

/// Number of write operations after which a WAL checkpoint is triggered.
const WAL_CHECKPOINT_OPS_THRESHOLD: u64 = 100;

/// A learned reflex with its metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reflex {
    pub id: String,
    pub intent: String,
    pub action: String,
    pub confidence: f64,
    pub invoke_count: i64,
}

impl From<ReflexRow> for Reflex {
    fn from(row: ReflexRow) -> Self {
        Reflex {
            id: row.id,
            intent: row.intent,
            action: row.action_sql,
            confidence: row.confidence,
            invoke_count: row.invoke_count,
        }
    }
}

/// The result of executing a reflex or processing an intent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Execution {
    pub output: String,
    pub latency_ms: i64,
    pub confidence: f64,
    pub match_type: MatchType,
    pub reflex_id: Option<String>,
    pub intent: String,
    /// Whether the action was run. It is not for a novel intent, nor for a match
    /// that was not asked for in the reflex's own words.
    pub executed: bool,
}

/// How an intent was matched to a reflex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchType {
    Exact,
    Similar,
    Novel,
    Builtin,
}

impl std::fmt::Display for MatchType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatchType::Exact => write!(f, "exact"),
            MatchType::Similar => write!(f, "similar"),
            MatchType::Novel => write!(f, "novel"),
            MatchType::Builtin => write!(f, "builtin"),
        }
    }
}

/// Confidence update delegates to the proper multiplicative model in confidence.rs.
/// See [`crate::reflex::confidence::update_confidence`] for details.
fn update_confidence(current: f64, success: bool) -> f64 {
    crate::reflex::confidence::update_confidence(current, success)
}

/// Whether `input` asks for this reflex in its own words, so that it may run
/// without anyone confirming it.
///
/// A similarity score is not enough: "stop the server" scores 0.66 against a
/// taught "start the server", and a reordered or negated request can score
/// above the 0.80 "exact" threshold. Built-in reflexes take their arguments
/// after their name.
fn asked_for(intent: &str, input: &str) -> bool {
    input == intent
        || (is_builtin_intent(intent)
            && input
                .strip_prefix(intent)
                .is_some_and(|rest| rest.starts_with(' ')))
}

/// The answer for a match that needs confirming: what would run, and nothing run.
fn held(reflex: &ReflexRow, similarity: f32, match_type: MatchType, start: Instant) -> Execution {
    Execution {
        output: format!(
            "[NOT RUN] The closest reflex is \"{}\" (similarity {:.2}%), which is not what was asked, \
             word for word. Its action is: {}",
            reflex.intent,
            similarity * 100.0,
            reflex.action_sql,
        ),
        latency_ms: start.elapsed().as_millis() as i64,
        confidence: reflex.confidence,
        match_type,
        reflex_id: Some(reflex.id.clone()),
        intent: reflex.intent.clone(),
        executed: false,
    }
}

/// Built-in reflex dispatch table.
/// The argument of a built-in: what follows its name in the input, or in the
/// action if the input has none.
fn builtin_argument<'a>(intent: &str, action: &'a str, input: &'a str) -> &'a str {
    let after = |text: &'a str| {
        text.trim()
            .strip_prefix(intent)
            .filter(|rest| rest.is_empty() || rest.starts_with(' '))
            .map(str::trim)
    };
    match after(input) {
        Some(rest) if !rest.is_empty() => rest,
        Some(_) => after(action).filter(|a| !a.starts_with("{{")).unwrap_or(""),
        // `execute` may be given the bare argument.
        None => input.trim(),
    }
}

fn required<'a>(argument: &'a str, usage: &str) -> EngineResult<&'a str> {
    // A leading '-' would be read as an option by the program that gets it.
    if argument.is_empty() || argument.starts_with('-') {
        Err(EngineError::Execution(format!("usage: {usage}")))
    } else {
        Ok(argument)
    }
}

fn dispatch_builtin(intent: &str, action: &str, input: &str) -> EngineResult<String> {
    let argument = builtin_argument(intent, action, input);
    match intent {
        "system.info" => builtin_system_info(),
        "file.read" => builtin_file_read(required(argument, "file.read <path>")?),
        "file.write" => builtin_file_write(required(argument, "file.write <path> <text>")?),
        "process.list" => builtin_process_list(),
        "process.kill" => builtin_process_kill(required(argument, "process.kill <pid>")?),
        "network.ping" => builtin_network_ping(required(argument, "network.ping <host>")?),
        "git.status" => builtin_git(argument, &["status", "--porcelain"]),
        "git.diff" => {
            let revision = if argument.is_empty() {
                "HEAD"
            } else {
                required(argument, "git.diff [revision]")?
            };
            builtin_git(
                "",
                &["diff", "--no-ext-diff", "--no-textconv", revision, "--"],
            )
        }
        "docker.ps" => builtin_docker_ps(),
        "env.get" => builtin_env_get(required(argument, "env.get <name>")?),
        _ => Err(EngineError::Execution(format!(
            "Unknown built-in reflex: {}",
            intent
        ))),
    }
}

/// Run a command directly: no shell, a near-empty environment, in /tmp.
fn run_unsandboxed(command: &str) -> EngineResult<crate::security::sandbox::BoundedOutput> {
    let mut parts = command.split_whitespace();
    let binary = parts.next().unwrap_or_default();
    let mut process = std::process::Command::new(binary);
    process
        .args(parts)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/tmp")
        .current_dir("/tmp");
    run_program(process, binary)
}

fn run_program(
    command: std::process::Command,
    name: &str,
) -> EngineResult<crate::security::sandbox::BoundedOutput> {
    crate::security::sandbox::run_bounded(command, std::time::Duration::from_secs(30))
        .map_err(|e| EngineError::Execution(format!("Failed to run '{name}': {e}")))
}

/// The main reflex engine.
pub struct ReflexEngine {
    conn: Connection,
    embedder: Embedder,
    /// Timestamp (in seconds since a reference epoch) of the last WAL checkpoint.
    last_checkpoint_epoch: Arc<AtomicU64>,
    /// Approximate count of write operations since the last WAL checkpoint.
    ops_since_checkpoint: Arc<AtomicU64>,
    run_without_sandbox: bool,
}

impl ReflexEngine {
    /// Create a new ReflexEngine with the given database connection and embedder.
    pub fn new(conn: Connection, embedder: Embedder) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            conn,
            embedder,
            last_checkpoint_epoch: Arc::new(AtomicU64::new(now)),
            ops_since_checkpoint: Arc::new(AtomicU64::new(0)),
            run_without_sandbox: false,
        }
    }

    /// Allow shell actions to run with no isolation when the sandbox cannot be
    /// set up. They then have all the rights of this process. Off by default:
    /// without a sandbox a shell action is an error and nothing runs.
    pub fn set_run_without_sandbox(&mut self, allow: bool) {
        self.run_without_sandbox = allow;
    }

    /// The reflex that [`do_command`](Self::do_command) would run for `input`,
    /// if any, so that it can be shown first. Nothing is executed.
    pub fn planned(&self, input: &str) -> EngineResult<Option<Reflex>> {
        if let Some(row) = self.builtin_with_argument(input)? {
            return Ok(Some(row.into()));
        }
        Ok(match match_reflex(&self.conn, &self.embedder, input)? {
            MatchResult::Exact { reflex, .. } | MatchResult::Similar { reflex, .. }
                if asked_for(&reflex.intent, input) =>
            {
                Some(reflex.into())
            }
            _ => None,
        })
    }

    /// A taught built-in named by the first word of `input`.
    fn builtin_with_argument(&self, input: &str) -> EngineResult<Option<ReflexRow>> {
        match input.split_once(' ') {
            Some((head, _)) if is_builtin_intent(head) => {
                Ok(schema::get_reflex_by_intent(&self.conn, head)?)
            }
            _ => Ok(None),
        }
    }

    /// Create a new ReflexEngine by opening the database at the given path.
    ///
    /// The underlying SQLite connection is opened with WAL journal mode
    /// and a 5-second busy timeout (see [`schema::init_db`]).
    ///
    /// Periodic WAL checkpoint management runs automatically on write
    /// operations: `PRAGMA wal_checkpoint(TRUNCATE)` is invoked every
    /// ~30 seconds or after 100 write operations, whichever comes first.
    /// If the DB is busy, it falls back to PASSIVE mode.
    pub fn open(
        db_path: &std::path::Path,
        model_path: Option<&std::path::Path>,
    ) -> EngineResult<Self> {
        let conn = schema::init_db(db_path)?;
        let embedder = Embedder::new(model_path)?;

        let engine = Self::new(conn, embedder);

        // Seed embeddings for built-in reflexes (non-fatal)
        // We can't access conn after moving it, so we'll skip this for now
        // In a real implementation, we'd pass the conn separately or use interior mutability

        Ok(engine)
    }

    /// Teach the engine a new reflex, or change what a known intent does.
    ///
    /// Built-in intents keep their action: they are dispatched by name.
    #[instrument(skip(self, action))]
    pub fn teach(&mut self, intent: &str, action: &str) -> EngineResult<Reflex> {
        info!(intent = intent, "Teaching new reflex");

        if let Some(mut existing) = schema::get_reflex_by_intent(&self.conn, intent)? {
            info!(
                intent = intent,
                existing_id = %existing.id,
                "Reflex with this intent already exists — updating"
            );

            let embedding = self.embedder.embed(intent)?;
            schema::update_reflex_embedding(&self.conn, &existing.id, &embedding)?;
            if !is_builtin_intent(intent) && existing.action_sql != action {
                schema::update_reflex_action(&self.conn, &existing.id, action)?;
                existing.action_sql = action.to_string();
            }
            self.record_write_and_checkpoint();

            return Ok(Reflex::from(existing));
        }

        let embedding = self.embedder.embed(intent)?;
        let id = uuid::Uuid::new_v4().to_string();

        schema::insert_reflex(&self.conn, &id, intent, action, &embedding, 0.5)?;
        self.record_write_and_checkpoint();

        info!(
            reflex_id = id,
            intent = intent,
            "New reflex taught successfully"
        );

        Ok(Reflex {
            id,
            intent: intent.to_string(),
            action: action.to_string(),
            confidence: 0.5,
            invoke_count: 0,
        })
    }

    /// Process a command intent through the reflex engine.
    ///
    /// A reflex is run only when `intent` is its taught text (a built-in: its
    /// name, then any arguments). Any other match comes back with `executed`
    /// false, for the caller to show and confirm.
    #[instrument(skip(self))]
    pub fn do_command(&mut self, intent: &str) -> EngineResult<Execution> {
        info!(intent = intent, "Processing command");
        let start = Instant::now();

        if let Some(reflex) = self.builtin_with_argument(intent)? {
            return self.execute_reflex(&reflex, intent, MatchType::Builtin);
        }
        let match_result = match_reflex(&self.conn, &self.embedder, intent)?;

        let execution = match match_result {
            MatchResult::Exact { similarity, reflex } if !asked_for(&reflex.intent, intent) => {
                held(&reflex, similarity, MatchType::Exact, start)
            }

            MatchResult::Similar { similarity, reflex } if !asked_for(&reflex.intent, intent) => {
                held(&reflex, similarity, MatchType::Similar, start)
            }

            MatchResult::Exact { similarity, reflex } => {
                info!(
                    intent = intent,
                    similarity = similarity,
                    reflex_id = %reflex.id,
                    "Exact match — short-circuiting to reflex execution"
                );

                self.execute_reflex(&reflex, intent, MatchType::Exact)?
            }

            MatchResult::Similar { similarity, reflex } => {
                info!(
                    intent = intent,
                    similarity = similarity,
                    reflex_id = %reflex.id,
                    "Similar match — executing with potential LLM refinement"
                );

                let mut exec = self.execute_reflex(&reflex, intent, MatchType::Similar)?;
                exec.output = format!(
                    "[SIMILAR MATCH: {:.2}%] {}\n---\nThis response may need LLM refinement.",
                    similarity * 100.0,
                    exec.output
                );
                exec
            }

            MatchResult::Novel { best_similarity } => {
                info!(
                    intent = intent,
                    best_similarity = best_similarity,
                    "Novel intent — no matching reflex found"
                );

                Execution {
                    output: format!(
                        "[NOVEL INTENT] No matching reflex found (best similarity: {:.2}%).",
                        best_similarity * 100.0,
                    ),
                    latency_ms: start.elapsed().as_millis() as i64,
                    confidence: best_similarity as f64,
                    match_type: MatchType::Novel,
                    reflex_id: None,
                    intent: intent.to_string(),
                    executed: false,
                }
            }
        };

        Ok(execution)
    }

    /// Find the best reflex for an intent, without running anything.
    ///
    /// Classified as in `do_command`, except that anything from `min_similarity` up is
    /// returned, however far below the usual threshold for `Similar`.
    ///
    /// For callers that treat a reflex's action as data, or want to show it to a person
    /// before it runs. Neither the reflex's use count nor the action log changes.
    pub fn match_command(&self, intent: &str, min_similarity: f32) -> EngineResult<MatchResult> {
        let usual = MatchThresholds::default();
        let thresholds = MatchThresholds {
            similar: usual.similar.min(min_similarity),
            ..usual
        };
        Ok(match_reflex_with_thresholds(
            &self.conn,
            &self.embedder,
            intent,
            &thresholds,
        )?)
    }

    /// Execute a specific reflex.
    #[instrument(skip(self, reflex))]
    pub fn execute(&mut self, reflex: &Reflex, input: &str) -> EngineResult<Execution> {
        let start = Instant::now();

        // SECURITY: Run veto check before any execution
        self.check_veto(&reflex.intent, &reflex.action)?;

        let is_builtin = is_builtin_intent(&reflex.intent);
        let result = self.run_action(&reflex.intent, &reflex.action, input);
        self.confidence_update(&reflex.id, result.is_ok())?;
        let output = result?;

        let latency_ms = start.elapsed().as_millis() as i64;

        schema::increment_reflex_invoke(&self.conn, &reflex.id)?;
        schema::log_action(
            &self.conn,
            &reflex.id,
            input,
            &output,
            latency_ms,
            reflex.confidence,
        )?;
        self.record_write_and_checkpoint();

        Ok(Execution {
            output,
            latency_ms,
            confidence: reflex.confidence,
            match_type: if is_builtin {
                MatchType::Builtin
            } else {
                MatchType::Exact
            },
            reflex_id: Some(reflex.id.clone()),
            intent: reflex.intent.clone(),
            executed: true,
        })
    }

    /// Execute a reflex row (internal helper).
    fn execute_reflex(
        &mut self,
        reflex: &ReflexRow,
        input: &str,
        match_type: MatchType,
    ) -> EngineResult<Execution> {
        let start = Instant::now();

        // SECURITY: Run veto check before any execution
        self.check_veto(&reflex.intent, &reflex.action_sql)?;

        let result = self.run_action(&reflex.intent, &reflex.action_sql, input);
        self.confidence_update(&reflex.id, result.is_ok())?;
        let output = result?;

        let latency_ms = start.elapsed().as_millis() as i64;

        schema::increment_reflex_invoke(&self.conn, &reflex.id)?;

        schema::log_action(
            &self.conn,
            &reflex.id,
            input,
            &output,
            latency_ms,
            reflex.confidence,
        )?;
        self.record_write_and_checkpoint();

        Ok(Execution {
            output,
            latency_ms,
            confidence: reflex.confidence,
            match_type,
            reflex_id: Some(reflex.id.clone()),
            intent: reflex.intent.clone(),
            executed: true,
        })
    }

    /// Check veto policy for the given intent and action.
    ///
    /// Returns `Ok(())` if the action is allowed or requires only confirmation;
    /// returns `Err(EngineError::Vetoed)` if the action is denied.
    fn run_action(&self, intent: &str, action: &str, input: &str) -> EngineResult<String> {
        if is_builtin_intent(intent) {
            dispatch_builtin(intent, action, input)
        } else {
            self.execute_action_sql(action, input)
        }
    }

    fn check_veto(&self, intent: &str, action: &str) -> EngineResult<()> {
        // SECURITY: Run veto check before any execution
        let action_to_check = if is_builtin_intent(intent) {
            intent
        } else {
            action
        };
        let veto_context = crate::security::veto::ExecutionContext::for_command(action_to_check);
        let veto_engine = crate::security::veto::VetoEngine::default();
        let veto_result = veto_engine
            .check(action_to_check, &veto_context)
            .map_err(|e| EngineError::Vetoed(format!("Veto check failed: {}", e)))?;
        match &veto_result {
            crate::security::veto::VetoDecision::Deny(reason) => {
                return Err(EngineError::Vetoed(format!("Action denied: {}", reason)));
            }
            crate::security::veto::VetoDecision::RequireConfirmation(reason) => {
                debug!("Action requires confirmation (proceeding): {}", reason);
            }
            crate::security::veto::VetoDecision::Allow => {}
        }
        Ok(())
    }

    /// Execute an action SQL string.
    ///
    /// Supports SELECT, INSERT, UPDATE, and DELETE queries.
    /// Dynamic SQL interpolation via `{{...}}` is **prohibited** for security.
    /// Shell commands are routed through the sandboxed executor.
    fn execute_action_sql(&self, action_sql: &str, _input: &str) -> EngineResult<String> {
        debug!(action_sql = action_sql, "Executing action SQL");

        // SECURITY: Reject any action that interpolates user input into SQL or shell.
        if action_sql.contains("{{input}}") || action_sql.contains("{{") {
            return Err(EngineError::Execution(
                "Dynamic SQL/shell interpolation is prohibited. Use parameterized builtins instead.".into()
            ));
        }

        // SQL is a statement keyword followed by white space, so that shell
        // commands such as `update-grub` stay shell commands.
        let keyword = action_sql
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_ascii_uppercase();
        match keyword.as_str() {
            "SELECT" => self.query_sql(action_sql),
            "INSERT" | "UPDATE" | "DELETE" => self
                .conn
                .execute(action_sql, [])
                .map(|rows| format!("OK: {} row(s) affected", rows))
                .map_err(|e| EngineError::Execution(format!("SQL mutation failed: {}", e))),
            _ => {
                let action = action_sql.trim();
                let command = action.strip_prefix('$').unwrap_or(action).trim();
                self.execute_action_shell(command)
            }
        }
    }

    /// All rows, columns separated by tabs, up to `MAX_ROWS` rows.
    fn query_sql(&self, sql: &str) -> EngineResult<String> {
        use rusqlite::types::ValueRef;
        const MAX_ROWS: usize = 1000;
        let mut statement = self.conn.prepare(sql)?;
        let columns = statement.column_count();
        let mut rows = statement.query([])?;
        let mut lines = Vec::new();
        while let Some(row) = rows.next()? {
            if lines.len() == MAX_ROWS {
                lines.push("[more rows not shown]".to_string());
                break;
            }
            let mut fields = Vec::with_capacity(columns);
            for i in 0..columns {
                fields.push(match row.get_ref(i)? {
                    ValueRef::Null => "NULL".to_string(),
                    ValueRef::Integer(v) => v.to_string(),
                    ValueRef::Real(v) => v.to_string(),
                    ValueRef::Text(v) => String::from_utf8_lossy(v).into_owned(),
                    ValueRef::Blob(v) => format!("[{} byte blob]", v.len()),
                });
            }
            lines.push(fields.join("\t"));
        }
        Ok(lines.join("\n"))
    }

    /// Run a shell command in the bwrap sandbox. If the sandbox cannot be set
    /// up nothing runs, unless [`set_run_without_sandbox`](Self::set_run_without_sandbox)
    /// was called.
    fn execute_action_shell(&self, command: &str) -> EngineResult<String> {
        use crate::security::sandbox::{self, Capability, CapabilityManifest};
        if command.is_empty() {
            return Err(EngineError::Execution("Empty shell command".into()));
        }
        let manifest = CapabilityManifest::new("reflex-shell")
            .with_capability(Capability::FilesystemRead)
            .with_capability(Capability::Subprocess)
            .with_read_path("/usr")
            .with_read_path("/bin")
            .with_read_path("/lib")
            .with_read_path("/tmp")
            .with_read_path(".");
        // Try the sandbox with a command that does nothing, so that a sandbox
        // that cannot start is told apart from a command that fails.
        let ready = sandbox::build_sandbox(&manifest).and_then(|config| {
            let probe = sandbox::execute_sandboxed_output("true", &config)?;
            if probe.status.success() {
                Ok(config)
            } else {
                Err(sandbox::SandboxError::Execution(probe.stderr))
            }
        });
        let output = match ready {
            Ok(config) => sandbox::execute_sandboxed_output(command, &config)
                .map_err(|e| EngineError::Execution(e.to_string()))?,
            Err(_) if self.run_without_sandbox => {
                warn!("running a shell action WITHOUT a sandbox");
                run_unsandboxed(command)?
            }
            Err(e) => {
                return Err(EngineError::Execution(format!(
                    "The sandbox could not be set up, so nothing was run ({}). Install bubblewrap, \
                     or pass --run-without-sandbox to run with no isolation at all.",
                    e.to_string().trim()
                )))
            }
        };
        if output.status.success() {
            Ok(output.stdout)
        } else {
            Err(EngineError::Execution(format!(
                "Command '{}' failed ({}): {}",
                command,
                output.status,
                output.stderr.trim()
            )))
        }
    }

    /// Update a reflex's confidence: +0.05 on success, -0.10 on failure, clamped to [0.0, 1.0].
    #[instrument(skip(self))]
    pub fn confidence_update(&mut self, reflex_id: &str, success: bool) -> EngineResult<()> {
        let reflex = schema::get_reflex_by_id(&self.conn, reflex_id)?
            .ok_or_else(|| EngineError::ReflexNotFound(reflex_id.to_string()))?;

        let new_confidence = update_confidence(reflex.confidence, success);

        debug!(
            reflex_id = reflex_id,
            old_confidence = reflex.confidence,
            new_confidence = new_confidence,
            success = success,
            "Updated reflex confidence"
        );

        schema::update_reflex_confidence(&self.conn, reflex_id, new_confidence)?;
        Ok(())
    }

    /// Perform a WAL checkpoint if enough time has elapsed or enough write
    /// operations have accumulated since the last checkpoint.
    ///
    /// Runs `PRAGMA wal_checkpoint(TRUNCATE)` to prevent unbounded WAL growth.
    /// If TRUNCATE fails (e.g. the DB is busy), falls back to PASSIVE mode
    /// which only checkpoints what it can without blocking readers or writers.
    ///
    /// Called automatically by write operations (`teach`, `execute`, etc.).
    pub fn checkpoint_wal_if_needed(&self) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let last = self.last_checkpoint_epoch.load(Ordering::Relaxed);
        let ops = self.ops_since_checkpoint.load(Ordering::Relaxed);

        let elapsed = now.saturating_sub(last);
        if elapsed < WAL_CHECKPOINT_INTERVAL_SECS && ops < WAL_CHECKPOINT_OPS_THRESHOLD {
            return;
        }

        // Reset counters early so concurrent calls don't both attempt a checkpoint
        if self
            .last_checkpoint_epoch
            .compare_exchange(last, now, Ordering::Release, Ordering::Relaxed)
            .is_err()
        {
            return; // another thread already started a checkpoint
        }
        self.ops_since_checkpoint.store(0, Ordering::Relaxed);

        debug!(
            elapsed_secs = elapsed,
            ops_since_last = ops,
            "Performing WAL checkpoint (TRUNCATE)"
        );

        // TRUNCATE is ideal — resets the WAL to minimal size — but requires
        // that no other readers/writers hold the WAL open.
        // PRAGMA statements return rows; use query_row and discard the result.
        if let Err(e) = self
            .conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
        {
            debug!(
                error = %e,
                "WAL checkpoint TRUNCATE failed, retrying with PASSIVE"
            );
            if let Err(e2) = self
                .conn
                .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |_| Ok(()))
            {
                warn!("WAL checkpoint (PASSIVE) also failed: {}", e2);
            }
        }
    }

    /// Record a write operation for checkpoint accounting.
    ///
    /// Each call increments the operation counter and triggers a WAL
    /// checkpoint if the threshold has been reached.
    fn record_write_and_checkpoint(&self) {
        self.ops_since_checkpoint.fetch_add(1, Ordering::Relaxed);
        self.checkpoint_wal_if_needed();
    }

    /// Get the database connection reference.
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Get the embedder reference.
    pub fn embedder(&self) -> &Embedder {
        &self.embedder
    }

    /// Get status information about the engine.
    pub fn get_status(&self) -> EngineResult<EngineStatus> {
        let reflex_count = schema::get_reflex_count(&self.conn)?;
        let action_count = schema::get_action_log_count(&self.conn)?;

        Ok(EngineStatus {
            reflex_count,
            action_log_count: action_count,
            embedder_loaded: self.embedder.is_loaded(),
        })
    }
}

/// Engine status summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatus {
    pub reflex_count: i64,
    pub action_log_count: i64,
    pub embedder_loaded: bool,
}

/// Check if an intent corresponds to a built-in reflex.
fn is_builtin_intent(intent: &str) -> bool {
    matches!(
        intent,
        "system.info"
            | "file.read"
            | "file.write"
            | "process.list"
            | "process.kill"
            | "network.ping"
            | "git.status"
            | "git.diff"
            | "docker.ps"
            | "env.get"
    )
}

// ── Built-in Reflex Implementations ──────────────────────────────────

fn builtin_system_info() -> EngineResult<String> {
    use sysinfo::System;
    let mut sys = System::new_all();
    sys.refresh_all();

    let info = serde_json::json!({
        "hostname": System::host_name().unwrap_or_default(),
        "os": System::name().unwrap_or_default(),
        "os_version": System::os_version().unwrap_or_default(),
        "cpu_count": sys.cpus().len(),
        "ram_total_mb": sys.total_memory() / 1024 / 1024,
        "ram_used_mb": sys.used_memory() / 1024 / 1024,
        "uptime_secs": System::uptime(),
    });

    Ok(serde_json::to_string_pretty(&info).unwrap_or_else(|_| format!("{:?}", info)))
}

fn builtin_file_read(path: &str) -> EngineResult<String> {
    const MAX_BYTES: u64 = 1 << 20;
    let canonical = std::path::Path::new(path).canonicalize().map_err(|e| {
        EngineError::Execution(format!("Path resolution failed for '{}': {}", path, e))
    })?;

    let path_str = canonical.to_string_lossy();

    // Block sensitive paths
    const BLOCKED_PREFIXES: &[&str] = &[
        "/etc/shadow",
        "/etc/ssh",
        "/root/.ssh",
        "/proc/self/environ",
        "/etc/gshadow",
        "/etc/passwd-",
        "/etc/shadow-",
    ];
    for prefix in BLOCKED_PREFIXES {
        if path_str.starts_with(prefix) {
            return Err(EngineError::Execution(format!(
                "Access to '{}' is forbidden by security policy",
                prefix
            )));
        }
    }

    let failed = |e: std::io::Error| {
        EngineError::Execution(format!("Failed to read file '{}': {}", path, e))
    };
    let meta = std::fs::metadata(&canonical).map_err(failed)?;
    // A device or pipe could be read for ever.
    if !meta.is_file() || meta.len() > MAX_BYTES {
        return Err(EngineError::Execution(format!(
            "'{path}' is not an ordinary file of at most {MAX_BYTES} bytes"
        )));
    }
    let mut content = String::new();
    std::io::Read::read_to_string(
        &mut std::io::Read::take(std::fs::File::open(&canonical).map_err(failed)?, MAX_BYTES),
        &mut content,
    )
    .map_err(failed)?;
    Ok(content)
}

/// Writes only under /tmp, /var/tmp or the current folder.
fn builtin_file_write(argument: &str) -> EngineResult<String> {
    use std::path::Path;
    let (path, content) = argument.split_once(' ').unwrap_or((argument, ""));
    let refused = || {
        EngineError::Execution(
            "File writes are restricted to /tmp, /var/tmp and the current folder".into(),
        )
    };
    let target = Path::new(path);
    let name = target.file_name().ok_or_else(refused)?;
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let parent = parent.canonicalize().map_err(|_| refused())?;
    let here = std::env::current_dir().and_then(|d| d.canonicalize()).ok();
    let allowed = parent.starts_with("/tmp")
        || parent.starts_with("/var/tmp")
        || here.is_some_and(|h| h.parent().is_some() && parent.starts_with(h));
    let full = parent.join(name);
    // A link could point anywhere.
    if !allowed
        || full
            .symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink())
    {
        return Err(refused());
    }
    std::fs::write(&full, content)
        .map_err(|e| EngineError::Execution(format!("Failed to write file '{}': {}", path, e)))?;
    Ok(format!("Successfully wrote to {}", path))
}

fn builtin_process_list() -> EngineResult<String> {
    use sysinfo::System;
    let mut sys = System::new_all();
    sys.refresh_all();

    let mut processes: Vec<_> = sys
        .processes()
        .iter()
        .map(|(pid, proc_info)| {
            serde_json::json!({
                "pid": pid.as_u32(),
                "name": proc_info.name().to_string_lossy(),
                "cpu_usage": format!("{:.1}%", proc_info.cpu_usage()),
                "memory_mb": proc_info.memory() / 1024 / 1024,
            })
        })
        .collect();

    processes.truncate(20);

    Ok(serde_json::to_string_pretty(&processes)
        .unwrap_or_else(|_| "No processes found".to_string()))
}

fn builtin_process_kill(pid_str: &str) -> EngineResult<String> {
    let pid: u32 = pid_str
        .trim()
        .parse()
        .map_err(|_| EngineError::Execution(format!("Invalid PID: '{}'", pid_str)))?;

    // SECURITY: Block killing system processes and self
    let self_pid = std::process::id();
    if pid <= 100 {
        return Err(EngineError::Execution(format!(
            "Cannot kill system process (PID {} <= 100)",
            pid
        )));
    }
    if pid == self_pid {
        return Err(EngineError::Execution(
            "Cannot kill self (PincherOS process)".into(),
        ));
    }

    use sysinfo::{Pid, System};
    let mut sys = System::new_all();
    sys.refresh_all();

    let pid_obj = Pid::from_u32(pid);
    if let Some(process) = sys.process(pid_obj) {
        process.kill();
        Ok(format!(
            "Killed process {} ({})",
            pid,
            process.name().to_string_lossy()
        ))
    } else {
        Err(EngineError::Execution(format!("Process {} not found", pid)))
    }
}

fn builtin_network_ping(host: &str) -> EngineResult<String> {
    let mut command = std::process::Command::new("ping");
    command.args(["-c", "1", "-W", "5", "--", host]);
    let output = run_program(command, "ping")?;
    if output.status.success() {
        Ok(output.stdout)
    } else {
        Err(EngineError::Execution(format!(
            "Ping failed: {}{}",
            output.stdout, output.stderr
        )))
    }
}

/// git with the hooks that a repository's own config could use turned off.
fn builtin_git(repo: &str, args: &[&str]) -> EngineResult<String> {
    let mut command = std::process::Command::new("git");
    command.args(["-c", "core.fsmonitor=false"]).args(args);
    if !repo.is_empty() {
        command.current_dir(repo);
    }
    let output = run_program(command, "git")?;
    if output.status.success() {
        Ok(output.stdout)
    } else {
        Err(EngineError::Execution(format!(
            "git failed: {}",
            output.stderr
        )))
    }
}

fn builtin_docker_ps() -> EngineResult<String> {
    let mut command = std::process::Command::new("docker");
    command.args([
        "ps",
        "--format",
        "{{.ID}}\\t{{.Image}}\\t{{.Status}}\\t{{.Names}}",
    ]);
    let output = run_program(command, "docker ps")?;
    if !output.status.success() {
        return Err(EngineError::Execution(format!(
            "docker ps failed: {}",
            output.stderr
        )));
    }

    Ok(output.stdout)
}

fn builtin_env_get(var_name: &str) -> EngineResult<String> {
    // SECURITY: Only allow reading from a safe allowlist
    const SAFE_VARS: &[&str] = &[
        "HOME",
        "USER",
        "SHELL",
        "LANG",
        "PATH",
        "TERM",
        "EDITOR",
        "PWD",
        "OLDPWD",
        "HOSTNAME",
        "LOGNAME",
        "COLORTERM",
    ];
    if !SAFE_VARS.contains(&var_name) {
        return Err(EngineError::Execution(format!(
            "Reading environment variable '{}' is not permitted — only safe variables are allowed",
            var_name
        )));
    }

    match std::env::var(var_name) {
        Ok(value) => Ok(format!("{}={}", var_name, value)),
        Err(_) => Ok(format!("Environment variable '{}' not set", var_name)),
    }
}

//! Sandbox integration for PincherOS
//!
//! Provides capability-based sandboxing. When the `landlock` feature is
//! enabled, uses landlock for filesystem access restrictions. Otherwise,
//! uses a simplified approach with bubblewrap (bwrap) fallback.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tracing::{info, instrument, warn};

/// Sandbox errors.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Sandbox execution failed: {0}")]
    Execution(String),

    #[error("Capability denied: {0}")]
    CapabilityDenied(String),

    #[error("bwrap not found: {0}")]
    BwrapNotFound(String),

    #[error("Landlock error: {0}")]
    Landlock(String),
}

/// Result type for sandbox operations.
pub type SandboxResult<T> = Result<T, SandboxError>;

/// Capabilities that can be granted to a sandboxed execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Capability {
    Network,
    FilesystemRead,
    FilesystemWrite,
    Subprocess,
    Gpu,
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Capability::Network => write!(f, "network"),
            Capability::FilesystemRead => write!(f, "filesystem_read"),
            Capability::FilesystemWrite => write!(f, "filesystem_write"),
            Capability::Subprocess => write!(f, "subprocess"),
            Capability::Gpu => write!(f, "gpu"),
        }
    }
}

impl std::str::FromStr for Capability {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "network" => Ok(Capability::Network),
            "filesystem_read" => Ok(Capability::FilesystemRead),
            "filesystem_write" => Ok(Capability::FilesystemWrite),
            "subprocess" => Ok(Capability::Subprocess),
            "gpu" => Ok(Capability::Gpu),
            _ => Err(format!("Unknown capability: {}", s)),
        }
    }
}

/// A manifest of capabilities granted to a sandboxed execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityManifest {
    pub id: String,
    pub capabilities: HashSet<Capability>,
    pub read_paths: Vec<String>,
    pub write_paths: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub timeout_secs: u64,
    pub max_memory_mb: u64,
}

impl CapabilityManifest {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            capabilities: HashSet::new(),
            read_paths: Vec::new(),
            write_paths: Vec::new(),
            allowed_hosts: Vec::new(),
            timeout_secs: 30,
            max_memory_mb: 512,
        }
    }

    pub fn full(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            capabilities: HashSet::from([
                Capability::Network,
                Capability::FilesystemRead,
                Capability::FilesystemWrite,
                Capability::Subprocess,
                Capability::Gpu,
            ]),
            // SECURITY: Restrict read paths to specific safe directories, not "/"
            read_paths: vec!["/usr".to_string(), "/lib".to_string(), "/tmp".to_string()],
            write_paths: vec!["/tmp".to_string()],
            // SECURITY: No wildcard hosts — must be explicitly set
            allowed_hosts: Vec::new(),
            timeout_secs: 300,
            max_memory_mb: 2048,
        }
    }

    pub fn read_only(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            capabilities: HashSet::from([Capability::FilesystemRead, Capability::Subprocess]),
            read_paths: vec!["/".to_string()],
            write_paths: Vec::new(),
            allowed_hosts: Vec::new(),
            timeout_secs: 60,
            max_memory_mb: 256,
        }
    }

    pub fn with_capability(mut self, cap: Capability) -> Self {
        self.capabilities.insert(cap);
        self
    }

    pub fn with_read_path(mut self, path: impl Into<String>) -> Self {
        self.read_paths.push(path.into());
        self
    }

    pub fn with_write_path(mut self, path: impl Into<String>) -> Self {
        self.write_paths.push(path.into());
        self
    }

    pub fn has_capability(&self, cap: &Capability) -> bool {
        self.capabilities.contains(cap)
    }

    pub fn to_token(&self) -> SandboxResult<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_token(token: &str) -> SandboxResult<Self> {
        Ok(serde_json::from_str(token)?)
    }

    pub fn sign(&self, secret_key: &[u8]) -> SandboxResult<SignedToken> {
        let manifest_json = serde_json::to_string(self)?;

        // SECURITY: Use blake3 keyed-hash (MAC) instead of plain hash.
        // This prevents token forging — only the holder of the secret key can sign.
        let key = blake3::derive_key("pincherOS/sandbox-token/v1", secret_key);
        let mut hasher = blake3::Hasher::new_keyed(&key);
        hasher.update(manifest_json.as_bytes());
        let mac = hasher.finalize();

        Ok(SignedToken {
            manifest: manifest_json,
            signature: format!("blake3-mac:{}", mac.to_hex()),
            algorithm: "blake3-keyed-mac".to_string(),
        })
    }

    pub fn verify(token: &SignedToken, secret_key: &[u8]) -> SandboxResult<bool> {
        let key = blake3::derive_key("pincherOS/sandbox-token/v1", secret_key);
        let mut hasher = blake3::Hasher::new_keyed(&key);
        hasher.update(token.manifest.as_bytes());
        let expected = format!("blake3-mac:{}", hasher.finalize().to_hex());
        Ok(token.signature == expected)
    }
}

/// A signed capability token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedToken {
    pub manifest: String,
    pub signature: String,
    pub algorithm: String,
}

/// Sandbox configuration built from a capability manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxConfig {
    pub bwrap_args: Vec<String>,
    pub landlock_rules: Vec<LandlockRule>,
    pub use_bwrap: bool,
    pub use_landlock: bool,
    pub env_vars: Vec<(String, String)>,
    pub timeout_secs: u64,
}

/// A landlock filesystem access rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandlockRule {
    pub path: String,
    pub access: String,
}

impl SandboxConfig {
    /// Does this configuration actually contain anything?
    ///
    /// This is the queryable form of the property the `!use_bwrap` branch used to
    /// describe incorrectly. It exists so callers -- and tests -- can ask, rather than
    /// scrape a log line to find out whether the process is contained.
    pub fn is_contained(&self) -> bool {
        self.use_bwrap || self.use_landlock
    }

    /// The mechanism this config will actually use, or `None` if it will use none.
    pub fn active_mechanism(&self) -> Option<&'static str> {
        if self.use_bwrap {
            Some("bwrap")
        } else if self.use_landlock {
            Some("landlock")
        } else {
            None
        }
    }
}

/// Build sandbox configuration from a capability manifest.
#[instrument(skip(manifest))]
pub fn build_sandbox(manifest: &CapabilityManifest) -> SandboxResult<SandboxConfig> {
    info!(manifest_id = %manifest.id, "Building sandbox configuration");

    let mut bwrap_args = vec![
        "bwrap".to_string(),
        "--ro-bind".to_string(),
        "/usr".to_string(),
        "/usr".to_string(),
        "--ro-bind".to_string(),
        "/lib".to_string(),
        "/lib".to_string(),
        "--ro-bind-try".to_string(),
        "/lib64".to_string(),
        "/lib64".to_string(),
        "--ro-bind".to_string(),
        "/bin".to_string(),
        "/bin".to_string(),
        "--ro-bind-try".to_string(),
        "/sbin".to_string(),
        "/sbin".to_string(),
        "--dev".to_string(),
        "/dev".to_string(),
        "--proc".to_string(),
        "/proc".to_string(),
        "--tmpfs".to_string(),
        "/tmp".to_string(),
    ];

    for path in &manifest.read_paths {
        if Path::new(path).exists() {
            // bwrap takes a relative destination from the new root, so binding
            // "." would hide everything mounted above, `sh` included.
            let path = if Path::new(path).is_relative() {
                match Path::new(path).canonicalize() {
                    Ok(full) => full.to_string_lossy().into_owned(),
                    Err(_) => continue,
                }
            } else {
                path.clone()
            };
            bwrap_args.extend_from_slice(&["--ro-bind".to_string(), path.clone(), path]);
        }
    }

    for path in &manifest.write_paths {
        if Path::new(path).exists() {
            bwrap_args.extend_from_slice(&["--bind".to_string(), path.clone(), path.clone()]);
        } else {
            bwrap_args.extend_from_slice(&["--bind-try".to_string(), path.clone(), path.clone()]);
        }
    }

    bwrap_args.extend_from_slice(&["--unshare-all".to_string(), "--die-with-parent".to_string()]);
    // Must follow --unshare-all, which would otherwise take the network away again.
    if manifest.has_capability(&Capability::Network) {
        bwrap_args.push("--share-net".to_string());
    }
    // The command must not see the caller's environment (tokens, keys).
    bwrap_args.push("--clearenv".to_string());

    let mut landlock_rules = Vec::new();

    for path in &manifest.read_paths {
        landlock_rules.push(LandlockRule {
            path: path.clone(),
            access: "read".to_string(),
        });
    }

    for path in &manifest.write_paths {
        landlock_rules.push(LandlockRule {
            path: path.clone(),
            access: "readwrite".to_string(),
        });
    }

    let use_bwrap = which_bwrap().is_some();
    // Landlock is not implemented: it never counts as a sandbox.
    let use_landlock = false;
    if !use_bwrap {
        warn!("bwrap not found: this SandboxConfig has no active mechanism");
    }

    let config = SandboxConfig {
        bwrap_args,
        landlock_rules,
        use_bwrap,
        use_landlock,
        env_vars: vec![
            ("PATH".to_string(), "/usr/bin:/bin".to_string()),
            ("HOME".to_string(), "/tmp".to_string()),
        ],
        timeout_secs: manifest.timeout_secs,
    };

    info!(
        use_bwrap = config.use_bwrap,
        use_landlock = config.use_landlock,
        "Sandbox configuration built"
    );

    Ok(config)
}

/// Execute a command in a sandboxed environment.
#[instrument(skip(config))]
pub fn execute_sandboxed(
    cmd: &str,
    config: &SandboxConfig,
) -> SandboxResult<std::process::ExitStatus> {
    info!(cmd = cmd, "Executing sandboxed command");

    if config.use_bwrap {
        execute_with_bwrap(cmd, config)
    } else {
        execute_with_landlock(cmd, config)
    }
}

fn bwrap_command(cmd: &str, config: &SandboxConfig) -> SandboxResult<Command> {
    let bwrap_path = which_bwrap()
        .ok_or_else(|| SandboxError::BwrapNotFound("bwrap binary not found in PATH".to_string()))?;
    let mut command = Command::new(bwrap_path);
    command.args(config.bwrap_args.iter().skip(1));
    for (key, value) in &config.env_vars {
        command.args(["--setenv", key, value]);
    }
    command.args(["--", "sh", "-c", cmd]);
    Ok(command)
}

fn execute_with_bwrap(
    cmd: &str,
    config: &SandboxConfig,
) -> SandboxResult<std::process::ExitStatus> {
    let status = bwrap_command(cmd, config)?
        .status()
        .map_err(|e| SandboxError::Execution(format!("Failed to execute bwrap: {}", e)))?;
    info!(exit_code = status.code(), "Sandboxed command completed");
    Ok(status)
}

/// Run `cmd` under bwrap and return what it printed. Output is capped at
/// [`OUTPUT_LIMIT`] bytes per stream and the command is killed after
/// `config.timeout_secs`. Without bwrap this is an error and nothing runs.
pub fn execute_sandboxed_output(cmd: &str, config: &SandboxConfig) -> SandboxResult<BoundedOutput> {
    Ok(run_bounded(
        bwrap_command(cmd, config)?,
        Duration::from_secs(config.timeout_secs),
    )?)
}

/// Most bytes kept from each output stream of a command.
pub const OUTPUT_LIMIT: usize = 64 * 1024;

/// What a command printed, cut off at [`OUTPUT_LIMIT`] bytes per stream.
#[derive(Debug)]
pub struct BoundedOutput {
    pub status: std::process::ExitStatus,
    pub stdout: String,
    pub stderr: String,
}

fn capture(mut from: impl Read + Send + 'static) -> mpsc::Receiver<String> {
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        let mut kept = Vec::new();
        let mut cut = false;
        let mut chunk = [0u8; 8192];
        while let Ok(n @ 1..) = from.read(&mut chunk) {
            let room = n.min(OUTPUT_LIMIT - kept.len());
            kept.extend_from_slice(&chunk[..room]);
            cut |= room < n;
        }
        let mut text = String::from_utf8_lossy(&kept).into_owned();
        if cut {
            text.push_str("\n[output truncated]");
        }
        let _ = send.send(text);
    });
    receive
}

/// Run a command with a time limit and bounded output.
pub(crate) fn run_bounded(
    mut command: Command,
    timeout: Duration,
) -> std::io::Result<BoundedOutput> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = child.stdout.take().map(capture);
    let stderr = child.stderr.take().map(capture);
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("command did not finish within {} s", timeout.as_secs()),
            ));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    // A background child may keep a pipe open; do not wait for it for ever.
    let collect = |pipe: Option<mpsc::Receiver<String>>| {
        pipe.and_then(|p| p.recv_timeout(Duration::from_secs(1)).ok())
            .unwrap_or_else(|| "[output not collected]".to_string())
    };
    Ok(BoundedOutput {
        status,
        stdout: collect(stdout),
        stderr: collect(stderr),
    })
}

fn execute_with_landlock(
    _cmd: &str,
    _config: &SandboxConfig,
) -> SandboxResult<std::process::ExitStatus> {
    Err(SandboxError::Execution(
        "No sandboxing mechanism available (bwrap not found). Refusing to execute.".into(),
    ))
}

fn which_bwrap() -> Option<PathBuf> {
    let paths = std::env::var("PATH").ok()?;
    for dir in paths.split(':') {
        let bwrap = PathBuf::from(dir).join("bwrap");
        if bwrap.exists() {
            return Some(bwrap);
        }
    }
    None
}

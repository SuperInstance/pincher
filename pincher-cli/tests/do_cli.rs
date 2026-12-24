//! `do` runs a reflex only when it was asked for in its own words.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A scratch directory that is removed when the test ends.
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pincher-do-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
    fn db(&self) -> PathBuf {
        self.0.join("reflexes.db")
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn pincher(db: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pincher"))
        .arg("--db")
        .arg(db)
        .args(args)
        .output()
        .unwrap()
}

fn teach(db: &Path, pattern: &str, action: &str) {
    let o = pincher(db, &["teach", "--pattern", pattern, "--action", action]);
    assert!(o.status.success());
}

/// The action is SQL, so whether it ran shows without any sandbox: it deletes
/// the built-in reflexes' action log, and `do` reports the rows affected.
const ACTION: &str = "DELETE FROM action_log";

#[test]
fn a_merely_similar_request_is_not_run() {
    for (i, (taught, asked)) in [
        ("start the server", "stop the server"),
        ("turn the lights on", "do not turn the lights on"),
        ("send the report to alice", "send the report to bob"),
        ("copy from backup to live", "copy from live to backup"),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = Dir::new(&format!("similar-{i}"));
        teach(&dir.db(), taught, ACTION);
        let o = pincher(&dir.db(), &["do", asked]);
        let out = String::from_utf8_lossy(&o.stdout);
        assert_eq!(o.status.code(), Some(6), "{asked:?}: {out}");
        assert!(out.contains("NOT RUN"), "{out}");
        assert!(out.contains(taught), "it names what it would run: {out}");
        assert!(!out.contains("row(s) affected"), "it ran: {out}");
    }
}

#[test]
fn the_taught_words_are_run() {
    let dir = Dir::new("exact");
    teach(&dir.db(), "start the server", ACTION);
    let o = pincher(&dir.db(), &["do", "start the server"]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{out}");
    assert!(out.contains("row(s) affected"), "{out}");
}

#[test]
fn a_failed_command_is_reported_as_failed() {
    let dir = Dir::new("fails");
    teach(&dir.db(), "do the failing thing", "$ false");
    let o = pincher(&dir.db(), &["do", "do the failing thing"]);
    assert_eq!(o.status.code(), Some(1));
}

#[test]
fn a_shell_action_really_runs() {
    let dir = Dir::new("shell");
    teach(&dir.db(), "say the word", "$ printf %s%s abc def");
    let o = pincher(&dir.db(), &["do", "say the word"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stdout).contains("abcdef"));
}

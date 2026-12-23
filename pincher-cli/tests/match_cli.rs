//! `teach` and `match` as another program would use them.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A database path that is removed when the test ends.
struct Db(PathBuf);
impl Db {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pincher-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Db(dir)
    }
    fn path(&self) -> PathBuf {
        self.0.join("reflexes.db")
    }
}
impl Drop for Db {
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

fn json(o: &Output) -> serde_json::Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout must be JSON and nothing else ({e}): {}",
            String::from_utf8_lossy(&o.stdout)
        )
    })
}

#[test]
fn a_match_is_returned_and_never_run() {
    let db = Db::new("not-run");
    let marker = db.0.join("ran");
    let action = format!("$ touch {}", marker.display());
    let taught = pincher(
        &db.path(),
        &[
            "teach",
            "--pattern",
            "mark the spot",
            "--action",
            &action,
            "--json",
        ],
    );
    assert!(taught.status.success());
    let id = json(&taught)["reflex_id"].clone();

    let found = pincher(&db.path(), &["match", "--input", "mark the spot", "--json"]);
    assert!(found.status.success());
    let v = json(&found);
    assert_eq!(v["matched"], true);
    assert_eq!(v["match_type"], "exact");
    assert_eq!(v["reflex_id"], id);
    assert_eq!(v["action"], action.as_str());
    assert!(!marker.exists(), "match must not run the action");
}

#[test]
fn no_match_is_exit_code_5_and_names_no_action() {
    let db = Db::new("novel");
    pincher(
        &db.path(),
        &["teach", "--pattern", "mark the spot", "--action", "x"],
    );
    let o = pincher(
        &db.path(),
        &["match", "--input", "unrelated words entirely", "--json"],
    );
    assert_eq!(o.status.code(), Some(5));
    let v = json(&o);
    assert_eq!(v["matched"], false);
    assert!(v.get("action").is_none());
}

#[test]
fn the_threshold_decides_what_counts() {
    let db = Db::new("threshold");
    let teach = [
        "teach",
        "--pattern",
        "bring the intro lights in later",
        "--action",
        "x",
    ];
    pincher(&db.path(), &teach);
    let ask = |t: &str| {
        let input = "please bring intro lights in later";
        pincher(
            &db.path(),
            &["match", "--input", input, "--threshold", t, "--json"],
        )
    };
    assert_eq!(json(&ask("0.5"))["matched"], true);
    assert_eq!(json(&ask("0.0"))["matched"], true);
    assert_eq!(json(&ask("1.0"))["matched"], false);
    assert_eq!(
        ask("7").status.code(),
        Some(2),
        "out of range is a usage error"
    );
}

#[test]
fn teaching_an_intent_again_changes_what_it_does() {
    let db = Db::new("again");
    for action in ["first", "second"] {
        pincher(
            &db.path(),
            &["teach", "--pattern", "mark the spot", "--action", action],
        );
    }
    let v = json(&pincher(
        &db.path(),
        &["match", "--input", "mark the spot", "--json"],
    ));
    assert_eq!(v["action"], "second");
}

#[test]
fn half_a_reflex_is_a_usage_error_not_a_prompt() {
    let db = Db::new("half");
    let o = pincher(&db.path(), &["teach", "--pattern", "only this"]);
    assert_eq!(o.status.code(), Some(2));
}

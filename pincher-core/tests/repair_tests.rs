//! Regressions for faults found by reading and by proof programs.
use pincher_core::migration::{pack_nail, unpack_nail};
use pincher_core::reflex::engine::ReflexEngine;
use pincher_core::route::{label_propagation, modularity, spectral_clustering, TernaryGraph};
use pincher_core::security::veto::{ExecutionContext, VetoEngine};
use ternary_types::Ternary;

struct Dir(std::path::PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("pincher-repair-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn engine(dir: &std::path::Path) -> ReflexEngine {
    ReflexEngine::open(&dir.join("reflexes.db"), None).unwrap()
}

#[test]
fn builtin_takes_its_argument_from_the_input() {
    let dir = Dir::new();
    let file = dir.path().join("note.txt");
    std::fs::write(&file, "hello from the file").unwrap();
    let mut e = engine(dir.path());
    e.teach("file.read", "file.read {{path}}").unwrap();
    let out = e
        .do_command(&format!("file.read {}", file.display()))
        .unwrap();
    assert!(out.executed);
    assert_eq!(out.output, "hello from the file");
    assert!(e.do_command("file.read").is_err());
}

#[test]
fn file_write_stays_in_the_allowed_folders() {
    let dir = Dir::new();
    let mut e = engine(dir.path());
    e.teach("file.write", "file.write").unwrap();
    let ok = dir.path().join("out.txt");
    e.do_command(&format!("file.write {} some words", ok.display()))
        .unwrap();
    assert_eq!(std::fs::read_to_string(&ok).unwrap(), "some words");
    let up = "../".repeat(40);
    assert!(e.do_command(&format!("file.write ./{up}var/x y")).is_err());
}

#[test]
fn sql_returns_rows_and_reports_errors() {
    let dir = Dir::new();
    let mut e = engine(dir.path());
    e.teach("count reflexes", "SELECT count(*) FROM reflexes")
        .unwrap();
    let total = e.get_status().unwrap().reflex_count.to_string();
    assert_eq!(e.do_command("count reflexes").unwrap().output, total);
    e.teach("bad query", "SELECT * FROM no_such_table").unwrap();
    assert!(e.do_command("bad query").is_err());
}

fn two_cliques() -> TernaryGraph {
    let mut g = TernaryGraph::new(10, false);
    for base in [0, 5] {
        for i in 0..5 {
            for j in i + 1..5 {
                g.add_edge(base + i, base + j, Ternary::Positive);
            }
        }
    }
    for i in 0..5 {
        g.add_edge(i, 5 + i, Ternary::Positive);
    }
    g.add_edge(0, 6, Ternary::Positive);
    g
}

#[test]
fn spectral_clustering_separates_two_cliques() {
    let c = spectral_clustering(&two_cliques(), 2);
    for i in 0..5 {
        assert_eq!(c[i], c[0], "{c:?}");
        assert_eq!(c[5 + i], c[5], "{c:?}");
    }
    assert_ne!(c[0], c[5]);
}

/// Q = 1/2m * sum over i,j in one community of (A_ij - k_i k_j / 2m).
fn slow_modularity(a: &[Vec<f64>], c: &[usize]) -> f64 {
    let k: Vec<f64> = a.iter().map(|r| r.iter().sum()).collect();
    let m2: f64 = k.iter().sum();
    let mut q = 0.0;
    for i in 0..a.len() {
        for j in 0..a.len() {
            if c[i] == c[j] && m2 > 0.0 {
                q += a[i][j] - k[i] * k[j] / m2;
            }
        }
    }
    if m2 > 0.0 {
        q / m2
    } else {
        0.0
    }
}

#[test]
#[allow(clippy::needless_range_loop)]
fn modularity_matches_the_definition() {
    let mut seed = 7u64;
    let mut next = move |m: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) % m
    };
    for _ in 0..300 {
        let n = 1 + next(7) as usize;
        let mut g = TernaryGraph::new(n, false);
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i + 1..n {
                if next(2) == 1 {
                    g.add_edge(i, j, Ternary::Positive);
                    a[i][j] = 1.0;
                    a[j][i] = 1.0;
                }
            }
        }
        let c: Vec<usize> = (0..n).map(|_| next(3) as usize).collect();
        let (fast, slow) = (modularity(&g, &c), slow_modularity(&a, &c));
        assert!((fast - slow).abs() < 1e-9, "{fast} != {slow} {a:?} {c:?}");
    }
}

#[test]
fn unconnected_nodes_keep_their_own_label() {
    let g = TernaryGraph::new(3, false);
    assert_eq!(label_propagation(&g, 10), vec![0, 1, 2]);
}

#[test]
fn veto_matches_paths_not_substrings() {
    let v = VetoEngine::with_defaults();
    let denied = |a: &str| {
        v.check(a, &ExecutionContext::for_command(a))
            .unwrap()
            .is_denied()
    };
    for fine in [
        "ls ~/development",
        "ls x 2>/dev/null",
        "cat ./etcetera",
        "ls /home/u/proc-notes",
    ] {
        assert!(!denied(fine), "{fine}");
    }
    for bad in ["cat /etc/passwd", "ls /proc", "dd of=/dev/sda", "ls '/etc'"] {
        assert!(denied(bad), "{bad}");
    }
}

#[test]
fn pack_includes_writes_still_in_the_wal() {
    let dir = Dir::new();
    let mut e = engine(dir.path());
    e.teach("say hi", "echo hi").unwrap();
    let nail = dir.path().join("a.nail");
    pack_nail(&dir.path().join("reflexes.db"), &nail).unwrap();
    let out = dir.path().join("out");
    unpack_nail(&nail, &out).unwrap();
    let packed = engine(&out);
    assert_eq!(
        packed.get_status().unwrap().reflex_count,
        e.get_status().unwrap().reflex_count
    );
}

#[test]
fn spectral_clustering_recovers_cliques_for_many_wirings() {
    let mut seed = 3u64;
    let mut next = move |m: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) % m) as usize
    };
    for _ in 0..200 {
        let size = 5 + next(3);
        let mut g = TernaryGraph::new(2 * size, false);
        for base in [0, size] {
            for i in 0..size {
                for j in i + 1..size {
                    g.add_edge(base + i, base + j, Ternary::Positive);
                }
            }
        }
        for _ in 0..1 + next(3) {
            g.add_edge(
                next(size as u64),
                size + next(size as u64),
                Ternary::Positive,
            );
        }
        let c = spectral_clustering(&g, 2);
        assert!(
            (0..size).all(|i| c[i] == c[0] && c[size + i] == c[size]) && c[0] != c[size],
            "{c:?}"
        );
    }
}

#[test]
fn without_a_usable_sandbox_nothing_runs() {
    let dir = Dir::new();
    let mark = dir.path().join("ran");
    let mut e = engine(dir.path());
    e.teach("make a mark", &format!("$ touch {}", mark.display()))
        .unwrap();
    // In a working sandbox /tmp is private or read-only; without one the
    // command must not run at all. Either way the file must not appear.
    let _ = e.do_command("make a mark");
    assert!(!mark.exists());
}

#[test]
fn shell_output_is_returned_and_update_grub_is_not_sql() {
    let dir = Dir::new();
    let mut e = engine(dir.path());
    e.set_run_without_sandbox(true);
    e.teach("say hi", "echo hi there").unwrap();
    assert_eq!(e.do_command("say hi").unwrap().output.trim(), "hi there");
    e.teach("grub", "update-nothing-grub").unwrap();
    let error = e.do_command("grub").unwrap_err().to_string();
    assert!(!error.contains("SQL"), "{error}");
}

#[test]
fn planned_shows_the_action_without_running_it() {
    let dir = Dir::new();
    let mut e = engine(dir.path());
    e.teach("say hi", "echo hi").unwrap();
    assert_eq!(e.planned("say hi").unwrap().unwrap().action, "echo hi");
    assert_eq!(e.get_status().unwrap().action_log_count, 0);
}

#[test]
fn a_steady_half_full_machine_is_not_critical() {
    let mut c = pincher_core::resource::ResourceController::new();
    let mut state = c.observe(50.0, 10.0);
    for _ in 0..200 {
        state = c.observe(50.0, 10.0);
    }
    assert!(
        (c.smoothed_ram() - 50.0).abs() < 1e-9,
        "{}",
        c.smoothed_ram()
    );
    assert_eq!(format!("{state:?}"), "Normal");
}

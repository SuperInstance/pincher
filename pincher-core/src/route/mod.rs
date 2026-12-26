//! # Route Module
//!
//! Room routing and decision-making using ternary-valued edge weights.
//!
//! This module provides a [`RoomGraph`] type for modeling room-to-room
//! relationships as a ternary-weighted graph where edges carry one of
//! three weights via [`ternary_types::Ternary`]:
//!
//! | Variant          | Value | Meaning                              |
//! |------------------|-------|--------------------------------------|
//! | `Positive`       | `+1`  | Trusted connection, preferred route   |
//! | `Neutral`        | `0`   | No relationship, neutral              |
//! | `Negative`       | `−1`  | Adversarial/blocked path, avoid       |
//!
//! ## Example
//!
//! ```rust,ignore
//! use pincher_core::route::RoomGraph;
//!
//! let mut g = RoomGraph::new(3);
//! g.add_edge(0, 1, ternary_types::Ternary::Positive);
//! g.add_edge(1, 2, ternary_types::Ternary::Positive);
//!
//! let dist = g.distances_from(0);
//! assert_eq!(dist[0], Some(0.0));
//! assert_eq!(dist[2], Some(2.0));
//! ```

use std::collections::VecDeque;
use ternary_types::Ternary;

// ── Ternary-Weighted Graph ──────────────────────────────────────────

/// A simple ternary-weighted adjacency-list graph.
///
/// Edge weights are [`Ternary`] values (`−1`, `0`, `+1`). Supports
/// shortest-path queries via Bellman-Ford, community detection via label
/// propagation, and spectral clustering.
#[derive(Clone, Debug)]
pub struct TernaryGraph {
    n: usize,
    pub directed: bool,
    adj: Vec<Vec<(usize, Ternary)>>,
}

impl TernaryGraph {
    /// Create a new graph with `n` nodes.
    ///
    /// Set `directed = true` for one-way edges (recommended when
    /// using `Negative` edges to avoid automatic negative cycles).
    pub fn new(n: usize, directed: bool) -> Self {
        TernaryGraph {
            n,
            directed,
            adj: vec![vec![]; n],
        }
    }

    /// Add a ternary-weighted edge from `u` to `v`.
    ///
    /// In undirected mode, inserts the reverse edge automatically.
    pub fn add_edge(&mut self, u: usize, v: usize, w: Ternary) {
        self.adj[u].push((v, w));
        if !self.directed {
            self.adj[v].push((u, w));
        }
    }

    /// Return the numeric weight of the edge from `u` to `v`, if one exists.
    ///
    /// Only returns the *first* edge — use [`neighbors`] for all incident edges.
    pub fn edge_weight(&self, u: usize, v: usize) -> Option<f64> {
        self.adj[u]
            .iter()
            .find(|&&(n, _)| n == v)
            .map(|&(_, t)| i8::from(t) as f64)
    }

    /// Neighbors of node `u` with their edge weights.
    pub fn neighbors(&self, u: usize) -> &[(usize, Ternary)] {
        &self.adj[u]
    }

    /// Number of incident edges for node `u`.
    pub fn degree(&self, u: usize) -> usize {
        self.adj[u].len()
    }

    /// Total number of nodes.
    pub fn node_count(&self) -> usize {
        self.n
    }
}

// ── Graph Algorithms ────────────────────────────────────────────────

/// Shortest paths from `source` to all other nodes using Bellman-Ford.
///
/// Handles negative edge weights. Nodes reachable through a negative
/// cycle return `None`.
pub fn shortest_paths(g: &TernaryGraph, source: usize) -> Vec<Option<f64>> {
    let n = g.node_count();
    let mut dist = vec![f64::INFINITY; n];
    dist[source] = 0.0;

    // Relax all edges n-1 times
    for _ in 0..n - 1 {
        for u in 0..n {
            for &(v, w) in &g.adj[u] {
                let weight = i8::from(w) as f64;
                if dist[u] != f64::INFINITY && dist[u] + weight < dist[v] {
                    dist[v] = dist[u] + weight;
                }
            }
        }
    }

    // Check for negative cycles: if any edge can still be relaxed, mark
    // the node as unreachable (None).
    let mut in_neg_cycle = vec![false; n];
    for u in 0..n {
        for &(v, w) in &g.adj[u] {
            let weight = i8::from(w) as f64;
            if dist[u] != f64::INFINITY && dist[u] + weight < dist[v] {
                in_neg_cycle[v] = true;
            }
        }
    }

    // Propagate negative cycles using DFS/BFS
    // Bellman-Ford only guarantees detection by the first relaxation of a
    // negative-cycle node, so we propagate transitive closure.
    let mut q: VecDeque<usize> = (0..n).filter(|&i| in_neg_cycle[i]).collect();
    while let Some(u) = q.pop_front() {
        for &(v, _) in &g.adj[u] {
            if !in_neg_cycle[v] {
                in_neg_cycle[v] = true;
                q.push_back(v);
            }
        }
    }

    (0..n)
        .map(|i| {
            if in_neg_cycle[i] || dist[i] == f64::INFINITY {
                None
            } else {
                Some(dist[i])
            }
        })
        .collect()
}

/// All-pairs shortest paths via Floyd-Warshall.
pub fn all_pairs_shortest_paths(g: &TernaryGraph) -> Vec<Vec<Option<f64>>> {
    let n = g.node_count();
    // Adjacency matrix initialised to INF
    let mut dist = vec![vec![f64::INFINITY; n]; n];
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        dist[i][i] = 0.0;
        for &(j, w) in &g.adj[i] {
            let weight = i8::from(w) as f64;
            if weight < dist[i][j] {
                dist[i][j] = weight;
            }
        }
    }

    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if dist[i][k] != f64::INFINITY && dist[k][j] != f64::INFINITY {
                    let nd = dist[i][k] + dist[k][j];
                    if nd < dist[i][j] {
                        dist[i][j] = nd;
                    }
                }
            }
        }
    }

    // Convert — INF becomes None
    dist.iter()
        .map(|row| {
            row.iter()
                .map(|&d| {
                    if d == f64::INFINITY || d.is_nan() || d == f64::NEG_INFINITY {
                        None
                    } else {
                        Some(d)
                    }
                })
                .collect()
        })
        .collect()
}

/// Label propagation community detection (signed).
///
/// Positive edges attract (same community), negative edges repel (different
/// community). `max_iters` caps the number of iterations.
pub fn label_propagation(g: &TernaryGraph, max_iters: usize) -> Vec<usize> {
    let n = g.node_count();
    let mut labels: Vec<usize> = (0..n).collect();

    for _iter in 0..max_iters {
        let mut changed = false;

        for u in 0..n {
            let mut scores = std::collections::BTreeMap::new();
            for &(v, w) in &g.adj[u] {
                *scores.entry(labels[v]).or_insert(0i64) += i64::from(i8::from(w));
            }
            // A node moves only to a label its neighbours support.
            let best = scores.values().copied().max().unwrap_or(0);
            if best <= 0 || scores.get(&labels[u]) == Some(&best) {
                continue;
            }
            if let Some((&label, _)) = scores.iter().find(|(_, &s)| s == best) {
                labels[u] = label;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    labels
}

/// Connected components using only positive edges.
pub fn connected_components(g: &TernaryGraph) -> Vec<usize> {
    let n = g.node_count();
    let mut comp = vec![usize::MAX; n];
    let mut next_id = 0;

    for start in 0..n {
        if comp[start] != usize::MAX {
            continue;
        }

        // BFS on positive edges only
        let mut q = VecDeque::new();
        q.push_back(start);
        comp[start] = next_id;

        while let Some(u) = q.pop_front() {
            for &(v, w) in &g.adj[u] {
                if w == Ternary::Positive && comp[v] == usize::MAX {
                    comp[v] = next_id;
                    q.push_back(v);
                }
            }
        }

        next_id += 1;
    }

    comp
}

/// Spectral clustering using power iteration on the signed Laplacian.
///
/// Returns a vector of cluster assignments for `k` clusters via
/// `f64` k-means on the Laplacian eigenvector embedding.
#[allow(clippy::needless_range_loop)]
pub fn spectral_clustering(g: &TernaryGraph, k: usize) -> Vec<usize> {
    let n = g.node_count();
    if n == 0 || k == 0 {
        return vec![0; n];
    }
    if k >= n {
        return (0..n).collect();
    }

    // Ng-Jordan-Weiss: eigenvectors of the k smallest eigenvalues of the
    // normalized signed Laplacian, rows scaled to unit length, then k-means.
    let mut lap = normalized_laplacian(g);
    for i in 0..n {
        for j in 0..i {
            let mean = 0.5 * (lap[i][j] + lap[j][i]);
            lap[i][j] = mean;
            lap[j][i] = mean;
        }
    }
    let (values, vectors) = symmetric_eigen(lap);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    let embedding: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let row: Vec<f64> = order[..k].iter().map(|&e| vectors[i][e]).collect();
            let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            row.iter()
                .map(|x| if norm > 1e-12 { x / norm } else { 0.0 })
                .collect()
        })
        .collect();

    kmeans(&embedding, k, 100)
}

/// Jacobi rotations on a symmetric matrix: eigenvalues and, as columns,
/// eigenvectors.
#[allow(clippy::needless_range_loop)]
fn symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut off = 0.0;
        for i in 0..n {
            for j in 0..i {
                off += a[i][j] * a[i][j];
            }
        }
        if off < 1e-20 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-15 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut().chain(v.iter_mut()) {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for j in 0..n {
                    let (x, y) = (a[p][j], a[q][j]);
                    a[p][j] = c * x - s * y;
                    a[q][j] = s * x + c * y;
                }
            }
        }
    }
    ((0..n).map(|i| a[i][i]).collect(), v)
}

/// Simple k-means clustering.
fn kmeans(data: &[Vec<f64>], k: usize, max_iters: usize) -> Vec<usize> {
    let n = data.len();
    if n == 0 || k == 0 {
        return vec![0; n];
    }
    if k >= n {
        return (0..n).collect();
    }

    // Initialise centroids: use first k data points
    // Farthest-point start: the first point, then each time the point furthest
    // from every centroid chosen so far.
    let dist2 = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>();
    let mut centroids: Vec<Vec<f64>> = vec![data[0].clone()];
    while centroids.len() < k {
        let gap = |p: &[f64]| {
            centroids
                .iter()
                .map(|c| dist2(p, c))
                .fold(f64::INFINITY, f64::min)
        };
        let next = data
            .iter()
            .max_by(|a, b| gap(a).total_cmp(&gap(b)))
            .unwrap_or(&data[0])
            .clone();
        centroids.push(next);
    }
    let mut assignments = vec![usize::MAX; n];

    for _ in 0..max_iters {
        // Assign each point to nearest centroid
        let mut changed = false;
        for (i, point) in data.iter().enumerate() {
            let best = (0..k)
                .map(|c| {
                    let dist: f64 = point
                        .iter()
                        .zip(&centroids[c])
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    (c, dist)
                })
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((best_c, _)) = best {
                if assignments[i] != best_c {
                    assignments[i] = best_c;
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }

        // Recompute centroids
        let dim = data[0].len();
        let mut sums = vec![vec![0.0; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, point) in data.iter().enumerate() {
            let c = assignments[i];
            for (j, val) in point.iter().enumerate() {
                sums[c][j] += val;
            }
            counts[c] += 1;
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                for j in 0..dim {
                    centroids[c][j] = sums[c][j] * inv;
                }
            }
        }
    }

    assignments
}

// ── Matrix Construction ────────────────────────────────────────────

/// Signed Laplacian matrix (L = D - A).
pub fn laplacian(g: &TernaryGraph) -> Vec<Vec<f64>> {
    let n = g.node_count();
    let mut lap = vec![vec![0.0; n]; n];

    for (u, row) in lap.iter_mut().enumerate() {
        for &(v, w) in &g.adj[u] {
            let weight = i8::from(w) as f64;
            row[u] += weight.abs(); // degree = sum of |weight|
            row[v] -= weight; // −A_uv
        }
    }

    lap
}

/// Normalized signed Laplacian (D^(-1/2) * L * D^(-1/2)).
pub fn normalized_laplacian(g: &TernaryGraph) -> Vec<Vec<f64>> {
    let n = g.node_count();
    let lap = laplacian(g);
    let deg: Vec<f64> = g
        .adj
        .iter()
        .map(|edges| {
            edges
                .iter()
                .map(|&(_, w)| f64::from(i8::from(w).abs()))
                .sum()
        })
        .collect();

    let mut nl = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let di = if deg[i] > 1e-12 {
                1.0 / deg[i].sqrt()
            } else {
                1.0
            };
            let dj = if deg[j] > 1e-12 {
                1.0 / deg[j].sqrt()
            } else {
                1.0
            };
            // nl = D^(-1/2) * L * D^(-1/2)
            nl[i][j] = lap[i][j] * di * dj;
        }
    }
    nl
}

/// Adjacency matrix as f64 (Pos=1.0, Neg=-1.0, Zero=0.0).
pub fn adjacency_f64(g: &TernaryGraph) -> Vec<Vec<f64>> {
    let n = g.node_count();
    let mut adj = vec![vec![0.0; n]; n];
    for (u, row) in adj.iter_mut().enumerate() {
        for &(v, w) in &g.adj[u] {
            row[v] = i8::from(w) as f64;
        }
    }
    adj
}

/// Degree matrix (diagonal: sum of |weight| for each node).
pub fn degree_matrix(g: &TernaryGraph) -> Vec<Vec<f64>> {
    let n = g.node_count();
    let mut d = vec![vec![0.0; n]; n];
    for (u, row) in d.iter_mut().enumerate() {
        let sum_abs: f64 = g.adj[u]
            .iter()
            .map(|&(_, w)| i8::from(w).abs() as f64)
            .sum();
        row[u] = sum_abs;
    }
    d
}

/// Signed modularity of a partition (Gomez, Jensen and Arenas, 2009):
/// `Q = (W+ Q+ - W- Q-) / (W+ + W-)`, where `Q+` and `Q-` are the usual
/// Newman modularity of the positive and of the negative edges and `W` is
/// their total weight. It is 0 for a graph without edges and NaN if
/// `communities` does not name every node.
pub fn modularity(g: &TernaryGraph, communities: &[usize]) -> f64 {
    use std::collections::BTreeMap;
    if communities.len() != g.node_count() {
        return f64::NAN;
    }
    let mut weighted = 0.0;
    let mut total = 0.0;
    for sign in [1i8, -1] {
        let mut m2 = 0.0;
        let mut inside = 0.0;
        let mut out: BTreeMap<usize, f64> = BTreeMap::new();
        let mut into: BTreeMap<usize, f64> = BTreeMap::new();
        for (u, edges) in g.adj.iter().enumerate() {
            for &(v, w) in edges {
                if i8::from(w) != sign {
                    continue;
                }
                m2 += 1.0;
                *out.entry(communities[u]).or_default() += 1.0;
                *into.entry(communities[v]).or_default() += 1.0;
                if communities[u] == communities[v] {
                    inside += 1.0;
                }
            }
        }
        if m2 == 0.0 {
            continue;
        }
        let expected: f64 = out
            .iter()
            .map(|(c, k)| k * into.get(c).copied().unwrap_or(0.0))
            .sum::<f64>()
            / m2;
        // W * Q for this sign is `inside - expected`.
        weighted += f64::from(sign) * (inside - expected);
        total += m2;
    }
    if total == 0.0 {
        0.0
    } else {
        weighted / total
    }
}

// ── RoomGraph ───────────────────────────────────────────────────────

/// A named room routing graph built on a [`TernaryGraph`].
///
/// Each room is a node with a name and optional agent list. The edges carry
/// ternary weights for routing decisions.
#[derive(Clone, Debug)]
pub struct Room {
    pub id: usize,
    pub name: String,
    pub agents: Vec<String>,
}

/// The top-level routing graph for pincher.
///
/// Wraps a [`TernaryGraph`] with room metadata so routes can be queried by name or id.
#[derive(Clone, Debug)]
pub struct RoomGraph {
    pub graph: TernaryGraph,
    pub rooms: Vec<Room>,
}

impl RoomGraph {
    /// Create a new room graph from a set of rooms (undirected).
    pub fn new(rooms: Vec<Room>) -> Self {
        let n = rooms.len();
        RoomGraph {
            graph: TernaryGraph::new(n, false),
            rooms,
        }
    }

    /// Convert to directed mode (edges become one-way).
    pub fn into_directed(mut self) -> Self {
        self.graph.directed = true;
        self
    }

    /// Add a trusted (positive-weight) route.
    pub fn add_trusted_route(&mut self, a: usize, b: usize) {
        self.graph.add_edge(a, b, ternary_types::Ternary::Positive);
    }

    /// Add a blocked (negative-weight) route.
    pub fn add_blocked_route(&mut self, a: usize, b: usize) {
        self.graph.add_edge(a, b, ternary_types::Ternary::Negative);
    }

    /// Shortest paths from `source` using Bellman-Ford.
    pub fn distances_from(&self, source: usize) -> Vec<Option<f64>> {
        shortest_paths(&self.graph, source)
    }

    /// Route cost from `source` to `target`.
    pub fn route_cost(&self, source: usize, target: usize) -> Option<f64> {
        let dist = self.distances_from(source);
        dist.get(target).copied().flatten()
    }

    /// All-pairs shortest paths.
    pub fn all_distances(&self) -> Vec<Vec<Option<f64>>> {
        all_pairs_shortest_paths(&self.graph)
    }

    /// Detect communities via label propagation.
    pub fn detect_communities(&self, max_iters: usize) -> Vec<usize> {
        label_propagation(&self.graph, max_iters)
    }

    /// Cluster into `k` groups via spectral clustering.
    pub fn cluster_rooms(&self, k: usize) -> Vec<usize> {
        spectral_clustering(&self.graph, k)
    }

    /// Signed modularity of a community assignment.
    pub fn community_modularity(&self, communities: &[usize]) -> f64 {
        modularity(&self.graph, communities)
    }

    /// Connected components using only positive edges.
    pub fn trusted_components(&self) -> Vec<usize> {
        connected_components(&self.graph)
    }

    /// Degree of a room.
    pub fn degree(&self, room: usize) -> usize {
        self.graph.degree(room)
    }

    /// Signed Laplacian matrix.
    pub fn laplacian(&self) -> Vec<Vec<f64>> {
        laplacian(&self.graph)
    }

    /// Normalized Laplacian.
    pub fn normalized_laplacian(&self) -> Vec<Vec<f64>> {
        normalized_laplacian(&self.graph)
    }

    /// Adjacency matrix as f64.
    pub fn adjacency(&self) -> Vec<Vec<f64>> {
        adjacency_f64(&self.graph)
    }

    /// Degree matrix.
    pub fn degree_matrix(&self) -> Vec<Vec<f64>> {
        degree_matrix(&self.graph)
    }
}

/// Build a simple routing graph from room names.
pub fn build_routing_graph(room_names: &[&str]) -> RoomGraph {
    let rooms: Vec<Room> = room_names
        .iter()
        .enumerate()
        .map(|(i, name)| Room {
            id: i,
            name: name.to_string(),
            agents: Vec::new(),
        })
        .collect();
    RoomGraph::new(rooms)
}

// ── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shortest_paths_simple() {
        let mut g = TernaryGraph::new(4, false);
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(1, 2, Ternary::Positive);
        g.add_edge(2, 3, Ternary::Positive);

        let dist = shortest_paths(&g, 0);
        assert_eq!(dist[0], Some(0.0));
        assert_eq!(dist[1], Some(1.0));
        assert_eq!(dist[3], Some(3.0));
    }

    #[test]
    fn test_negative_edge_path() {
        let mut g = TernaryGraph::new(3, true);
        g.add_edge(0, 1, Ternary::Negative);
        g.add_edge(1, 2, Ternary::Positive);

        // 0 → 1: cost -1, 1 → 2: cost +1 => total 0
        let dist = shortest_paths(&g, 0);
        assert_eq!(dist[0], Some(0.0));
        assert_eq!(dist[1], Some(-1.0));
        assert_eq!(dist[2], Some(0.0));
    }

    #[test]
    fn test_negative_cycle_detection() {
        let mut g = TernaryGraph::new(2, false);
        g.add_edge(0, 1, Ternary::Negative);

        let dist = shortest_paths(&g, 0);
        assert_eq!(dist[1], None); // 0→1 = -1, 1→0 = -1, cycle = -2 → negative cycle
    }

    #[test]
    fn test_all_pairs_shortest_paths() {
        let mut g = TernaryGraph::new(3, false);
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(1, 2, Ternary::Positive);

        let apsp = all_pairs_shortest_paths(&g);
        assert_eq!(apsp[0][2], Some(2.0));
        assert_eq!(apsp[2][0], Some(2.0));
    }

    #[test]
    fn test_label_propagation_basic() {
        let mut g = TernaryGraph::new(4, false);
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(2, 3, Ternary::Positive);

        let labels = label_propagation(&g, 100);
        assert_eq!(labels[0], labels[1], "0 and 1 should be same community");
        assert_eq!(labels[2], labels[3], "2 and 3 should be same community");
    }

    #[test]
    fn test_connected_components() {
        let mut g = TernaryGraph::new(5, false);
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(2, 3, Ternary::Positive);
        // Node 4 is isolated

        let comp = connected_components(&g);
        assert_eq!(comp[0], comp[1]);
        assert_eq!(comp[2], comp[3]);
        assert_ne!(comp[0], comp[2]);
        assert_ne!(comp[0], comp[4]);
        assert_ne!(comp[2], comp[4]);
    }

    #[test]
    fn test_room_graph_integration() {
        let mut rg = build_routing_graph(&["lobby", "dev", "staging"]);
        rg.add_trusted_route(0, 1);
        rg.add_trusted_route(1, 2);

        let dist = rg.distances_from(0);
        assert_eq!(dist[0], Some(0.0));
        assert_eq!(dist[2], Some(2.0));

        let communities = rg.detect_communities(50);
        assert_eq!(communities.len(), 3);
    }

    #[test]
    fn test_room_graph_blocked_routes() {
        // In an undirected graph, a Neg edge creates a 2-cycle, so use
        // directed mode for one-way blocks.
        // Layout: a(0) → b(1) → c(2), a(0) → c(2) blocked, c(2) → a(0) allowed
        // Path a→b→c = +2, a→c = -1 (negative is shorter, so shortest is -1)
        // c→a = +1 (reverse is unblocked)
        let mut g = TernaryGraph::new(3, true);
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(1, 0, Ternary::Positive);
        g.add_edge(1, 2, Ternary::Positive);
        g.add_edge(2, 1, Ternary::Positive);
        g.add_edge(2, 0, Ternary::Positive);
        g.add_edge(0, 2, Ternary::Negative); // one-way: a → c is blocked

        let dist = shortest_paths(&g, 0);
        assert_eq!(dist[2], Some(-1.0)); // a→c direct = -1 (shorter than +2 via b)

        // From c: c→a = +1 (reverse is unblocked)
        let dist_rev = shortest_paths(&g, 2);
        assert_eq!(dist_rev[0], Some(1.0));
    }

    #[test]
    fn test_matrix_methods() {
        let mut g = TernaryGraph::new(2, false);
        g.add_edge(0, 1, Ternary::Positive);

        let adj = adjacency_f64(&g);
        assert_eq!(adj[0][1], 1.0);

        let deg = degree_matrix(&g);
        assert_eq!(deg[0][0], 1.0);

        let lap = laplacian(&g);
        assert_eq!(lap[0][0], 1.0);
        assert_eq!(lap[0][1], -1.0);
    }

    #[test]
    fn test_spectral_clustering_simple() {
        let mut g = TernaryGraph::new(4, false);
        // Two disconnected clusters
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(2, 3, Ternary::Positive);

        let clusters = spectral_clustering(&g, 2);
        assert_eq!(clusters.len(), 4);
        assert_eq!(clusters[0], clusters[1]);
        assert_eq!(clusters[2], clusters[3]);
    }

    #[test]
    fn test_modularity() {
        let mut g = TernaryGraph::new(4, false);
        g.add_edge(0, 1, Ternary::Positive);
        g.add_edge(2, 3, Ternary::Positive);

        let perfect = vec![0, 0, 1, 1];
        let q = modularity(&g, &perfect);
        assert!(
            q > 0.0,
            "Good partition should have positive modularity, got {q}"
        );
    }

    #[test]
    fn test_ternary_re_export_type() {
        // Verify we can dereference the ternary-types Ternary directly
        let t = ternary_types::Ternary::Positive;
        assert_eq!(i8::from(t), 1);
    }
}

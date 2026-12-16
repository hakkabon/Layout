//! Layer Ordering (Crossing Reduction)
//!
//! Implements the barycenter heuristic with alternating sweeps and
//! transpose cleanup to minimize edge crossings between adjacent layers.

use crate::types::{LayoutError, LayoutGraph, NodeId, RankId, RankSystem};

/// Upper bound on transpose sweeps per call to `order_layers`. Each full
/// sweep strictly decreases the crossing count when it makes any swap, so
/// the loop is guaranteed to terminate on its own — but on a large or
/// pathological graph that could still mean an unbounded number of O(N)
/// sweeps. This cap trades a small amount of layout quality on worst-case
/// inputs for a predictable upper bound on work done.
const MAX_TRANSPOSE_PASSES: usize = 100;

/// Upper bound on the total number of node visits spent in transpose cleanup
/// per sweep. Cycle-broken graphs with long edges can expand into millions of
/// dummy nodes (1864.dot does), where 100 full-graph passes per sweep would
/// dominate the entire layout. Small and medium graphs are unaffected; huge
/// graphs get fewer cleanup passes instead.
const MAX_TRANSPOSE_NODE_VISITS: usize = 32_000_000;

/// Orders nodes within each layer to minimize edge crossings.
///
/// Uses the barycenter heuristic with alternating downward and upward sweeps,
/// followed by a transpose pass to clean up remaining adjacent swaps.
///
/// # Preconditions
/// - Every edge must span exactly one rank (run `insert_dummy_nodes` first).
///
/// # Errors
/// Returns `LayoutError::DanglingEdge` if an edge references a node id
/// outside `graph.nodes`, `LayoutError::MissingRank` if `assign_ranks`
/// hasn't been run, or `LayoutError::InvalidRankSystem` if `ranks` disagrees
/// with the nodes' rank fields.
///
/// # Arguments
/// * `graph` - The layout graph with single-rank edges
/// * `ranks` - The rank system defining layers
/// * `sweeps` - Number of barycenter sweep iterations
pub fn order_layers(
    graph: &mut LayoutGraph,
    ranks: &mut RankSystem,
    sweeps: usize,
) -> Result<(), LayoutError> {
    crate::validate::validate_rank_system(graph, ranks)?;

    let n = graph.nodes.len();
    let mut up_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    let mut down_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];

    // Build adjacency lists for single-rank edges
    for edge in &graph.edges {
        let from_node = graph
            .nodes
            .get(edge.from)
            .ok_or(LayoutError::DanglingEdge {
                from: edge.from,
                to: edge.to,
            })?;
        let to_node = graph.nodes.get(edge.to).ok_or(LayoutError::DanglingEdge {
            from: edge.from,
            to: edge.to,
        })?;
        let rank_from = from_node.rank.ok_or(LayoutError::MissingRank(edge.from))? as isize;
        let rank_to = to_node.rank.ok_or(LayoutError::MissingRank(edge.to))? as isize;
        if rank_to - rank_from == 1 {
            down_neighbors[edge.from].push(edge.to);
            up_neighbors[edge.to].push(edge.from);
        } else if rank_from - rank_to == 1 {
            down_neighbors[edge.to].push(edge.from);
            up_neighbors[edge.from].push(edge.to);
        }
    }

    let layer_count = ranks.layers.len();

    // Barycenter sweeps are a heuristic: a later sweep can end up worse than
    // an earlier one. Keep the best crossing count seen and restore that
    // ordering at the end rather than unconditionally returning the last one.
    let mut best_layers = ranks.layers.clone();
    let mut best_crossings = count_total_crossings(graph, ranks);

    for sweep in 0..sweeps {
        if sweep % 2 == 0 {
            // Downward sweep: order layer i by its already-fixed neighbors in layer i-1
            for layer_idx in 1..layer_count {
                reorder_layer_by_barycenter(graph, ranks, layer_idx, &up_neighbors);
            }
        } else {
            // Upward sweep: mirror image, using layer i+1 as the anchor
            for layer_idx in (0..layer_count.saturating_sub(1)).rev() {
                reorder_layer_by_barycenter(graph, ranks, layer_idx, &down_neighbors);
            }
        }

        // Transpose pass to clean up adjacent swaps
        transpose_pass(graph, ranks, &up_neighbors, &down_neighbors);

        let crossings = count_total_crossings(graph, ranks);
        if crossings < best_crossings {
            best_crossings = crossings;
            best_layers.clone_from(&ranks.layers);
        }
    }

    if ranks.layers != best_layers {
        ranks.layers = best_layers;
    }
    // Ensure `LayoutNode::order` reflects the layer vectors even when no
    // sweep was run or the initial ordering was already the best one.
    sync_layer_orders(graph, ranks);

    Ok(())
}

fn sync_layer_orders(graph: &mut LayoutGraph, ranks: &RankSystem) {
    for layer in &ranks.layers {
        for (position, &node_id) in layer.iter().enumerate() {
            if let Some(node) = graph.nodes.get_mut(node_id) {
                node.order = Some(position);
            }
        }
    }
}

/// Orders a two-rank graph until crossings stop improving or `max_iterations`
/// full down/up iterations have run. The best deterministic ordering is kept.
pub fn order_bipartite_layers(
    graph: &mut LayoutGraph,
    ranks: &mut RankSystem,
    max_iterations: usize,
) -> Result<(), LayoutError> {
    if ranks.layers.len() != 2 {
        return Err(LayoutError::InvalidBipartiteRankCount(ranks.layers.len()));
    }
    crate::validate::validate_rank_system(graph, ranks)?;

    let mut best_layers = ranks.layers.clone();
    let mut best_crossings = count_total_crossings(graph, ranks);

    for _ in 0..max_iterations {
        order_layers(graph, ranks, 2)?;
        let crossings = count_total_crossings(graph, ranks);
        if crossings < best_crossings {
            best_crossings = crossings;
            best_layers = ranks.layers.clone();
        } else {
            break;
        }
    }

    ranks.layers = best_layers;
    sync_layer_orders(graph, ranks);
    Ok(())
}

fn reorder_layer_by_barycenter(
    graph: &mut LayoutGraph,
    ranks: &mut RankSystem,
    layer_idx: RankId,
    neighbors: &[Vec<NodeId>],
) {
    let layer = &ranks.layers[layer_idx];

    let mut scored: Vec<(NodeId, f32)> = layer
        .iter()
        .map(|&node_id| {
            let adj = &neighbors[node_id];
            let score = if adj.is_empty() {
                // No anchor in the adjacent layer: keep current position
                graph.nodes[node_id].order.unwrap_or(0) as f32
            } else {
                let sum: usize = adj
                    .iter()
                    .map(|&nb| graph.nodes[nb].order.unwrap_or(0))
                    .sum();
                sum as f32 / adj.len() as f32
            };
            (node_id, score)
        })
        .collect();

    // Stable sort so ties don't get shuffled non-deterministically
    scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let new_layer: Vec<NodeId> = scored.into_iter().map(|(id, _)| id).collect();
    for (pos, &node_id) in new_layer.iter().enumerate() {
        graph.nodes[node_id].order = Some(pos);
    }
    ranks.layers[layer_idx] = new_layer;
}

/// Repeatedly swaps adjacent node pairs within a layer whenever doing so
/// strictly reduces crossings toward both neighboring layers.
fn max_transpose_passes(node_count: usize) -> usize {
    (MAX_TRANSPOSE_NODE_VISITS / node_count.max(1)).clamp(1, MAX_TRANSPOSE_PASSES)
}

fn transpose_pass(
    graph: &mut LayoutGraph,
    ranks: &mut RankSystem,
    up_neighbors: &[Vec<NodeId>],
    down_neighbors: &[Vec<NodeId>],
) {
    let max_passes = max_transpose_passes(graph.nodes.len());
    let mut improved = true;
    let mut pass = 0;
    while improved && pass < max_passes {
        improved = false;
        pass += 1;
        for layer_idx in 0..ranks.layers.len() {
            let len = ranks.layers[layer_idx].len();
            for i in 0..len.saturating_sub(1) {
                let a = ranks.layers[layer_idx][i];
                let b = ranks.layers[layer_idx][i + 1];

                let before = local_crossings(graph, a, b, up_neighbors)
                    + local_crossings(graph, a, b, down_neighbors);
                let after = local_crossings(graph, b, a, up_neighbors)
                    + local_crossings(graph, b, a, down_neighbors);

                if after < before {
                    ranks.layers[layer_idx].swap(i, i + 1);
                    graph.nodes[a].order = Some(i + 1);
                    graph.nodes[b].order = Some(i);
                    improved = true;
                }
            }
        }
    }
}

/// Counts crossings between two adjacent nodes' edges toward a shared layer.
fn local_crossings(
    graph: &LayoutGraph,
    left: NodeId,
    right: NodeId,
    neighbors: &[Vec<NodeId>],
) -> usize {
    let mut crossings = 0;
    for &l_nb in &neighbors[left] {
        let l_order = graph.nodes[l_nb].order.unwrap_or(0);
        for &r_nb in &neighbors[right] {
            let r_order = graph.nodes[r_nb].order.unwrap_or(0);
            if l_order > r_order {
                crossings += 1;
            }
        }
    }
    crossings
}

/// Counts total crossings across all adjacent layer pairs.
/// Useful as a test oracle or debugging aid.
///
/// Edges whose endpoints have no rank, or that are missing from the supplied
/// layer lists, are ignored rather than panicking.
pub fn count_total_crossings(graph: &LayoutGraph, ranks: &RankSystem) -> usize {
    let node_count = graph.nodes.len();
    let mut positions = vec![usize::MAX; node_count];
    for layer in &ranks.layers {
        for (position, &node_id) in layer.iter().enumerate() {
            if let Some(slot) = positions.get_mut(node_id) {
                *slot = position;
            }
        }
    }

    let layer_pairs = ranks.layers.len().saturating_sub(1);
    let mut segments_by_pair: Vec<Vec<(usize, usize)>> =
        (0..layer_pairs).map(|_| Vec::new()).collect();

    // Bucket each adjacent-rank edge by the layer pair it spans, so the
    // (potentially large) edge list is scanned once instead of once per pair.
    for edge in &graph.edges {
        let Some(from_rank) = graph.nodes.get(edge.from).and_then(|node| node.rank) else {
            continue;
        };
        let Some(to_rank) = graph.nodes.get(edge.to).and_then(|node| node.rank) else {
            continue;
        };

        let (upper_id, lower_id, layer_idx) = if to_rank == from_rank + 1 {
            (edge.from, edge.to, from_rank)
        } else if from_rank == to_rank + 1 {
            (edge.to, edge.from, to_rank)
        } else {
            continue;
        };
        if layer_idx >= layer_pairs {
            continue;
        }

        let (Some(&upper_pos), Some(&lower_pos)) =
            (positions.get(upper_id), positions.get(lower_id))
        else {
            continue;
        };
        let upper_len = ranks.layers[layer_idx].len();
        let lower_len = ranks.layers[layer_idx + 1].len();
        if upper_pos >= upper_len || lower_pos >= lower_len {
            continue;
        }
        segments_by_pair[layer_idx].push((upper_pos, lower_pos));
    }

    let mut total = 0;
    for (layer_idx, segments) in segments_by_pair.iter_mut().enumerate() {
        total += count_segment_crossings(segments, ranks.layers[layer_idx + 1].len());
    }
    total
}

/// Counts inversions between upper and lower layer positions.
///
/// Segments that share an upper position cannot cross one another, so equal
/// upper positions are processed as a group and only compared against
/// strictly earlier groups. A Fenwick tree keeps this at O(S log L) instead of
/// the O(S²) pairwise scan used previously.
fn count_segment_crossings(segments: &mut [(usize, usize)], lower_len: usize) -> usize {
    if segments.len() < 2 || lower_len == 0 {
        return 0;
    }

    segments.sort_unstable_by_key(|&(upper, lower)| (upper, lower));

    let mut tree = vec![0usize; lower_len + 1];
    let mut crossings = 0;
    let mut seen = 0;
    let mut index = 0;

    while index < segments.len() {
        let upper = segments[index].0;
        let mut end = index + 1;
        while end < segments.len() && segments[end].0 == upper {
            end += 1;
        }

        for &(_, lower) in &segments[index..end] {
            crossings += seen - fenwick_prefix(&tree, lower + 1);
        }
        for &(_, lower) in &segments[index..end] {
            fenwick_add(&mut tree, lower);
            seen += 1;
        }

        index = end;
    }

    crossings
}

fn fenwick_add(tree: &mut [usize], index: usize) {
    let mut i = index + 1;
    while i < tree.len() {
        tree[i] += 1;
        i += i & i.wrapping_neg();
    }
}

fn fenwick_prefix(tree: &[usize], end: usize) -> usize {
    let mut i = end;
    let mut sum = 0;
    while i > 0 {
        sum += tree[i];
        i -= i & i.wrapping_neg();
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LayoutEdge, LayoutNode, NodeType};

    fn node(id: NodeId) -> LayoutNode {
        LayoutNode {
            id,
            node_type: NodeType::Normal,
            width: 20.0,
            height: 20.0,
            x: 0.0,
            y: 0.0,
            rank: None,
            order: None,
        }
    }

    #[test]
    fn barycenter_sweeps_reduce_crossings() {
        // Two ranks, deliberately crossed: 0-3, 1-2 wired as an X
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 3,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 1,
                    to: 2,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(0);
        graph.nodes[2].rank = Some(1);
        graph.nodes[3].rank = Some(1);

        let mut ranks = RankSystem {
            layers: vec![vec![0, 1], vec![2, 3]],
        };
        for layer in &ranks.layers {
            for (pos, &id) in layer.iter().enumerate() {
                graph.nodes[id].order = Some(pos);
            }
        }

        let before = count_total_crossings(&graph, &ranks);
        order_layers(&mut graph, &mut ranks, 4).unwrap();
        let after = count_total_crossings(&graph, &ranks);

        assert!(before >= 1, "test setup should start with a crossing");
        assert_eq!(after, 0, "transpose pass should fully untangle a simple X");
    }

    #[test]
    fn no_crossings_unchanged() {
        // Parallel edges with no crossings
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 2,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 1,
                    to: 3,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(0);
        graph.nodes[2].rank = Some(1);
        graph.nodes[3].rank = Some(1);

        let mut ranks = RankSystem {
            layers: vec![vec![0, 1], vec![2, 3]],
        };
        for layer in &ranks.layers {
            for (pos, &id) in layer.iter().enumerate() {
                graph.nodes[id].order = Some(pos);
            }
        }

        let before = count_total_crossings(&graph, &ranks);
        order_layers(&mut graph, &mut ranks, 4).unwrap();
        let after = count_total_crossings(&graph, &ranks);

        assert_eq!(before, 0);
        assert_eq!(after, 0);
    }

    #[test]
    fn single_node_per_layer_unchanged() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![LayoutEdge {
                from: 0,
                to: 1,
                reversed: false,
                label_size: None,
            }],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(1);

        let mut ranks = RankSystem {
            layers: vec![vec![0], vec![1]],
        };
        for layer in &ranks.layers {
            for (pos, &id) in layer.iter().enumerate() {
                graph.nodes[id].order = Some(pos);
            }
        }

        order_layers(&mut graph, &mut ranks, 4).unwrap();
        assert_eq!(count_total_crossings(&graph, &ranks), 0);
    }

    #[test]
    fn bipartite_ordering_converges_to_best_deterministic_order() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 3,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 1,
                    to: 2,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        for id in 0..2 {
            graph.nodes[id].rank = Some(0);
            graph.nodes[id].order = Some(id);
        }
        for id in 2..4 {
            graph.nodes[id].rank = Some(1);
            graph.nodes[id].order = Some(id - 2);
        }
        let mut ranks = RankSystem {
            layers: vec![vec![0, 1], vec![2, 3]],
        };

        order_bipartite_layers(&mut graph, &mut ranks, 8).unwrap();
        let first = ranks.layers.clone();
        assert_eq!(count_total_crossings(&graph, &ranks), 0);

        order_bipartite_layers(&mut graph, &mut ranks, 8).unwrap();
        assert_eq!(ranks.layers, first);
    }

    #[test]
    fn segment_crossing_count_matches_brute_force_with_shared_endpoints() {
        fn brute_force(segments: &[(usize, usize)]) -> usize {
            let mut total = 0;
            for i in 0..segments.len() {
                for j in (i + 1)..segments.len() {
                    let (u1, l1) = segments[i];
                    let (u2, l2) = segments[j];
                    if (u1 < u2 && l1 > l2) || (u1 > u2 && l1 < l2) {
                        total += 1;
                    }
                }
            }
            total
        }

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize % bound
        };

        for _ in 0..200 {
            let count = next(20);
            let mut segments: Vec<(usize, usize)> =
                (0..count).map(|_| (next(5), next(7))).collect();
            let expected = brute_force(&segments);
            let actual = count_segment_crossings(&mut segments, 7);
            assert_eq!(actual, expected, "segments: {segments:?}");
        }
    }

    #[test]
    fn transpose_pass_budget_scales_down_for_huge_graphs() {
        assert_eq!(max_transpose_passes(0), MAX_TRANSPOSE_PASSES);
        assert_eq!(max_transpose_passes(1_000), MAX_TRANSPOSE_PASSES);
        assert_eq!(
            max_transpose_passes(MAX_TRANSPOSE_NODE_VISITS),
            1,
            "a single pass already consumes the whole work budget"
        );
        assert_eq!(
            max_transpose_passes(MAX_TRANSPOSE_NODE_VISITS * 10),
            1,
            "huge graphs still need one pass"
        );
        assert_eq!(max_transpose_passes(MAX_TRANSPOSE_NODE_VISITS / 4), 4);
    }
}

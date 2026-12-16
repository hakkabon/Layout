//! Graph validation utilities.

use crate::types::{LayoutError, LayoutGraph, RankSystem};

/// Validates that the graph is in a consistent state.
///
/// Checks, in order:
/// 1. Every node's `id` matches its position in `graph.nodes` (the dense
///    index invariant every phase in this crate relies on).
/// 2. Every edge's `from`/`to` reference an existing node.
/// 3. No edge is a self-loop (`from == to`) — see
///    [`LayoutGraph::extract_self_loops`](crate::LayoutGraph::extract_self_loops).
///
/// This does *not* check for cycles; that's `break_cycles`'s job, and
/// `assign_ranks` reports `LayoutError::CyclicGraph` if one survives.
pub fn validate_graph(graph: &LayoutGraph) -> Result<(), LayoutError> {
    let n = graph.nodes.len();

    // Check all node IDs are valid, dense indices.
    for (i, node) in graph.nodes.iter().enumerate() {
        if node.id != i {
            return Err(LayoutError::InvalidNodeId {
                index: i,
                id: node.id,
            });
        }
    }

    // Check all edge endpoints exist.
    for edge in &graph.edges {
        if edge.from >= n || edge.to >= n {
            return Err(LayoutError::DanglingEdge {
                from: edge.from,
                to: edge.to,
            });
        }
    }

    // Check for self-loops.
    for edge in &graph.edges {
        if edge.from == edge.to {
            return Err(LayoutError::SelfLoop(edge.from));
        }
    }

    Ok(())
}

/// Validates that a [`RankSystem`] agrees with the graph's node ranks.
///
/// Every node must have a `rank`, every node must appear exactly once in
/// `ranks.layers[rank]`, and the id stored in a layer must not belong to any
/// other layer. Empty layers are allowed — they are produced by preferred or
/// pinned rank constraints that leave gaps.
///
/// This is mostly useful after `assign_ranks` (or after constructing a rank
/// system by hand) to surface an inconsistent phase input as a specific
/// [`LayoutError`] instead of producing partially placed nodes.
pub fn validate_rank_system(graph: &LayoutGraph, ranks: &RankSystem) -> Result<(), LayoutError> {
    let mut seen = vec![false; graph.nodes.len()];

    for (layer_rank, layer) in ranks.layers.iter().enumerate() {
        for &node_id in layer {
            let Some(node) = graph.nodes.get(node_id) else {
                return Err(LayoutError::InvalidRankSystem {
                    node: node_id,
                    node_rank: None,
                    layer_rank: Some(layer_rank),
                });
            };
            if seen[node_id] || node.rank != Some(layer_rank) {
                return Err(LayoutError::InvalidRankSystem {
                    node: node_id,
                    node_rank: node.rank,
                    layer_rank: Some(layer_rank),
                });
            }
            seen[node_id] = true;
        }
    }

    for (node_id, node) in graph.nodes.iter().enumerate() {
        let Some(rank) = node.rank else {
            return Err(LayoutError::MissingRank(node_id));
        };
        if !seen[node_id] {
            return Err(LayoutError::InvalidRankSystem {
                node: node_id,
                node_rank: Some(rank),
                layer_rank: None,
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LayoutEdge, LayoutNode, NodeType};

    fn node(id: usize) -> LayoutNode {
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
    fn valid_graph_passes_validation() {
        let graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![LayoutEdge {
                from: 0,
                to: 1,
                reversed: false,
                label_size: None,
            }],
        };
        assert!(validate_graph(&graph).is_ok());
    }

    #[test]
    fn invalid_edge_endpoint_fails_validation() {
        let graph = LayoutGraph {
            nodes: vec![node(0)],
            edges: vec![LayoutEdge {
                from: 0,
                to: 5,
                reversed: false,
                label_size: None,
            }],
        };
        assert!(validate_graph(&graph).is_err());
    }

    #[test]
    fn self_loop_fails_validation_with_specific_error() {
        let graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 1,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        match validate_graph(&graph) {
            Err(LayoutError::SelfLoop(id)) => assert_eq!(id, 1),
            other => panic!("expected LayoutError::SelfLoop(1), got {other:?}"),
        }
    }

    #[test]
    fn extract_self_loops_removes_them_and_leaves_graph_valid() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 1,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        let loops = graph.extract_self_loops();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].from, 1);
        assert!(validate_graph(&graph).is_ok());
    }

    #[test]
    fn rank_system_must_match_node_ranks_and_layer_membership() {
        let mut first = node(0);
        first.rank = Some(0);
        let mut second = node(1);
        second.rank = Some(1);
        let graph = LayoutGraph {
            nodes: vec![first, second],
            edges: vec![],
        };

        let valid = RankSystem {
            layers: vec![vec![0], vec![1]],
        };
        assert!(validate_rank_system(&graph, &valid).is_ok());

        let wrong_layer = RankSystem {
            layers: vec![vec![1], vec![0]],
        };
        assert!(matches!(
            validate_rank_system(&graph, &wrong_layer),
            Err(LayoutError::InvalidRankSystem { .. })
        ));

        let missing = RankSystem {
            layers: vec![vec![0]],
        };
        assert!(matches!(
            validate_rank_system(&graph, &missing),
            Err(LayoutError::InvalidRankSystem {
                layer_rank: None,
                ..
            })
        ));

        let duplicate = RankSystem {
            layers: vec![vec![0], vec![1, 1]],
        };
        assert!(matches!(
            validate_rank_system(&graph, &duplicate),
            Err(LayoutError::InvalidRankSystem { .. })
        ));
    }

    #[test]
    fn rank_system_requires_a_rank_for_every_node() {
        let graph = LayoutGraph {
            nodes: vec![node(0)],
            edges: vec![],
        };
        assert_eq!(
            validate_rank_system(&graph, &RankSystem::default()),
            Err(LayoutError::MissingRank(0))
        );
    }

    #[test]
    fn add_node_assigns_dense_ids() {
        let mut graph = LayoutGraph::default();
        let a = graph.add_node(node(999)); // id in the literal should be overwritten
        let b = graph.add_node(node(0));
        assert_eq!(a, 0);
        assert_eq!(b, 1);
        assert!(validate_graph(&graph).is_ok());
    }
}

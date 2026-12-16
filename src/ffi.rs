//! UniFFI bindings: a single batched entry point for Swift (or any other
//! UniFFI-supported language) to run the full layout pipeline in one call.
//!
//! Design notes:
//! - **One call, not five.** `layout()` runs cycle breaking through edge
//!   routing internally. Crossing the FFI boundary five times per layout
//!   (once per phase) would multiply marshaling overhead for no benefit —
//!   Swift never needs to inspect intermediate pipeline state.
//! - **Opaque `u64` node ids.** Internally this crate requires dense,
//!   zero-based `NodeId`s (see `LayoutGraph::add_node`). Callers' own node
//!   identities (SPPF/GSS/syntax-tree nodes) won't naturally be dense, so
//!   the FFI layer accepts an arbitrary `u64` per node and maps it to an
//!   internal id itself; positions and edge routes are reported back
//!   keyed on the caller's original ids.
//! - **Panics never cross the boundary.** A Rust panic unwinding into
//!   Swift is undefined behavior. Every path through `layout()` is wrapped
//!   in `catch_unwind` and converted into an `FfiLayoutError`.
//! - **Dummy nodes are not reported.** They're an internal routing detail;
//!   their positions are already folded into each route's waypoints.

use crate::{
    assign_coordinates, assign_ranks_constrained, break_cycles, insert_dummy_nodes,
    order_bipartite_layers, order_layers, route_edges, CoordAlgorithm, CoordConfig, EdgeChain,
    LayoutDirection, LayoutEdge, LayoutError, LayoutGraph, LayoutNode, NodeId, NodeType,
    RankConstraint, RoutingStyle,
};
use std::collections::{HashMap, HashSet};

const MAX_EXPLICIT_RANK: u32 = 1_000_000;
const DEFAULT_BIPARTITE_ITERATIONS: u32 = 8;
const MAX_BIPARTITE_ITERATIONS: u32 = 256;

/// Whether a rank hint is flexible guidance or an exact requirement.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum FfiRankConstraint {
    /// Preserve the hinted rank when possible, but move later if required.
    Preferred,
    /// Require the exact hinted rank and reject infeasible graphs.
    Pinned,
}

/// A single node, keyed by the caller's own opaque id (not necessarily
/// dense or zero-based — see the module docs for why).
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiNode {
    /// The caller's own id for this node. Echoed back in `FfiPosition`
    /// and every `FfiEdgeRoute`/`FfiEdge` that touches it.
    pub id: u64,
    /// Visual width, used by coordinate assignment's separation math.
    pub width: f32,
    /// Visual height, used by coordinate assignment's separation math.
    pub height: f32,
    /// Optional requested rank.
    pub rank_hint: Option<u32>,
    /// Interpretation of `rank_hint` when it is present.
    pub rank_constraint: FfiRankConstraint,
}

/// A single edge, referencing nodes by the caller's own opaque ids.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiEdge {
    /// Stable caller-assigned edge identity, echoed in `FfiEdgeRoute`.
    pub id: u64,
    /// Source node's caller-assigned id.
    pub from: u64,
    /// Target node's caller-assigned id.
    pub to: u64,
    /// Optional label width for obstacle-free label placement.
    pub label_width: Option<f32>,
    /// Optional label height for obstacle-free label placement.
    pub label_height: Option<f32>,
}

/// Mirrors [`CoordAlgorithm`] across the FFI boundary.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum FfiAlgorithm {
    /// Weighted median relaxation with compaction (simpler, O(N·passes)).
    MedianRelax,
    /// Brandes-Köpf alignment averaging (better quality, O(N)).
    BrandesKopf,
}

impl From<FfiAlgorithm> for CoordAlgorithm {
    fn from(a: FfiAlgorithm) -> Self {
        match a {
            FfiAlgorithm::MedianRelax => CoordAlgorithm::MedianRelax,
            FfiAlgorithm::BrandesKopf => CoordAlgorithm::BrandesKopf,
        }
    }
}

/// Mirrors [`RoutingStyle`] across the FFI boundary.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum FfiRoutingStyle {
    /// Straight line, 2 points only — ignores any dummy waypoints.
    Straight,
    /// Right-angle polyline through dummy midpoints.
    Orthogonal,
    /// Smooth cubic bezier through dummy waypoints.
    Bezier,
}

impl From<FfiRoutingStyle> for RoutingStyle {
    fn from(s: FfiRoutingStyle) -> Self {
        match s {
            FfiRoutingStyle::Straight => RoutingStyle::Straight,
            FfiRoutingStyle::Orthogonal => RoutingStyle::Orthogonal,
            FfiRoutingStyle::Bezier => RoutingStyle::Bezier,
        }
    }
}

/// Mirrors [`LayoutDirection`] across the FFI boundary.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum FfiDirection {
    /// Rank 0 at the top, increasing ranks flow downward.
    TopToBottom,
    /// Rank 0 at the left, increasing ranks flow rightward.
    LeftToRight,
}

impl From<FfiDirection> for LayoutDirection {
    fn from(d: FfiDirection) -> Self {
        match d {
            FfiDirection::TopToBottom => LayoutDirection::TopToBottom,
            FfiDirection::LeftToRight => LayoutDirection::LeftToRight,
        }
    }
}

/// Tuning knobs for one `layout()` call.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiConfig {
    /// Minimum gap between adjacent siblings' edges (not centers) within a
    /// layer.
    pub h_gap: f32,
    /// Minimum gap between adjacent ranks' edges (not centers).
    pub v_gap: f32,
    /// Number of median-relaxation passes; ignored when `algorithm` is
    /// `BrandesKopf`. Higher values straighten edges further at the cost
    /// of more compute.
    pub relax_passes: u32,
    /// Barycenter sweep count for crossing reduction. 4 is a reasonable
    /// default; raise it for a "final" layout, lower it while the user is
    /// interactively editing the graph.
    pub sweeps: u32,
    /// Which coordinate-assignment algorithm to use.
    pub algorithm: FfiAlgorithm,
    /// How to draw edges between their waypoints.
    pub routing: FfiRoutingStyle,
    /// Which way the graph flows.
    pub direction: FfiDirection,
}

/// A 2D point in the layout's own coordinate space (origin-centered — see
/// the `Swift-Layout` README for how a consumer maps this onto a canvas).
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct FfiPoint {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

/// An axis-aligned bounding box, accounting for each node's actual
/// width/height (not just its center) — see [`FfiLayoutResult::bounds`].
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct FfiRect {
    /// Minimum x across every node and route waypoint.
    pub min_x: f32,
    /// Minimum y across every node and route waypoint.
    pub min_y: f32,
    /// Maximum x across every node and route waypoint.
    pub max_x: f32,
    /// Maximum y across every node and route waypoint.
    pub max_y: f32,
    /// `max_x - min_x`.
    pub width: f32,
    /// `max_y - min_y`.
    pub height: f32,
}

/// Arrowhead geometry at an edge's target end: a tip point plus two wing
/// vertices, ready to fill as a triangle.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct FfiArrowhead {
    /// Tip point where the arrow touches the target node boundary.
    pub tip: FfiPoint,
    /// Tangent angle in radians (pointing in the direction of the edge flow).
    pub angle: f32,
    /// Left wing endpoint.
    pub left: FfiPoint,
    /// Right wing endpoint.
    pub right: FfiPoint,
}

/// One segment of a routed edge's path, as an explicit drawing primitive
/// (an alternative to walking `FfiEdgeRoute::waypoints` yourself and
/// guessing which style connects them).
#[derive(Debug, Clone, uniffi::Enum)]
pub enum FfiPathSegment {
    /// A straight line between two points.
    Line {
        /// Segment start point.
        start: FfiPoint,
        /// Segment end point.
        end: FfiPoint,
    },
    /// A cubic bezier curve between two points with two control points.
    CubicCurve {
        /// Curve start point.
        start: FfiPoint,
        /// First control point.
        control1: FfiPoint,
        /// Second control point.
        control2: FfiPoint,
        /// Curve end point.
        end: FfiPoint,
    },
}

/// A node's final assigned position, keyed by the caller's own id.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiPosition {
    /// The caller's own id for this node, as given in `FfiNode::id`.
    pub id: u64,
    /// Assigned x coordinate.
    pub x: f32,
    /// Assigned y coordinate.
    pub y: f32,
    /// Assigned, uncompressed rank number.
    pub rank: u32,
}

/// A single edge's final routed path, keyed by the caller's own ids.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiEdgeRoute {
    /// Stable caller-assigned identity from `FfiEdge::id`.
    pub id: u64,
    /// Source node's caller-assigned id, as given in `FfiEdge::from`.
    pub from: u64,
    /// Target node's caller-assigned id, as given in `FfiEdge::to`.
    pub to: u64,
    /// True if this edge was reversed for layout. Informational only:
    /// `waypoints`, `segments`, and `arrowhead` are already in the caller's
    /// original `from` → `to` orientation, with the arrowhead at `to`.
    pub reversed: bool,
    /// Whether this route represents a self-loop (`from == to`).
    pub is_self_loop: bool,
    /// Waypoints from source to target — see `EdgeRoute::waypoints` for
    /// how these are packed per `routing` style.
    pub waypoints: Vec<FfiPoint>,
    /// The same path as `waypoints`, decomposed into explicit line/curve
    /// segments — use this instead of `waypoints` if you'd rather not
    /// re-derive segment boundaries from the routing style yourself.
    pub segments: Vec<FfiPathSegment>,
    /// Precomputed arrowhead geometry (tip + wing vertices) at the target end.
    pub arrowhead: Option<FfiArrowhead>,
    /// Obstacle-free label center position, if the edge had label dimensions.
    pub label_position: Option<FfiPoint>,
}

/// Everything `layout()` returns for one graph.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FfiLayoutResult {
    /// Every input node's final position, keyed by the caller's own id.
    pub positions: Vec<FfiPosition>,
    /// Every input edge's final routed path, including self-loops.
    pub routes: Vec<FfiEdgeRoute>,
    /// Original self-loop records, retained as convenient metadata in
    /// addition to their routed entries in `routes`.
    pub self_loops: Vec<FfiEdge>,
    /// The graph's overall bounding box, accounting for each node's real
    /// width/height, every route waypoint, and every edge label's reserved
    /// rectangle.
    pub bounds: FfiRect,
}

/// Everything that can go wrong calling `layout()` — either the input
/// graph was invalid, or the engine panicked internally (a bug, not bad
/// input; see the variant docs).
#[derive(Debug, uniffi::Error)]
#[uniffi(flat_error)]
pub enum FfiLayoutError {
    /// The input graph itself was invalid: a duplicate/unknown node id, or
    /// (from `LayoutError`) a genuine cycle that survived cycle breaking.
    InvalidGraph(String),
    /// The layout engine panicked internally. This is always a bug in the
    /// engine, not bad input — please report it with the graph that
    /// triggered it.
    Internal(String),
}

impl std::fmt::Display for FfiLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FfiLayoutError::InvalidGraph(msg) => write!(f, "invalid graph: {msg}"),
            FfiLayoutError::Internal(msg) => write!(f, "internal layout engine error: {msg}"),
        }
    }
}

impl std::error::Error for FfiLayoutError {}

impl From<LayoutError> for FfiLayoutError {
    fn from(e: LayoutError) -> Self {
        FfiLayoutError::InvalidGraph(e.to_string())
    }
}

/// Runs the full layout pipeline (cycle breaking through edge routing) in
/// one call and returns final node positions and edge routes, keyed on the
/// caller's own `u64` node ids.
#[uniffi::export]
pub fn layout(
    nodes: Vec<FfiNode>,
    edges: Vec<FfiEdge>,
    config: FfiConfig,
) -> Result<FfiLayoutResult, FfiLayoutError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_pipeline(nodes, edges, &config, true, None)
    }))
    .unwrap_or_else(|_| {
        Err(FfiLayoutError::Internal(
            "layout engine panicked; this is a bug — please report it".to_string(),
        ))
    })
}

/// Lays out a validated bipartite graph with the first partition pinned to
/// rank 0 and the second pinned to rank 1. Cycle breaking is deliberately
/// bypassed; edges are normalized from the first partition to the second.
/// Set `directed` to preserve directed edge orientation instead.
/// `max_iterations == 0` selects the default cap of eight full iterations.
#[uniffi::export]
pub fn layout_bipartite(
    mut nodes: Vec<FfiNode>,
    mut edges: Vec<FfiEdge>,
    partition_u: Vec<u64>,
    partition_v: Vec<u64>,
    directed: bool,
    max_iterations: u32,
    config: FfiConfig,
) -> Result<FfiLayoutResult, FfiLayoutError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if max_iterations > MAX_BIPARTITE_ITERATIONS {
            return Err(FfiLayoutError::InvalidGraph(format!(
                "bipartite iteration cap exceeds the supported maximum {}",
                MAX_BIPARTITE_ITERATIONS
            )));
        }
        let node_ids: HashSet<u64> = nodes.iter().map(|node| node.id).collect();
        if node_ids.len() != nodes.len() {
            return Err(FfiLayoutError::InvalidGraph(
                "duplicate node id".to_string(),
            ));
        }
        let u_count = partition_u.len();
        let v_count = partition_v.len();
        let u: HashSet<u64> = partition_u.into_iter().collect();
        let v: HashSet<u64> = partition_v.into_iter().collect();
        if u.len() != u_count || v.len() != v_count {
            return Err(FfiLayoutError::InvalidGraph(
                "a node occurs more than once in a bipartite partition".to_string(),
            ));
        }
        if !u.is_disjoint(&v) {
            return Err(FfiLayoutError::InvalidGraph(
                "bipartite partitions overlap".to_string(),
            ));
        }
        let covered: HashSet<u64> = u.union(&v).copied().collect();
        if covered != node_ids {
            return Err(FfiLayoutError::InvalidGraph(
                "every node must occur exactly once in a bipartite partition".to_string(),
            ));
        }

        for node in &mut nodes {
            node.rank_hint = Some(if u.contains(&node.id) { 0 } else { 1 });
            node.rank_constraint = FfiRankConstraint::Pinned;
        }
        for edge in &mut edges {
            let from_u = u.contains(&edge.from);
            let to_u = u.contains(&edge.to);
            if from_u == to_u {
                return Err(FfiLayoutError::InvalidGraph(format!(
                    "edge {} connects nodes in the same bipartite partition",
                    edge.id
                )));
            }
            if !directed && !from_u {
                std::mem::swap(&mut edge.from, &mut edge.to);
            }
        }

        run_pipeline(
            nodes,
            edges,
            &config,
            false,
            Some(if max_iterations == 0 {
                DEFAULT_BIPARTITE_ITERATIONS as usize
            } else {
                max_iterations as usize
            }),
        )
    }))
    .unwrap_or_else(|_| {
        Err(FfiLayoutError::Internal(
            "layout engine panicked; this is a bug — please report it".to_string(),
        ))
    })
}

fn run_pipeline(
    nodes: Vec<FfiNode>,
    edges: Vec<FfiEdge>,
    config: &FfiConfig,
    break_graph_cycles: bool,
    bipartite_iterations: Option<usize>,
) -> Result<FfiLayoutResult, FfiLayoutError> {
    validate_ffi_inputs(&nodes, &edges, config)?;
    let mut id_map: HashMap<u64, NodeId> = HashMap::with_capacity(nodes.len());
    let mut external_ids: Vec<u64> = Vec::with_capacity(nodes.len());
    let mut constraints = Vec::with_capacity(nodes.len());
    let mut graph = LayoutGraph::default();

    for n in &nodes {
        if id_map.contains_key(&n.id) {
            return Err(FfiLayoutError::InvalidGraph(format!(
                "duplicate node id {}",
                n.id
            )));
        }
        let internal_id = graph.add_node(LayoutNode {
            width: n.width,
            height: n.height,
            ..Default::default()
        });
        id_map.insert(n.id, internal_id);
        external_ids.push(n.id);
        constraints.push(n.rank_hint.map(|rank| match n.rank_constraint {
            FfiRankConstraint::Preferred => RankConstraint::Preferred(rank as usize),
            FfiRankConstraint::Pinned => RankConstraint::Pinned(rank as usize),
        }));
    }

    let mut edge_ids = HashSet::with_capacity(edges.len());
    let mut normal_edge_ids = Vec::new();
    let mut raw_self_loops = Vec::new();
    for e in &edges {
        if !edge_ids.insert(e.id) {
            return Err(FfiLayoutError::InvalidGraph(format!(
                "duplicate edge id {}",
                e.id
            )));
        }
        let from = *id_map.get(&e.from).ok_or_else(|| {
            FfiLayoutError::InvalidGraph(format!("edge references unknown node id {}", e.from))
        })?;
        let to = *id_map.get(&e.to).ok_or_else(|| {
            FfiLayoutError::InvalidGraph(format!("edge references unknown node id {}", e.to))
        })?;
        let label_size = match (e.label_width, e.label_height) {
            (Some(w), Some(h)) => Some((w, h)),
            _ => None,
        };
        let layout_edge = LayoutEdge {
            from,
            to,
            reversed: false,
            label_size,
        };
        if from == to {
            raw_self_loops.push((layout_edge, e.id));
        } else {
            graph.edges.push(layout_edge);
            normal_edge_ids.push(e.id);
        }
    }

    let self_loops: Vec<FfiEdge> = raw_self_loops
        .iter()
        .map(|(e, id)| FfiEdge {
            id: *id,
            from: external_ids[e.from],
            to: external_ids[e.to],
            label_width: e.label_size.map(|(w, _)| w),
            label_height: e.label_size.map(|(_, h)| h),
        })
        .collect();

    if break_graph_cycles {
        let _reversed = break_cycles(&mut graph);
    }
    let mut ranks = if bipartite_iterations.is_some() {
        let mut ranks = crate::RankSystem {
            layers: vec![Vec::new(), Vec::new()],
        };
        for (node_id, constraint) in constraints.iter().enumerate() {
            let rank = match constraint {
                Some(RankConstraint::Pinned(0)) => 0,
                Some(RankConstraint::Pinned(1)) => 1,
                _ => {
                    return Err(FfiLayoutError::InvalidGraph(format!(
                        "node {} lacks a valid bipartite rank",
                        external_ids[node_id]
                    )))
                }
            };
            graph.nodes[node_id].rank = Some(rank);
            graph.nodes[node_id].order = Some(ranks.layers[rank].len());
            ranks.layers[rank].push(node_id);
        }
        ranks
    } else {
        assign_ranks_constrained(&mut graph, &constraints)?
    };
    let mut chains = insert_dummy_nodes(&mut graph, &mut ranks)?;
    let mut route_edge_ids = normal_edge_ids;

    // Add self-loops as explicit edge chains so route_edges generates routes for them
    for (loop_edge, edge_id) in raw_self_loops {
        chains.push(EdgeChain {
            source: loop_edge.from,
            target: loop_edge.to,
            reversed: false,
            is_self_loop: true,
            label_size: loop_edge.label_size,
            chain: vec![loop_edge.from],
        });
        route_edge_ids.push(edge_id);
    }

    if let Some(iterations) = bipartite_iterations {
        order_bipartite_layers(&mut graph, &mut ranks, iterations)?;
    } else {
        order_layers(&mut graph, &mut ranks, config.sweeps as usize)?;
    }

    let coord_config = CoordConfig {
        h_gap: config.h_gap,
        v_gap: config.v_gap,
        relax_passes: config.relax_passes as usize,
        algorithm: config.algorithm.into(),
        direction: config.direction.into(),
    };
    assign_coordinates(&mut graph, &ranks, &coord_config)?;
    let routes = route_edges(&graph, &chains, config.routing.into())?;
    if routes.len() != route_edge_ids.len() {
        return Err(FfiLayoutError::Internal(format!(
            "layout produced {} routes for {} input edges",
            routes.len(),
            route_edge_ids.len()
        )));
    }

    let positions: Vec<FfiPosition> = graph
        .nodes
        .iter()
        .filter(|n| n.node_type == NodeType::Normal)
        .map(|n| FfiPosition {
            id: external_ids[n.id],
            x: n.x,
            y: n.y,
            rank: n.rank.unwrap_or(0) as u32,
        })
        .collect();

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for n in graph
        .nodes
        .iter()
        .filter(|n| n.node_type == NodeType::Normal)
    {
        let half_w = n.width / 2.0;
        let half_h = n.height / 2.0;
        if n.x - half_w < min_x {
            min_x = n.x - half_w;
        }
        if n.x + half_w > max_x {
            max_x = n.x + half_w;
        }
        if n.y - half_h < min_y {
            min_y = n.y - half_h;
        }
        if n.y + half_h > max_y {
            max_y = n.y + half_h;
        }
    }

    // `routes` is produced from `chains` in order, so the label dimensions
    // travel alongside each route here. Include the whole reserved label
    // rectangle, not just its center: an off-edge label is often wider than
    // every node and would otherwise be clipped by placement.
    for (route, chain) in routes.iter().zip(&chains) {
        for &(x, y) in &route.waypoints {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        if let (Some((label_x, label_y)), Some((label_w, label_h))) =
            (route.label_pos, chain.label_size)
        {
            min_x = min_x.min(label_x - label_w / 2.0);
            max_x = max_x.max(label_x + label_w / 2.0);
            min_y = min_y.min(label_y - label_h / 2.0);
            max_y = max_y.max(label_y + label_h / 2.0);
        }
    }

    let bounds = if min_x.is_finite() && max_x.is_finite() {
        FfiRect {
            min_x,
            min_y,
            max_x,
            max_y,
            width: (max_x - min_x).max(0.0),
            height: (max_y - min_y).max(0.0),
        }
    } else {
        FfiRect {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
            width: 0.0,
            height: 0.0,
        }
    };

    let ffi_routes: Vec<FfiEdgeRoute> = routes
        .into_iter()
        .zip(route_edge_ids)
        .map(|(r, edge_id)| {
            let pts: Vec<FfiPoint> = r
                .waypoints
                .iter()
                .map(|&(x, y)| FfiPoint { x, y })
                .collect();

            let mut segments = Vec::new();
            match config.routing {
                FfiRoutingStyle::Bezier => {
                    if pts.len() >= 4 && (pts.len() - 1).is_multiple_of(3) {
                        let num_segments = (pts.len() - 1) / 3;
                        for s in 0..num_segments {
                            segments.push(FfiPathSegment::CubicCurve {
                                start: pts[3 * s],
                                control1: pts[3 * s + 1],
                                control2: pts[3 * s + 2],
                                end: pts[3 * s + 3],
                            });
                        }
                    } else if pts.len() == 2 {
                        segments.push(FfiPathSegment::Line {
                            start: pts[0],
                            end: pts[1],
                        });
                    } else {
                        for i in 0..pts.len().saturating_sub(1) {
                            segments.push(FfiPathSegment::Line {
                                start: pts[i],
                                end: pts[i + 1],
                            });
                        }
                    }
                }
                _ => {
                    for i in 0..pts.len().saturating_sub(1) {
                        segments.push(FfiPathSegment::Line {
                            start: pts[i],
                            end: pts[i + 1],
                        });
                    }
                }
            }

            let ffi_arrowhead = r.arrowhead.map(|ah| FfiArrowhead {
                tip: FfiPoint {
                    x: ah.tip_x,
                    y: ah.tip_y,
                },
                angle: ah.angle,
                left: FfiPoint {
                    x: ah.left_x,
                    y: ah.left_y,
                },
                right: FfiPoint {
                    x: ah.right_x,
                    y: ah.right_y,
                },
            });
            let ffi_label_pos = r.label_pos.map(|(x, y)| FfiPoint { x, y });

            FfiEdgeRoute {
                id: edge_id,
                from: external_ids[r.source],
                to: external_ids[r.target],
                reversed: r.reversed,
                is_self_loop: r.is_self_loop,
                waypoints: pts,
                segments,
                arrowhead: ffi_arrowhead,
                label_position: ffi_label_pos,
            }
        })
        .collect();

    Ok(FfiLayoutResult {
        positions,
        routes: ffi_routes,
        self_loops,
        bounds,
    })
}

fn validate_ffi_inputs(
    nodes: &[FfiNode],
    edges: &[FfiEdge],
    config: &FfiConfig,
) -> Result<(), FfiLayoutError> {
    if !config.h_gap.is_finite() || config.h_gap < 0.0 {
        return Err(FfiLayoutError::InvalidGraph(
            "horizontal gap must be finite and non-negative".to_string(),
        ));
    }
    if !config.v_gap.is_finite() || config.v_gap < 0.0 {
        return Err(FfiLayoutError::InvalidGraph(
            "vertical gap must be finite and non-negative".to_string(),
        ));
    }
    for node in nodes {
        if !node.width.is_finite()
            || node.width <= 0.0
            || !node.height.is_finite()
            || node.height <= 0.0
        {
            return Err(FfiLayoutError::InvalidGraph(format!(
                "node {} dimensions must be finite and positive",
                node.id
            )));
        }
        if node.rank_hint.is_some_and(|rank| rank > MAX_EXPLICIT_RANK) {
            return Err(FfiLayoutError::InvalidGraph(format!(
                "node {} rank exceeds the supported maximum {}",
                node.id, MAX_EXPLICIT_RANK
            )));
        }
    }
    for edge in edges {
        match (edge.label_width, edge.label_height) {
            (None, None) => {}
            (Some(width), Some(height))
                if width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0 => {}
            (Some(_), Some(_)) => {
                return Err(FfiLayoutError::InvalidGraph(format!(
                    "edge {} label dimensions must be finite and positive",
                    edge.id
                )))
            }
            _ => {
                return Err(FfiLayoutError::InvalidGraph(format!(
                    "edge {} must provide both label dimensions or neither",
                    edge.id
                )))
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: u64) -> FfiNode {
        FfiNode {
            id,
            width: 40.0,
            height: 20.0,
            rank_hint: None,
            rank_constraint: FfiRankConstraint::Preferred,
        }
    }

    fn edge(id: u64, from: u64, to: u64) -> FfiEdge {
        FfiEdge {
            id,
            from,
            to,
            label_height: None,
            label_width: None,
        }
    }

    fn config() -> FfiConfig {
        FfiConfig {
            h_gap: 20.0,
            v_gap: 40.0,
            relax_passes: 4,
            sweeps: 4,
            algorithm: FfiAlgorithm::BrandesKopf,
            routing: FfiRoutingStyle::Bezier,
            direction: FfiDirection::TopToBottom,
        }
    }

    #[test]
    fn ffi_layout_pipeline_produces_valid_result() {
        let nodes = vec![node(100), node(200), node(300)];
        let edges = vec![
            edge(10, 100, 200),
            edge(20, 200, 300),
            edge(30, 100, 100), // self loop
        ];
        let config = FfiConfig {
            h_gap: 20.0,
            v_gap: 40.0,
            relax_passes: 4,
            sweeps: 4,
            algorithm: FfiAlgorithm::BrandesKopf,
            routing: FfiRoutingStyle::Bezier,
            direction: FfiDirection::TopToBottom,
        };

        let result = layout(nodes, edges, config).unwrap();
        assert_eq!(result.positions.len(), 3);
        assert_eq!(result.self_loops.len(), 1);
        assert_eq!(result.self_loops[0].id, 30);
        assert_eq!(result.self_loops[0].from, 100);

        // Self-loop should be included in routes with is_self_loop = true
        let self_loop_route = result.routes.iter().find(|r| r.is_self_loop);
        assert!(self_loop_route.is_some());
        assert_eq!(self_loop_route.unwrap().id, 30);
        assert_eq!(self_loop_route.unwrap().from, 100);
        assert_eq!(self_loop_route.unwrap().to, 100);

        // Bounds should be non-zero
        assert!(result.bounds.width > 0.0);
        assert!(result.bounds.height > 0.0);

        // Segments should be generated for each route
        for r in &result.routes {
            assert!(!r.segments.is_empty());
        }
    }

    #[test]
    fn ffi_layout_left_to_right_direction() {
        let nodes = vec![node(1), node(2)];
        let edges = vec![edge(1, 1, 2)];
        let config = FfiConfig {
            h_gap: 20.0,
            v_gap: 40.0,
            relax_passes: 4,
            sweeps: 4,
            algorithm: FfiAlgorithm::MedianRelax,
            routing: FfiRoutingStyle::Bezier,
            direction: FfiDirection::LeftToRight,
        };

        let result = layout(nodes, edges, config).unwrap();
        let pos1 = result.positions.iter().find(|p| p.id == 1).unwrap();
        let pos2 = result.positions.iter().find(|p| p.id == 2).unwrap();

        // In LeftToRight, node 1 is to the left of node 2 (x1 < x2)
        assert!(pos1.x < pos2.x);
    }

    #[test]
    fn ffi_preserves_assigned_ranks_and_stable_parallel_edge_ids() {
        let mut nodes = vec![node(1), node(2)];
        nodes[1].rank_hint = Some(3);
        nodes[1].rank_constraint = FfiRankConstraint::Pinned;
        let edges = vec![edge(41, 1, 2), edge(42, 1, 2)];

        let result = layout(nodes, edges, config()).unwrap();

        assert_eq!(result.positions.iter().find(|p| p.id == 2).unwrap().rank, 3);
        let route_ids: HashSet<u64> = result.routes.iter().map(|route| route.id).collect();
        assert_eq!(route_ids, HashSet::from([41, 42]));
    }

    #[test]
    fn ffi_reversed_route_is_emitted_in_original_direction() {
        let cfg = FfiConfig {
            routing: FfiRoutingStyle::Straight,
            ..config()
        };
        let result = layout(
            vec![node(1), node(2)],
            vec![edge(10, 1, 2), edge(12, 2, 1)],
            cfg,
        )
        .unwrap();

        let forward = result.routes.iter().find(|route| route.id == 10).unwrap();
        let reversed = result.routes.iter().find(|route| route.id == 12).unwrap();
        assert_eq!((reversed.from, reversed.to), (2, 1));
        assert!(reversed.reversed);

        let top = result.positions.iter().find(|pos| pos.id == 1).unwrap();
        let bottom = result.positions.iter().find(|pos| pos.id == 2).unwrap();
        assert!(top.y < bottom.y);

        // The forward edge leaves node 1 at its bottom and enters node 2
        // at its top.
        assert_eq!(forward.waypoints.first().unwrap().y, top.y + 10.0);
        assert_eq!(forward.waypoints.last().unwrap().y, bottom.y - 10.0);

        // The reversed edge is emitted in its original 2 -> 1 direction:
        // it leaves node 2 at its top and enters node 1 at its bottom.
        assert_eq!(reversed.waypoints.first().unwrap().y, bottom.y - 10.0);
        assert_eq!(reversed.waypoints.last().unwrap().y, top.y + 10.0);

        let arrowhead = reversed.arrowhead.as_ref().unwrap();
        let last = reversed.waypoints.last().unwrap();
        assert_eq!((arrowhead.tip.x, arrowhead.tip.y), (last.x, last.y));
        assert_eq!(arrowhead.tip.y, top.y + 10.0);
        assert!(
            arrowhead.angle < 0.0,
            "2 -> 1 flows upward, arrow must point up"
        );
    }

    #[test]
    fn ffi_bounds_include_every_route_waypoint() {
        let result = layout(vec![node(1)], vec![edge(77, 1, 1)], config()).unwrap();

        let route = result.routes.iter().find(|route| route.id == 77).unwrap();
        for point in &route.waypoints {
            assert!(point.x >= result.bounds.min_x && point.x <= result.bounds.max_x);
            assert!(point.y >= result.bounds.min_y && point.y <= result.bounds.max_y);
        }
    }

    #[test]
    fn ffi_bounds_include_edge_label_rectangles() {
        let mut labeled = edge(77, 1, 2);
        labeled.label_width = Some(240.0);
        labeled.label_height = Some(40.0);
        let result = layout(
            vec![node(1), node(2)],
            vec![labeled],
            FfiConfig {
                routing: FfiRoutingStyle::Straight,
                ..config()
            },
        )
        .unwrap();

        let route = result.routes.iter().find(|route| route.id == 77).unwrap();
        let label = route.label_position.expect("labeled edge has a position");
        let (half_w, half_h) = (120.0, 20.0);

        assert!(result.bounds.min_x <= label.x - half_w + 1e-3);
        assert!(result.bounds.max_x >= label.x + half_w - 1e-3);
        assert!(result.bounds.min_y <= label.y - half_h + 1e-3);
        assert!(result.bounds.max_y >= label.y + half_h - 1e-3);

        // The label is wider than both nodes and sits beside the route, so
        // including it must visibly widen the reported box.
        let node_left = result
            .positions
            .iter()
            .map(|position| position.x - 20.0)
            .fold(f32::INFINITY, f32::min);
        let node_right = result
            .positions
            .iter()
            .map(|position| position.x + 20.0)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            result.bounds.min_x < node_left - 1.0 || result.bounds.max_x > node_right + 1.0,
            "label rectangle should extend bounds beyond the node extents"
        );
    }

    #[test]
    fn bipartite_layout_pins_ranks_and_normalizes_edge_direction() {
        let result = layout_bipartite(
            vec![node(10), node(20), node(30), node(40)],
            vec![edge(5, 30, 10), edge(6, 20, 40)],
            vec![10, 20],
            vec![30, 40],
            false,
            8,
            config(),
        )
        .unwrap();

        for position in &result.positions {
            let expected = if position.id == 10 || position.id == 20 {
                0
            } else {
                1
            };
            assert_eq!(position.rank, expected);
        }
        let normalized = result.routes.iter().find(|route| route.id == 5).unwrap();
        assert_eq!((normalized.from, normalized.to), (10, 30));
    }

    #[test]
    fn directed_bipartite_layout_preserves_edge_direction() {
        let result = layout_bipartite(
            vec![node(10), node(20)],
            vec![edge(5, 20, 10)],
            vec![10],
            vec![20],
            true,
            8,
            config(),
        )
        .unwrap();

        let route = result.routes.iter().find(|route| route.id == 5).unwrap();
        assert_eq!((route.from, route.to), (20, 10));
    }

    #[test]
    fn bipartite_layout_rejects_invalid_partitions_and_same_side_edges() {
        let overlap = layout_bipartite(
            vec![node(1), node(2)],
            vec![edge(1, 1, 2)],
            vec![1, 2],
            vec![2],
            false,
            8,
            config(),
        );
        assert!(matches!(overlap, Err(FfiLayoutError::InvalidGraph(_))));

        let same_side = layout_bipartite(
            vec![node(1), node(2), node(3)],
            vec![edge(9, 1, 2)],
            vec![1, 2],
            vec![3],
            false,
            8,
            config(),
        );
        assert!(matches!(same_side, Err(FfiLayoutError::InvalidGraph(_))));
    }

    #[test]
    fn bipartite_layout_accepts_empty_and_isolated_partitions() {
        let empty = layout_bipartite(vec![], vec![], vec![], vec![], false, 0, config()).unwrap();
        assert!(empty.positions.is_empty());
        assert!(empty.routes.is_empty());

        let isolated = layout_bipartite(
            vec![node(1), node(2)],
            vec![],
            vec![1],
            vec![2],
            false,
            0,
            config(),
        )
        .unwrap();
        assert_eq!(isolated.positions.len(), 2);
        assert_eq!(
            isolated.positions.iter().find(|p| p.id == 1).unwrap().rank,
            0
        );
        assert_eq!(
            isolated.positions.iter().find(|p| p.id == 2).unwrap().rank,
            1
        );
    }

    #[test]
    fn ffi_rejects_invalid_rank_and_partial_label_dimensions() {
        let mut invalid_rank = node(1);
        invalid_rank.rank_hint = Some(MAX_EXPLICIT_RANK + 1);
        assert!(matches!(
            layout(vec![invalid_rank], vec![], config()),
            Err(FfiLayoutError::InvalidGraph(_))
        ));

        let mut partial_label = edge(1, 1, 2);
        partial_label.label_width = Some(20.0);
        assert!(matches!(
            layout(vec![node(1), node(2)], vec![partial_label], config()),
            Err(FfiLayoutError::InvalidGraph(_))
        ));
    }
}

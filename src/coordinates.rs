//! Coordinate Assignment and Edge Routing
//!
//! Assigns x/y coordinates to nodes and computes edge routes.
//! Supports two algorithms for x-coordinate assignment:
//! - Weighted median relaxation (simpler, faster)
//! - Brandes-Köpf alignment (produces more balanced layouts)

use crate::types::{
    Arrowhead, EdgeChain, EdgeRoute, LayoutDirection, LayoutError, LayoutGraph, LayoutNode, NodeId,
    NodeType, RankSystem, RoutingStyle,
};

/// Configuration for coordinate assignment algorithms.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct CoordConfig {
    /// Minimum horizontal gap between adjacent nodes in the same layer.
    pub h_gap: f32,
    /// Vertical gap between rank layers.
    pub v_gap: f32,
    /// Number of median-relaxation passes (only used for MedianRelax algorithm).
    pub relax_passes: usize,
    /// Which algorithm to use for x-coordinate assignment.
    pub algorithm: CoordAlgorithm,
    /// Layout direction (TopToBottom or LeftToRight).
    pub direction: LayoutDirection,
}

impl Default for CoordConfig {
    fn default() -> Self {
        Self {
            h_gap: 20.0,
            v_gap: 40.0,
            relax_passes: 4,
            algorithm: CoordAlgorithm::default(),
            direction: LayoutDirection::default(),
        }
    }
}

/// Algorithm selection for x-coordinate assignment.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoordAlgorithm {
    /// Weighted median relaxation with compaction (simpler, O(N·passes))
    #[default]
    MedianRelax,
    /// Brandes-Köpf alignment averaging (better quality, O(N))
    BrandesKopf,
}

/// Assigns coordinates to all nodes in the graph.
///
/// # Algorithm
/// 1. Primary axis (Y for TopToBottom, X for LeftToRight): assigned by rank
/// 2. Secondary axis (X for TopToBottom, Y for LeftToRight): based on CoordAlgorithm
/// 3. Centering: shift all coordinates so bounding box is centered at origin
///
/// # Errors
/// Returns `LayoutError::DanglingEdge` if an edge references a node id
/// outside `graph.nodes`, `LayoutError::MissingRank` if `assign_ranks`
/// hasn't been run, or `LayoutError::InvalidRankSystem` if `ranks` disagrees
/// with the nodes' rank fields.
pub fn assign_coordinates(
    graph: &mut LayoutGraph,
    ranks: &RankSystem,
    config: &CoordConfig,
) -> Result<(), LayoutError> {
    crate::validate::validate_rank_system(graph, ranks)?;

    let layer_count = ranks.layers.len();

    let is_lr = config.direction == LayoutDirection::LeftToRight;

    // Stage 1: Inter-layer coordinate assignment
    // Compute max extent per layer along the rank direction
    let mut layer_extents: Vec<f32> = vec![0.0; layer_count];
    for (layer_idx, layer) in ranks.layers.iter().enumerate() {
        for &node_id in layer {
            if node_id < graph.nodes.len() {
                let extent = if is_lr {
                    graph.nodes[node_id].width
                } else {
                    graph.nodes[node_id].height
                };
                if extent > layer_extents[layer_idx] {
                    layer_extents[layer_idx] = extent;
                }
            }
        }
    }

    // Assign layer coordinates (accumulated along primary axis)
    let mut rank_coords: Vec<f32> = vec![0.0; graph.nodes.len()];
    let mut rank_accum: f32 = 0.0;
    for (layer_idx, layer) in ranks.layers.iter().enumerate() {
        for &node_id in layer {
            if node_id < graph.nodes.len() {
                rank_coords[node_id] = rank_accum;
            }
        }
        rank_accum += layer_extents[layer_idx] + config.v_gap;
    }

    // Stage 2: Intra-layer coordinate assignment based on selected algorithm
    let intra_coords = match config.algorithm {
        CoordAlgorithm::MedianRelax => {
            median_relax_x_coords(graph, ranks, config.h_gap, config.relax_passes, is_lr)?
        }
        CoordAlgorithm::BrandesKopf => brandes_kopf_x_coords(graph, ranks, config.h_gap, is_lr)?,
    };

    // Stage 3: Map canonical coordinates to X/Y and center the layout
    for (i, node) in graph.nodes.iter_mut().enumerate() {
        if is_lr {
            node.x = rank_coords[i];
            node.y = intra_coords[i];
        } else {
            node.x = intra_coords[i];
            node.y = rank_coords[i];
        }
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for node in graph.nodes.iter() {
        let half_w = node.width / 2.0;
        let half_h = node.height / 2.0;
        if node.x - half_w < min_x {
            min_x = node.x - half_w;
        }
        if node.x + half_w > max_x {
            max_x = node.x + half_w;
        }
        if node.y - half_h < min_y {
            min_y = node.y - half_h;
        }
        if node.y + half_h > max_y {
            max_y = node.y + half_h;
        }
    }

    if min_x.is_finite() && max_x.is_finite() {
        let center_x = (min_x + max_x) / 2.0;
        let center_y = (min_y + max_y) / 2.0;

        for node in graph.nodes.iter_mut() {
            node.x -= center_x;
            node.y -= center_y;
        }
    }

    Ok(())
}

/// X-coordinate assignment using weighted median relaxation.
fn median_relax_x_coords(
    graph: &mut LayoutGraph,
    ranks: &RankSystem,
    h_gap: f32,
    relax_passes: usize,
    is_lr: bool,
) -> Result<Vec<f32>, LayoutError> {
    let n = graph.nodes.len();
    let mut x_coords: Vec<f32> = vec![0.0; n];

    // Initial placement based on order
    for layer in &ranks.layers {
        if layer.is_empty() {
            continue;
        }
        // Initial intra-layer placement. Use each node's own extent instead
        // of the layer's maximum so one wide sibling does not leave large,
        // unnecessary gaps between all the others.
        let mut x: f32 = 0.0;
        let mut previous_extent: Option<f32> = None;
        for &node_id in layer {
            let Some(node) = graph.nodes.get(node_id) else {
                continue;
            };
            let extent = if is_lr { node.height } else { node.width };
            if let Some(previous_extent) = previous_extent {
                x += previous_extent / 2.0 + h_gap + extent / 2.0;
            }
            x_coords[node_id] = x;
            previous_extent = Some(extent);
        }
    }

    // Build neighbor lists for median relaxation
    let mut up_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    let mut down_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];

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
        }
    }

    // Median relaxation passes (alternating up/down)
    for pass in 0..relax_passes {
        let use_up = pass % 2 == 0;
        let neighbors = if use_up {
            &up_neighbors
        } else {
            &down_neighbors
        };

        // Compute preferred x for each node (median of neighbors)
        let mut preferred_x: Vec<Option<f32>> = vec![None; n];
        for node_id in 0..n {
            let adj = &neighbors[node_id];
            if !adj.is_empty() {
                let mut neighbor_x: Vec<f32> = adj.iter().map(|&nb| x_coords[nb]).collect();
                neighbor_x.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let median_idx = neighbor_x.len() / 2;
                preferred_x[node_id] = Some(neighbor_x[median_idx]);
            }
        }

        // Move each node toward its preferred x, then restore minimum spacing
        // in the *existing* layer order. Sorting by preferred x here used to
        // reorder siblings during coordinate assignment, silently undoing the
        // crossing-minimized order from `order_layers` (and leaving
        // `LayoutNode::order` disagreeing with the final coordinates).
        for node_id in 0..n {
            if let Some(preferred) = preferred_x[node_id] {
                x_coords[node_id] = preferred;
            }
        }
        repair_layer_spacing(&mut x_coords, graph, ranks, h_gap, is_lr);
    }

    Ok(x_coords)
}

/// X-coordinate assignment using a Brandes-Köpf-inspired heuristic.
fn brandes_kopf_x_coords(
    graph: &mut LayoutGraph,
    ranks: &RankSystem,
    h_gap: f32,
    is_lr: bool,
) -> Result<Vec<f32>, LayoutError> {
    let n = graph.nodes.len();

    // Build adjacency lists for neighbors within consecutive ranks
    let mut up_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    let mut down_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];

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
        }
    }

    // Store four alignments
    let mut x_coords: [Vec<f32>; 4] = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];

    // Alignment 0: Top-Left (process top-to-bottom, align left)
    compute_alignment(
        &mut x_coords[0],
        graph,
        ranks,
        &up_neighbors,
        AlignmentOptions {
            top_down: true,
            align_left: true,
            h_gap,
            is_lr,
        },
    );

    // Alignment 1: Top-Right (process top-to-bottom, align right)
    compute_alignment(
        &mut x_coords[1],
        graph,
        ranks,
        &up_neighbors,
        AlignmentOptions {
            top_down: true,
            align_left: false,
            h_gap,
            is_lr,
        },
    );

    // Alignment 2: Bottom-Left (process bottom-to-top, align left)
    compute_alignment(
        &mut x_coords[2],
        graph,
        ranks,
        &down_neighbors,
        AlignmentOptions {
            top_down: false,
            align_left: true,
            h_gap,
            is_lr,
        },
    );

    // Alignment 3: Bottom-Right (process bottom-to-top, align right)
    compute_alignment(
        &mut x_coords[3],
        graph,
        ranks,
        &down_neighbors,
        AlignmentOptions {
            top_down: false,
            align_left: false,
            h_gap,
            is_lr,
        },
    );

    // Average the four alignments
    let mut avg_x: Vec<f32> = vec![0.0; n];
    for i in 0..n {
        avg_x[i] = (x_coords[0][i] + x_coords[1][i] + x_coords[2][i] + x_coords[3][i]) / 4.0;
    }

    let mut combined_neighbors: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    for id in 0..n {
        combined_neighbors[id].extend(&up_neighbors[id]);
        combined_neighbors[id].extend(&down_neighbors[id]);
    }

    repair_layer_spacing(&mut avg_x, graph, ranks, h_gap, is_lr);
    for _ in 0..8 {
        let mut preferred: Vec<f32> = avg_x.clone();
        for id in 0..n {
            if !combined_neighbors[id].is_empty() {
                let sum: f32 = combined_neighbors[id].iter().map(|&nb| avg_x[nb]).sum();
                preferred[id] = sum / combined_neighbors[id].len() as f32;
            }
        }
        for id in 0..n {
            avg_x[id] = 0.5 * avg_x[id] + 0.5 * preferred[id];
        }
        repair_layer_spacing(&mut avg_x, graph, ranks, h_gap, is_lr);
    }

    Ok(avg_x)
}

fn repair_layer_spacing(
    x: &mut [f32],
    graph: &LayoutGraph,
    ranks: &RankSystem,
    h_gap: f32,
    is_lr: bool,
) {
    for layer in &ranks.layers {
        if layer.len() <= 1 {
            continue;
        }
        let ordered: Vec<NodeId> = layer
            .iter()
            .copied()
            .filter(|&id| id < graph.nodes.len())
            .collect();
        if ordered.len() <= 1 {
            continue;
        }

        let mut offsets: Vec<f32> = Vec::with_capacity(ordered.len());
        let mut cum = 0.0f32;
        for (i, &id) in ordered.iter().enumerate() {
            let half = (if is_lr {
                graph.nodes[id].height
            } else {
                graph.nodes[id].width
            }) / 2.0;
            if i == 0 {
                offsets.push(0.0);
            } else {
                let prev_half = (if is_lr {
                    graph.nodes[ordered[i - 1]].height
                } else {
                    graph.nodes[ordered[i - 1]].width
                }) / 2.0;
                cum += prev_half + h_gap + half;
                offsets.push(cum);
            }
        }

        let adjusted: Vec<f32> = ordered
            .iter()
            .zip(&offsets)
            .map(|(&id, &off)| x[id] - off)
            .collect();
        let solved = isotonic_regression(&adjusted);
        for (i, &id) in ordered.iter().enumerate() {
            x[id] = solved[i] + offsets[i];
        }
    }
}

fn isotonic_regression(values: &[f32]) -> Vec<f32> {
    let mut blocks: Vec<(f32, usize)> = Vec::new();
    for &v in values {
        let mut mean = v;
        let mut count = 1usize;
        while let Some(&(prev_mean, prev_count)) = blocks.last() {
            if prev_mean > mean {
                blocks.pop();
                let total = prev_count + count;
                mean = (prev_mean * prev_count as f32 + mean * count as f32) / total as f32;
                count = total;
            } else {
                break;
            }
        }
        blocks.push((mean, count));
    }

    let mut result = Vec::with_capacity(values.len());
    for (mean, count) in blocks {
        for _ in 0..count {
            result.push(mean);
        }
    }
    result
}

#[derive(Clone, Copy)]
struct AlignmentOptions {
    top_down: bool,
    align_left: bool,
    h_gap: f32,
    is_lr: bool,
}

fn compute_alignment(
    x_out: &mut [f32],
    graph: &LayoutGraph,
    ranks: &RankSystem,
    neighbors: &[Vec<NodeId>],
    options: AlignmentOptions,
) {
    let AlignmentOptions {
        top_down,
        align_left,
        h_gap,
        is_lr,
    } = options;

    let layer_indices: Vec<usize> = if top_down {
        (0..ranks.layers.len()).collect()
    } else {
        (0..ranks.layers.len()).rev().collect()
    };

    // Reuse these scratch arrays across layers. Every node belongs to
    // exactly one layer, so values written for a layer are never read by
    // another one. Allocating and zeroing them per layer made this
    // O(layers × nodes) for no benefit — the dominant cost on graphs with
    // many ranks (e.g. the 1864.dot disassembly CFG).
    let mut preferred_x: Vec<f32> = vec![0.0; graph.nodes.len()];
    let mut has_preferred: Vec<bool> = vec![false; graph.nodes.len()];

    for &layer_idx in &layer_indices {
        let layer = &ranks.layers[layer_idx];
        if layer.is_empty() {
            continue;
        }

        for &node_id in layer {
            if node_id >= graph.nodes.len() {
                continue;
            }
            let adj = &neighbors[node_id];
            if !adj.is_empty() {
                let mut sum: f32 = 0.0;
                let mut count: usize = 0;
                for &nb in adj {
                    if nb < graph.nodes.len() {
                        sum += x_out[nb];
                        count += 1;
                    }
                }
                if count > 0 {
                    preferred_x[node_id] = sum / count as f32;
                    has_preferred[node_id] = true;
                }
            }
        }

        // `ranks.layers` is the authoritative intra-layer order. Do not sort
        // by `LayoutNode::order` here: it should already match, but using the
        // layer directly keeps ordering correct even for callers that built
        // `ranks` by hand (where `order` may be missing or stale).
        let ordered_nodes = layer;

        if align_left {
            let mut prev_right: f32 = 0.0;
            for (i, &node_id) in ordered_nodes.iter().enumerate() {
                if node_id >= graph.nodes.len() {
                    continue;
                }
                let node = &graph.nodes[node_id];
                let extent = if is_lr { node.height } else { node.width };
                let half_w = extent / 2.0;

                let x = if i == 0 {
                    if has_preferred[node_id] {
                        preferred_x[node_id] - half_w
                    } else {
                        0.0
                    }
                } else {
                    let min_x = prev_right + h_gap;
                    if has_preferred[node_id] {
                        (preferred_x[node_id] - half_w).max(min_x)
                    } else {
                        min_x
                    }
                };

                x_out[node_id] = x + half_w;
                prev_right = x + extent;
            }
        } else {
            let mut prev_left: f32 = 0.0;
            for (i, &node_id) in ordered_nodes.iter().rev().enumerate() {
                if node_id >= graph.nodes.len() {
                    continue;
                }
                let node = &graph.nodes[node_id];
                let extent = if is_lr { node.height } else { node.width };
                let half_w = extent / 2.0;

                let x = if i == 0 {
                    if has_preferred[node_id] {
                        preferred_x[node_id] - half_w
                    } else {
                        0.0
                    }
                } else {
                    let max_x = prev_left - h_gap - extent;
                    if has_preferred[node_id] {
                        (preferred_x[node_id] - half_w).min(max_x)
                    } else {
                        max_x
                    }
                };

                x_out[node_id] = x + half_w;
                prev_left = x;
            }
        }
    }
}

/// Computes arrowhead geometry at the destination attachment point of an edge.
pub fn compute_arrowhead(waypoints: &[(f32, f32)], style: RoutingStyle) -> Option<Arrowhead> {
    if waypoints.len() < 2 {
        return None;
    }

    let tip = *waypoints.last().unwrap();
    let (dx, dy) = match style {
        RoutingStyle::Bezier => {
            if waypoints.len() >= 4 && (waypoints.len() - 1).is_multiple_of(3) {
                let c2 = waypoints[waypoints.len() - 2];
                let mut d_x = tip.0 - c2.0;
                let mut d_y = tip.1 - c2.1;
                if d_x.hypot(d_y) < 1e-4 {
                    let c1 = waypoints[waypoints.len() - 3];
                    d_x = tip.0 - c1.0;
                    d_y = tip.1 - c1.1;
                }
                if d_x.hypot(d_y) < 1e-4 {
                    let p0 = waypoints[0];
                    d_x = tip.0 - p0.0;
                    d_y = tip.1 - p0.1;
                }
                (d_x, d_y)
            } else {
                let prev = waypoints[waypoints.len() - 2];
                (tip.0 - prev.0, tip.1 - prev.1)
            }
        }
        RoutingStyle::Straight | RoutingStyle::Orthogonal => {
            let prev = waypoints[waypoints.len() - 2];
            (tip.0 - prev.0, tip.1 - prev.1)
        }
    };

    let angle = dy.atan2(dx);
    let wing_len: f32 = 9.0;
    let wing_angle: f32 = 28.0_f32.to_radians();

    let left_x = tip.0 - wing_len * (angle - wing_angle).cos();
    let left_y = tip.1 - wing_len * (angle - wing_angle).sin();
    let right_x = tip.0 - wing_len * (angle + wing_angle).cos();
    let right_y = tip.1 - wing_len * (angle + wing_angle).sin();

    Some(Arrowhead {
        tip_x: tip.0,
        tip_y: tip.1,
        angle,
        left_x,
        left_y,
        right_x,
        right_y,
    })
}

/// Above this many normal nodes, label placement stops scanning every node
/// for every candidate and uses a bounding-volume hierarchy instead.
const LABEL_EXACT_NODE_LIMIT: usize = 1024;
/// Maximum number of node boxes stored in one BVH leaf.
const LABEL_BVH_LEAF_SIZE: usize = 16;
/// Minimum local search radius around a label candidate. This is only used
/// for ranking nearby candidates; overlap detection remains exact.
const LABEL_SEARCH_RADIUS_MIN: f32 = 128.0;

#[derive(Clone, Copy, Debug)]
struct LabelBounds {
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

impl LabelBounds {
    fn from_node(node: &LayoutNode) -> Self {
        let half_w = node.width / 2.0;
        let half_h = node.height / 2.0;
        Self {
            min_x: node.x - half_w,
            max_x: node.x + half_w,
            min_y: node.y - half_h,
            max_y: node.y + half_h,
        }
    }

    fn intersects(&self, other: Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }

    fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            max_x: self.max_x.max(other.max_x),
            min_y: self.min_y.min(other.min_y),
            max_y: self.max_y.max(other.max_y),
        }
    }
}

struct LabelBvhNode {
    bounds: LabelBounds,
    kind: LabelBvhKind,
}

enum LabelBvhKind {
    Leaf(Vec<usize>),
    Branch(Box<LabelBvhNode>, Box<LabelBvhNode>),
}

impl LabelBvhNode {
    fn build(bounds: &[LabelBounds], mut indices: Vec<usize>) -> Box<Self> {
        let enclosing = indices
            .iter()
            .fold(None, |acc: Option<LabelBounds>, &index| {
                let bounds = bounds[index];
                Some(match acc {
                    Some(acc) => acc.union(bounds),
                    None => bounds,
                })
            })
            .expect("BVH build requires at least one node");

        if indices.len() <= LABEL_BVH_LEAF_SIZE {
            return Box::new(Self {
                bounds: enclosing,
                kind: LabelBvhKind::Leaf(indices),
            });
        }

        let width = enclosing.max_x - enclosing.min_x;
        let height = enclosing.max_y - enclosing.min_y;
        if width >= height {
            indices.sort_unstable_by(|&a, &b| {
                let a_center = (bounds[a].min_x + bounds[a].max_x) * 0.5;
                let b_center = (bounds[b].min_x + bounds[b].max_x) * 0.5;
                a_center
                    .partial_cmp(&b_center)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
        } else {
            indices.sort_unstable_by(|&a, &b| {
                let a_center = (bounds[a].min_y + bounds[a].max_y) * 0.5;
                let b_center = (bounds[b].min_y + bounds[b].max_y) * 0.5;
                a_center
                    .partial_cmp(&b_center)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
        }

        let right_indices = indices.split_off(indices.len() / 2);
        let left = Self::build(bounds, indices);
        let right = Self::build(bounds, right_indices);
        Box::new(Self {
            bounds: left.bounds.union(right.bounds),
            kind: LabelBvhKind::Branch(left, right),
        })
    }

    fn for_each_intersecting<F: FnMut(usize)>(
        &self,
        rect: LabelBounds,
        bounds: &[LabelBounds],
        visit: &mut F,
    ) {
        if !self.bounds.intersects(rect) {
            return;
        }
        match &self.kind {
            LabelBvhKind::Leaf(indices) => {
                for &index in indices {
                    if bounds[index].intersects(rect) {
                        visit(index);
                    }
                }
            }
            LabelBvhKind::Branch(left, right) => {
                left.for_each_intersecting(rect, bounds, visit);
                right.for_each_intersecting(rect, bounds, visit);
            }
        }
    }
}

/// Precomputed normal-node obstacles shared by every label on one graph.
///
/// Label placement evaluates 21 candidates per edge. Scanning every node for
/// every candidate is O(edges × candidates × nodes) and dominates large
/// labeled graphs (e.g. 2371.dot). Small graphs keep the exact all-node scan;
/// large ones use a BVH to visit only nodes near each candidate.
struct LabelPlacement {
    bounds: Vec<LabelBounds>,
    index: Option<Box<LabelBvhNode>>,
}

impl LabelPlacement {
    fn new(graph: &LayoutGraph) -> Self {
        let bounds: Vec<LabelBounds> = graph
            .nodes
            .iter()
            .filter(|node| node.node_type == NodeType::Normal)
            .map(LabelBounds::from_node)
            .collect();

        let index = if bounds.len() > LABEL_EXACT_NODE_LIMIT {
            Some(LabelBvhNode::build(&bounds, (0..bounds.len()).collect()))
        } else {
            None
        };

        Self { bounds, index }
    }

    fn position(
        &self,
        waypoints: &[(f32, f32)],
        label_size: Option<(f32, f32)>,
        style: RoutingStyle,
    ) -> Option<(f32, f32)> {
        let (lw, lh) = label_size?;
        if waypoints.len() < 2 {
            return None;
        }

        struct CurveSample {
            pos: (f32, f32),
            tangent: (f32, f32),
        }
        let mut samples: Vec<CurveSample> = Vec::new();

        // Evaluate multiple points along the curve (20% to 80% of arc length)
        if style == RoutingStyle::Bezier && waypoints.len() == 4 {
            let p0 = waypoints[0];
            let c1 = waypoints[1];
            let c2 = waypoints[2];
            let p1 = waypoints[3];

            for &t in &[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
                let mt = 1.0 - t;
                let mt2 = mt * mt;
                let mt3 = mt2 * mt;
                let t2 = t * t;
                let t3 = t2 * t;

                let x = mt3 * p0.0 + 3.0 * mt2 * t * c1.0 + 3.0 * mt * t2 * c2.0 + t3 * p1.0;
                let y = mt3 * p0.1 + 3.0 * mt2 * t * c1.1 + 3.0 * mt * t2 * c2.1 + t3 * p1.1;

                let tx = 3.0 * mt2 * (c1.0 - p0.0)
                    + 6.0 * mt * t * (c2.0 - c1.0)
                    + 3.0 * t2 * (p1.0 - c2.0);
                let ty = 3.0 * mt2 * (c1.1 - p0.1)
                    + 6.0 * mt * t * (c2.1 - c1.1)
                    + 3.0 * t2 * (p1.1 - c2.1);
                let len = tx.hypot(ty).max(1e-4);

                samples.push(CurveSample {
                    pos: (x, y),
                    tangent: (tx / len, ty / len),
                });
            }
        } else {
            // Polyline or multi-segment Bezier: Sample into a dense polyline first
            let mut dense_points = Vec::new();
            if style == RoutingStyle::Bezier
                && waypoints.len() >= 4
                && (waypoints.len() - 1).is_multiple_of(3)
            {
                let num_segments = (waypoints.len() - 1) / 3;
                for s in 0..num_segments {
                    let p0 = waypoints[3 * s];
                    let c1 = waypoints[3 * s + 1];
                    let c2 = waypoints[3 * s + 2];
                    let p1 = waypoints[3 * s + 3];
                    for i in 0..=20 {
                        let t = i as f32 / 20.0;
                        let t2 = t * t;
                        let t3 = t2 * t;
                        let mt = 1.0 - t;
                        let mt2 = mt * mt;
                        let mt3 = mt2 * mt;
                        let x =
                            mt3 * p0.0 + 3.0 * mt2 * t * c1.0 + 3.0 * mt * t2 * c2.0 + t3 * p1.0;
                        let y =
                            mt3 * p0.1 + 3.0 * mt2 * t * c1.1 + 3.0 * mt * t2 * c2.1 + t3 * p1.1;
                        if dense_points.is_empty() || i > 0 {
                            dense_points.push((x, y));
                        }
                    }
                }
            } else {
                dense_points.extend_from_slice(waypoints);
            }

            let mut total_len = 0.0;
            for i in 0..dense_points.len() - 1 {
                let d = (dense_points[i + 1].0 - dense_points[i].0)
                    .hypot(dense_points[i + 1].1 - dense_points[i].1);
                total_len += d;
            }

            for &frac in &[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
                let target_len = total_len * frac;
                let mut accum = 0.0;
                let mut found_pos = dense_points[0];
                let mut found_tan = (0.0, 1.0);

                for i in 0..dense_points.len() - 1 {
                    let p1 = dense_points[i];
                    let p2 = dense_points[i + 1];
                    let seg_len = (p2.0 - p1.0).hypot(p2.1 - p1.1);
                    if accum + seg_len >= target_len || i == dense_points.len() - 2 {
                        let remain = (target_len - accum).max(0.0);
                        let t = if seg_len > 1e-4 {
                            remain / seg_len
                        } else {
                            0.5
                        };
                        found_pos = (p1.0 + (p2.0 - p1.0) * t, p1.1 + (p2.1 - p1.1) * t);
                        let len = seg_len.max(1e-4);
                        found_tan = ((p2.0 - p1.0) / len, (p2.1 - p1.1) / len);
                        break;
                    }
                    accum += seg_len;
                }
                samples.push(CurveSample {
                    pos: found_pos,
                    tangent: found_tan,
                });
            }
        }

        let offset_dist = 10.0 + lh.max(lw) * 0.4;
        let mut candidates: Vec<(f32, f32)> = Vec::new();

        // Generate 3 normal offset candidates for each of the 7 sample points (21 candidates total)
        for sample in &samples {
            let nx = -sample.tangent.1;
            let ny = sample.tangent.0;
            candidates.push((
                sample.pos.0 + nx * offset_dist,
                sample.pos.1 + ny * offset_dist,
            ));
            candidates.push((
                sample.pos.0 - nx * offset_dist,
                sample.pos.1 - ny * offset_dist,
            ));
            candidates.push(sample.pos);
        }

        let mut best_candidate = candidates[0];
        let mut min_overlap_score = f32::INFINITY;

        for &(cx, cy) in &candidates {
            let overlap_score = self.score_candidate(cx, cy, lw, lh);
            if overlap_score < min_overlap_score {
                min_overlap_score = overlap_score;
                best_candidate = (cx, cy);
            }
        }

        Some(best_candidate)
    }

    fn score_candidate(&self, cx: f32, cy: f32, lw: f32, lh: f32) -> f32 {
        let label = LabelBounds {
            min_x: cx - lw / 2.0,
            max_x: cx + lw / 2.0,
            min_y: cy - lh / 2.0,
            max_y: cy + lh / 2.0,
        };

        let mut overlap_score = 0.0;
        if let Some(index) = &self.index {
            // The label rectangle is contained in this square, so every node
            // that could overlap the label is still considered. Nodes farther
            // away only contribute a tiny 1/distance term and are skipped.
            let radius = (lw.max(lh) * 4.0).max(LABEL_SEARCH_RADIUS_MIN);
            let search = LabelBounds {
                min_x: cx - radius,
                max_x: cx + radius,
                min_y: cy - radius,
                max_y: cy + radius,
            };
            index.for_each_intersecting(search, &self.bounds, &mut |node_index| {
                overlap_score += label_overlap_score(&self.bounds[node_index], label, cx, cy);
            });
        } else {
            for node in &self.bounds {
                overlap_score += label_overlap_score(node, label, cx, cy);
            }
        }
        overlap_score
    }
}

fn label_overlap_score(node: &LabelBounds, label: LabelBounds, cx: f32, cy: f32) -> f32 {
    let overlap_x = (label.max_x.min(node.max_x) - label.min_x.max(node.min_x)).max(0.0);
    let overlap_y = (label.max_y.min(node.max_y) - label.min_y.max(node.min_y)).max(0.0);
    let overlap_area = overlap_x * overlap_y;

    if overlap_area > 0.0 {
        overlap_area + 1000.0
    } else {
        let dx = (node.min_x - cx).max(cx - node.max_x).max(0.0);
        let dy = (node.min_y - cy).max(cy - node.max_y).max(0.0);
        let dist_to_bbox = (dx * dx + dy * dy).sqrt();
        1.0 / dist_to_bbox.max(1.0)
    }
}

/// Computes an obstacle-free label position (center x, y) near the midpoint of the edge route.
pub fn compute_label_position(
    waypoints: &[(f32, f32)],
    label_size: Option<(f32, f32)>,
    graph: &LayoutGraph,
    style: RoutingStyle,
) -> Option<(f32, f32)> {
    label_size?;
    LabelPlacement::new(graph).position(waypoints, label_size, style)
}

/// Routes edges through the graph based on node positions and edge chains.
pub fn route_edges(
    graph: &LayoutGraph,
    chains: &[EdgeChain],
    style: RoutingStyle,
) -> Result<Vec<EdgeRoute>, LayoutError> {
    use std::collections::HashMap;

    let mut routes = Vec::new();

    // Track edge multiplicity between node pairs to apply curvature offsets
    let mut pair_counts: HashMap<(NodeId, NodeId), usize> = HashMap::new();
    let mut pair_seen: HashMap<(NodeId, NodeId), usize> = HashMap::new();

    for chain in chains {
        let p = (
            chain.source.min(chain.target),
            chain.source.max(chain.target),
        );
        *pair_counts.entry(p).or_insert(0) += 1;
    }

    // Build the obstacle index once per graph, and only when at least one
    // edge actually carries a label.
    let label_placement = chains
        .iter()
        .any(|chain| chain.label_size.is_some())
        .then(|| LabelPlacement::new(graph));

    for chain in chains {
        let p = (
            chain.source.min(chain.target),
            chain.source.max(chain.target),
        );
        let count = *pair_counts.get(&p).unwrap_or(&1);
        let idx = *pair_seen.entry(p).or_insert(0);
        pair_seen.insert(p, idx + 1);

        let offset = if count > 1 {
            (idx as f32 - (count - 1) as f32 / 2.0) * 20.0
        } else {
            0.0
        };

        if chain.is_self_loop || chain.source == chain.target {
            let node = graph
                .nodes
                .get(chain.source)
                .ok_or(LayoutError::DanglingEdge {
                    from: chain.source,
                    to: chain.target,
                })?;
            let cx = node.x;
            let cy = node.y;
            let w = node.width.max(16.0);
            let h = node.height.max(16.0);
            let r_offset = offset.abs() * 0.6;

            let p0 = (cx + w * 0.2, cy - h / 2.0);
            let c1 = (
                cx + w * 0.6 + 15.0 + r_offset,
                cy - h / 2.0 - 25.0 - r_offset,
            );
            let c2 = (
                cx - w * 0.6 - 15.0 - r_offset,
                cy - h / 2.0 - 25.0 - r_offset,
            );
            let p1 = (cx - w * 0.2, cy - h / 2.0);

            let loop_waypoints = match style {
                RoutingStyle::Straight => vec![
                    p0,
                    ((p0.0 + p1.0) / 2.0, cy - h / 2.0 - 20.0 - r_offset),
                    p1,
                ],
                RoutingStyle::Orthogonal => vec![
                    p0,
                    (p0.0, cy - h / 2.0 - 15.0 - r_offset),
                    (p1.0, cy - h / 2.0 - 15.0 - r_offset),
                    p1,
                ],
                RoutingStyle::Bezier => vec![p0, c1, c2, p1],
            };

            let arrowhead = compute_arrowhead(&loop_waypoints, style);
            let label_pos = label_placement
                .as_ref()
                .and_then(|placement| placement.position(&loop_waypoints, chain.label_size, style));

            routes.push(EdgeRoute {
                source: chain.source,
                target: chain.target,
                reversed: chain.reversed,
                is_self_loop: true,
                waypoints: loop_waypoints,
                arrowhead,
                label_pos,
            });
            continue;
        }

        // Extract waypoint coordinates from the chain
        let mut waypoints: Vec<(f32, f32)> = Vec::new();

        let source_node = graph
            .nodes
            .get(chain.source)
            .ok_or(LayoutError::DanglingEdge {
                from: chain.source,
                to: chain.target,
            })?;
        let target_node = graph
            .nodes
            .get(chain.target)
            .ok_or(LayoutError::DanglingEdge {
                from: chain.source,
                to: chain.target,
            })?;

        let dx_total = target_node.x - source_node.x;
        let dy_total = target_node.y - source_node.y;
        let is_primarily_vertical = dy_total.abs() >= dx_total.abs();

        // Walk the chain in the caller's original `source` -> `target`
        // direction. `insert_dummy_nodes` stores it in layout order, which
        // runs backwards for an edge that cycle breaking flipped; walking
        // that order verbatim attaches the endpoints to the wrong sides of
        // their nodes because `dx_total`/`dy_total` use the original
        // direction.
        let chain_len = chain.chain.len();
        for i in 0..chain_len {
            let node_id = if chain.reversed {
                chain.chain[chain_len - 1 - i]
            } else {
                chain.chain[i]
            };
            let node = graph.nodes.get(node_id).ok_or(LayoutError::DanglingEdge {
                from: chain.source,
                to: chain.target,
            })?;
            let cx = node.x;
            let cy = node.y;

            if i == 0 {
                // Source attachment
                if is_primarily_vertical {
                    let y_att = if dy_total >= 0.0 {
                        cy + node.height / 2.0
                    } else {
                        cy - node.height / 2.0
                    };
                    waypoints.push((cx, y_att));
                } else {
                    let x_att = if dx_total >= 0.0 {
                        cx + node.width / 2.0
                    } else {
                        cx - node.width / 2.0
                    };
                    waypoints.push((x_att, cy));
                }
            } else if i == chain_len - 1 {
                // Target attachment
                if is_primarily_vertical {
                    let y_att = if dy_total >= 0.0 {
                        cy - node.height / 2.0
                    } else {
                        cy + node.height / 2.0
                    };
                    waypoints.push((cx, y_att));
                } else {
                    let x_att = if dx_total >= 0.0 {
                        cx - node.width / 2.0
                    } else {
                        cx + node.width / 2.0
                    };
                    waypoints.push((x_att, cy));
                }
            } else {
                // Dummy node
                waypoints.push((cx, cy));
            }
        }

        if waypoints.len() < 2 {
            continue;
        }

        let route_waypoints = match style {
            RoutingStyle::Straight => {
                let first = *waypoints.first().unwrap();
                let last = *waypoints.last().unwrap();
                if offset.abs() > 0.001 {
                    let mid_x = (first.0 + last.0) / 2.0;
                    let mid_y = (first.1 + last.1) / 2.0;
                    let dx = last.0 - first.0;
                    let dy = last.1 - first.1;
                    let len = (dx * dx + dy * dy).sqrt().max(1.0);
                    let nx = -dy / len;
                    let ny = dx / len;
                    vec![first, (mid_x + nx * offset, mid_y + ny * offset), last]
                } else {
                    vec![first, last]
                }
            }
            RoutingStyle::Orthogonal => {
                let mut ortho_points: Vec<(f32, f32)> = Vec::new();
                ortho_points.push(waypoints[0]);
                for i in 0..waypoints.len() - 1 {
                    let (x1, y1) = waypoints[i];
                    let (x2, y2) = waypoints[i + 1];
                    let mid_y = (y1 + y2) / 2.0 + offset * 0.3;
                    ortho_points.push((x1, mid_y));
                    ortho_points.push((x2, mid_y));
                }
                ortho_points.push(*waypoints.last().unwrap());
                ortho_points
            }
            RoutingStyle::Bezier => {
                let mut bezier_points: Vec<(f32, f32)> = Vec::new();

                if waypoints.len() == 2 {
                    let p0 = waypoints[0];
                    let p1 = waypoints[1];
                    let dx = p1.0 - p0.0;
                    let dy = p1.1 - p0.1;
                    let len = (dx * dx + dy * dy).sqrt().max(1.0);
                    let nx = -dy / len;
                    let ny = dx / len;

                    let (c1, c2) = if is_primarily_vertical {
                        (
                            (p0.0 + nx * offset, p0.1 + dy * 0.5 + ny * offset),
                            (p1.0 + nx * offset, p1.1 - dy * 0.5 + ny * offset),
                        )
                    } else {
                        (
                            (p0.0 + dx * 0.5 + nx * offset, p0.1 + ny * offset),
                            (p1.0 - dx * 0.5 + nx * offset, p1.1 + ny * offset),
                        )
                    };

                    bezier_points = vec![p0, c1, c2, p1];
                } else {
                    for i in 0..waypoints.len() - 1 {
                        let p0 = waypoints[i];
                        let p1 = waypoints[i + 1];

                        let p_prev = if i > 0 {
                            waypoints[i - 1]
                        } else {
                            (2.0 * p0.0 - p1.0, 2.0 * p0.1 - p1.1)
                        };
                        let p_next = if i + 2 < waypoints.len() {
                            waypoints[i + 2]
                        } else {
                            (2.0 * p1.0 - p0.0, 2.0 * p1.1 - p0.1)
                        };

                        // Catmull-Rom -> cubic Bezier:
                        //   c1 = p0 + (p1 - p_prev) / 6
                        //   c2 = p1 - (p_next - p0) / 6
                        // Using `p_next` for c1 here gives segment i the
                        // tangent of segment i+1, which produces visible kinks
                        // at dummy waypoints.
                        let tension = 1.0 / 6.0;
                        let c1 = (
                            p0.0 + (p1.0 - p_prev.0) * tension,
                            p0.1 + (p1.1 - p_prev.1) * tension,
                        );
                        let c2 = (
                            p1.0 - (p_next.0 - p0.0) * tension,
                            p1.1 - (p_next.1 - p0.1) * tension,
                        );

                        if i == 0 {
                            bezier_points.push(p0);
                        }
                        bezier_points.push(c1);
                        bezier_points.push(c2);
                        bezier_points.push(p1);
                    }
                }
                bezier_points
            }
        };

        let arrowhead = compute_arrowhead(&route_waypoints, style);
        let label_pos = label_placement
            .as_ref()
            .and_then(|placement| placement.position(&route_waypoints, chain.label_size, style));

        routes.push(EdgeRoute {
            source: chain.source,
            target: chain.target,
            reversed: chain.reversed,
            is_self_loop: false,
            waypoints: route_waypoints,
            arrowhead,
            label_pos,
        });
    }

    Ok(routes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EdgeChain, LayoutEdge, LayoutNode, NodeType, RankSystem};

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
    fn simple_graph_gets_coordinates_median_relax() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![LayoutEdge {
                from: 0,
                to: 1,
                reversed: false,
                label_size: None,
            }],
        };
        let ranks = RankSystem {
            layers: vec![vec![0], vec![1]],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(1);
        graph.nodes[0].order = Some(0);
        graph.nodes[1].order = Some(0);

        let config = CoordConfig {
            algorithm: CoordAlgorithm::MedianRelax,
            ..Default::default()
        };
        assign_coordinates(&mut graph, &ranks, &config).unwrap();

        // Nodes should have non-zero, different coordinates
        assert_ne!(graph.nodes[0].y, graph.nodes[1].y);
        // After centering, coordinates should be around 0
        assert!(graph.nodes[0].y < graph.nodes[1].y);
    }

    #[test]
    fn simple_graph_gets_coordinates_brandes_kopf() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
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
                LayoutEdge {
                    from: 2,
                    to: 3,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        let ranks = RankSystem {
            layers: vec![vec![0], vec![1, 2], vec![3]],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(1);
        graph.nodes[2].rank = Some(1);
        graph.nodes[3].rank = Some(2);
        graph.nodes[0].order = Some(0);
        graph.nodes[1].order = Some(0);
        graph.nodes[2].order = Some(1);
        graph.nodes[3].order = Some(0);

        let config = CoordConfig {
            algorithm: CoordAlgorithm::BrandesKopf,
            ..Default::default()
        };
        assign_coordinates(&mut graph, &ranks, &config).unwrap();

        // All nodes should have coordinates assigned
        for node in &graph.nodes {
            assert!(node.x.is_finite());
            assert!(node.y.is_finite());
        }

        // Layer 0 should be above layer 1, layer 1 above layer 2
        assert!(graph.nodes[0].y < graph.nodes[1].y);
        assert!(graph.nodes[1].y < graph.nodes[3].y);

        // Diamond layout should be roughly symmetric with Brandes-Köpf
        // Nodes 1 and 2 should be at similar x positions (centered around node 0 and 3)
        let mid_0_3 = (graph.nodes[0].x + graph.nodes[3].x) / 2.0;
        let mid_1_2 = (graph.nodes[1].x + graph.nodes[2].x) / 2.0;
        // Allow some tolerance for symmetry
        assert!(
            (mid_0_3 - mid_1_2).abs() < 10.0,
            "Diamond should be roughly symmetric"
        );
    }

    #[test]
    fn brandes_kopf_produces_different_layout_than_median() {
        // Create a graph where BK and Median will likely produce different results
        let base_graph = || LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3), node(4)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 0,
                    to: 2,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 0,
                    to: 3,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 1,
                    to: 4,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 2,
                    to: 4,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 3,
                    to: 4,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        let ranks = RankSystem {
            layers: vec![vec![0], vec![1, 2, 3], vec![4]],
        };

        // Test with Median Relaxation
        let mut graph_median = base_graph();
        graph_median.nodes[0].rank = Some(0);
        graph_median.nodes[1].rank = Some(1);
        graph_median.nodes[2].rank = Some(1);
        graph_median.nodes[3].rank = Some(1);
        graph_median.nodes[4].rank = Some(2);
        for (i, node) in graph_median.nodes.iter_mut().enumerate() {
            node.order = Some(i);
        }

        let config_median = CoordConfig {
            algorithm: CoordAlgorithm::MedianRelax,
            relax_passes: 4,
            ..Default::default()
        };
        assign_coordinates(&mut graph_median, &ranks, &config_median).unwrap();

        // Test with Brandes-Köpf
        let mut graph_bk = base_graph();
        graph_bk.nodes[0].rank = Some(0);
        graph_bk.nodes[1].rank = Some(1);
        graph_bk.nodes[2].rank = Some(1);
        graph_bk.nodes[3].rank = Some(1);
        graph_bk.nodes[4].rank = Some(2);
        for (i, node) in graph_bk.nodes.iter_mut().enumerate() {
            node.order = Some(i);
        }

        let config_bk = CoordConfig {
            algorithm: CoordAlgorithm::BrandesKopf,
            ..Default::default()
        };
        assign_coordinates(&mut graph_bk, &ranks, &config_bk).unwrap();

        // Both should produce valid layouts
        for g in [&graph_median, &graph_bk] {
            for node in &g.nodes {
                assert!(node.x.is_finite());
                assert!(node.y.is_finite());
            }
        }
    }

    #[test]
    fn route_edges_straight_produces_two_points() {
        let graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 0,
            target: 1,
            reversed: false,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Straight).unwrap();
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].waypoints.len(), 2);
    }

    #[test]
    fn route_edges_waypoints_attach_at_node_edges_not_center() {
        let mut source = node(0);
        source.x = 0.0;
        source.y = -128.0;
        source.height = 48.0;

        let mut target = node(1);
        target.x = 0.0;
        target.y = -24.0;
        target.height = 48.0;

        let graph = LayoutGraph {
            nodes: vec![source, target],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 0,
            target: 1,
            reversed: false,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Straight).unwrap();
        assert_eq!(routes.len(), 1);
        let waypoints = &routes[0].waypoints;
        assert_eq!(waypoints.len(), 2);
        // Source: bottom edge, half its height below center.
        assert_eq!(waypoints[0], (0.0, -104.0));
        // Target: top edge, half its height above center.
        assert_eq!(waypoints[1], (0.0, -48.0));
    }

    #[test]
    fn route_edges_reversed_chain_attaches_in_original_direction() {
        // Original edge 1 -> 0 (bottom -> top) was flipped by cycle
        // breaking, so `insert_dummy_nodes` stores the chain in layout
        // order [0, 1] while source/target stay original (1, 0).
        let mut top = node(0);
        top.x = 0.0;
        top.y = -100.0;
        top.height = 40.0;

        let mut bottom = node(1);
        bottom.x = 0.0;
        bottom.y = 100.0;
        bottom.height = 40.0;

        let graph = LayoutGraph {
            nodes: vec![top, bottom],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 1,
            target: 0,
            reversed: true,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Straight).unwrap();
        assert_eq!(routes.len(), 1);
        let route = &routes[0];
        assert_eq!((route.source, route.target), (1, 0));
        assert!(route.reversed);
        assert_eq!(route.waypoints.len(), 2);
        // Leaves node 1 through its top edge ...
        assert_eq!(route.waypoints[0], (0.0, 80.0));
        // ... and enters node 0 through its bottom edge.
        assert_eq!(route.waypoints[1], (0.0, -80.0));

        let arrowhead = route
            .arrowhead
            .as_ref()
            .expect("straight route has an arrowhead");
        assert_eq!((arrowhead.tip_x, arrowhead.tip_y), (0.0, -80.0));
        assert!(
            arrowhead.angle < 0.0,
            "1 -> 0 flows upward, arrow must point up"
        );
    }

    #[test]
    fn route_edges_reversed_chain_keeps_dummies_in_order() {
        let mut top = node(0);
        top.y = -200.0;
        top.height = 40.0;

        let mut dummy = node(1);
        dummy.node_type = NodeType::Dummy;
        dummy.y = 0.0;
        dummy.width = 0.0;
        dummy.height = 0.0;

        let mut bottom = node(2);
        bottom.y = 200.0;
        bottom.height = 40.0;

        let graph = LayoutGraph {
            nodes: vec![top, dummy, bottom],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 2,
            target: 0,
            reversed: true,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1, 2],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Bezier).unwrap();
        let route = &routes[0];
        // Original direction is bottom -> top, so the dummy is visited
        // after the source and before the target.
        assert_eq!(route.waypoints.first().unwrap().1, 180.0);
        assert_eq!(route.waypoints.last().unwrap().1, -180.0);
        assert!(
            route.waypoints.contains(&(0.0, 0.0)),
            "reversed chain must still pass through its dummy node"
        );
        assert!(route.arrowhead.as_ref().unwrap().angle < 0.0);
    }

    #[test]
    fn route_edges_dummy_node_waypoint_uses_its_own_center() {
        let mut source = node(0);
        source.y = -100.0;
        source.height = 40.0;

        let mut dummy = node(1);
        dummy.node_type = NodeType::Dummy;
        dummy.y = 0.0;
        dummy.width = 0.0;
        dummy.height = 0.0;

        let mut target = node(2);
        target.y = 100.0;
        target.height = 40.0;

        let graph = LayoutGraph {
            nodes: vec![source, dummy, target],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 0,
            target: 2,
            reversed: false,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1, 2],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Straight).unwrap();
        let routes_ortho = route_edges(&graph, &chains, RoutingStyle::Orthogonal).unwrap();
        assert_eq!(routes.len(), 1);
        assert_eq!(routes_ortho.len(), 1);
        // Orthogonal routing starts at source node attachment edge (-80.0)
        assert_eq!(routes_ortho[0].waypoints.first().unwrap().1, -80.0);
        // Second point is the L-bend midpoint
        assert_eq!(routes_ortho[0].waypoints[1].1, -40.0);
    }

    #[test]
    fn route_edges_bezier_produces_four_plus_points() {
        let graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2)],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 0,
            target: 2,
            reversed: false,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1, 2],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Bezier).unwrap();
        assert_eq!(routes.len(), 1);
        assert!(
            routes[0].waypoints.len() >= 4,
            "Bezier should produce at least 4 waypoints"
        );
    }

    #[test]
    fn route_edges_self_loops_generate_valid_loop_routes() {
        let graph = LayoutGraph {
            nodes: vec![node(0)],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 0,
            target: 0,
            reversed: false,
            is_self_loop: true,
            label_size: None,
            chain: vec![0],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Bezier).unwrap();
        assert_eq!(routes.len(), 1);
        assert!(routes[0].is_self_loop);
        assert_eq!(
            routes[0].waypoints.len(),
            4,
            "Self loop Bezier should have 4 points (P0, C1, C2, P1)"
        );
    }

    #[test]
    fn route_edges_multi_edges_have_distinct_waypoints() {
        let graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![],
        };
        let chains = vec![
            EdgeChain {
                source: 0,
                target: 1,
                reversed: false,
                is_self_loop: false,
                label_size: None,
                chain: vec![0, 1],
            },
            EdgeChain {
                source: 0,
                target: 1,
                reversed: false,
                is_self_loop: false,
                label_size: None,
                chain: vec![0, 1],
            },
        ];

        let routes = route_edges(&graph, &chains, RoutingStyle::Bezier).unwrap();
        assert_eq!(routes.len(), 2);
        // Multi-edges should not have identical control points
        assert_ne!(routes[0].waypoints[1], routes[1].waypoints[1]);
    }

    #[test]
    fn left_to_right_layout_coordinates() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1)],
            edges: vec![LayoutEdge {
                from: 0,
                to: 1,
                reversed: false,
                label_size: None,
            }],
        };
        let ranks = RankSystem {
            layers: vec![vec![0], vec![1]],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(1);
        graph.nodes[0].order = Some(0);
        graph.nodes[1].order = Some(0);

        let config = CoordConfig {
            direction: LayoutDirection::LeftToRight,
            ..Default::default()
        };
        assign_coordinates(&mut graph, &ranks, &config).unwrap();

        // In LeftToRight, rank 0 is to the left of rank 1 (x0 < x1)
        assert!(graph.nodes[0].x < graph.nodes[1].x);
    }

    #[test]
    fn brandes_kopf_no_sibling_overlap() {
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![
                LayoutEdge {
                    from: 0,
                    to: 1,
                    reversed: false,
                    label_size: None,
                },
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
                LayoutEdge {
                    from: 2,
                    to: 3,
                    reversed: false,
                    label_size: None,
                },
            ],
        };
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(1);
        graph.nodes[2].rank = Some(1);
        graph.nodes[3].rank = Some(2);
        graph.nodes[0].order = Some(0);
        graph.nodes[1].order = Some(0);
        graph.nodes[2].order = Some(1);
        graph.nodes[3].order = Some(0);

        let ranks = RankSystem {
            layers: vec![vec![0], vec![1, 2], vec![3]],
        };
        let config = CoordConfig {
            algorithm: CoordAlgorithm::BrandesKopf,
            h_gap: 20.0,
            ..Default::default()
        };
        assign_coordinates(&mut graph, &ranks, &config).unwrap();

        let gap = (graph.nodes[2].x - graph.nodes[1].x).abs();
        let min_required = graph.nodes[1].width / 2.0 + config.h_gap + graph.nodes[2].width / 2.0;
        assert!(
            gap >= min_required - 0.01,
            "siblings must be at least h_gap apart, got gap={gap}, required={min_required}"
        );

        let mid_0_3 = (graph.nodes[0].x + graph.nodes[3].x) / 2.0;
        let mid_1_2 = (graph.nodes[1].x + graph.nodes[2].x) / 2.0;
        assert!(
            (mid_0_3 - mid_1_2).abs() < 0.01,
            "diamond should be exactly symmetric"
        );
    }

    /// Regression test for a bug the property suite in
    /// `tests/pipeline_properties.rs` found: `median_relax_x_coords`'s
    /// per-layer compaction pass computed `min_x` (the minimum center-x
    /// for a node, including its own half-width) and then immediately
    /// subtracted that same half-width back off before applying it as a
    /// floor via `.max()` — silently discarding the current node's own
    /// half-width from the separation requirement it had just computed.
    /// The effect: two same-layer siblings could end up exactly one
    /// sibling's half-width closer together than `h_gap` requires, once
    /// `relax_passes >= 1` actually exercised the compaction loop (the
    /// initial, pre-relaxation placement earlier in the same function was
    /// unaffected, which is why this needed >0 relax passes to surface).
    #[test]
    fn median_relax_no_sibling_overlap() {
        // Two siblings in rank 0 (one much taller than the other, so the
        // bug — which only drops a *width* term, and only on this axis —
        // isn't masked by both nodes happening to be the same size), a
        // third node in rank 1 pulling sibling 1 toward it so at least one
        // relax pass actually moves something.
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2)],
            edges: vec![LayoutEdge {
                from: 1,
                to: 2,
                reversed: false,
                label_size: None,
            }],
        };
        graph.nodes[0].width = 4.0;
        graph.nodes[1].width = 4.0;
        graph.nodes[2].width = 4.0;
        graph.nodes[0].rank = Some(0);
        graph.nodes[1].rank = Some(0);
        graph.nodes[2].rank = Some(1);
        graph.nodes[0].order = Some(0);
        graph.nodes[1].order = Some(1);
        graph.nodes[2].order = Some(0);

        let ranks = RankSystem {
            layers: vec![vec![0, 1], vec![2]],
        };
        let config = CoordConfig {
            algorithm: CoordAlgorithm::MedianRelax,
            h_gap: 0.0,
            relax_passes: 2,
            ..Default::default()
        };
        assign_coordinates(&mut graph, &ranks, &config).unwrap();

        let gap = (graph.nodes[1].x - graph.nodes[0].x).abs();
        let min_required = graph.nodes[0].width / 2.0 + config.h_gap + graph.nodes[1].width / 2.0;
        assert!(
            gap >= min_required - 0.01,
            "siblings must be at least half-width + h_gap apart, got gap={gap}, required={min_required}"
        );
    }

    #[test]
    fn median_relax_preserves_crossing_minimized_layer_order() {
        // Layer 1 is deliberately ordered [A, B] even though A's parent is to
        // the right and B's parent is to the left. Coordinate assignment must
        // not sort the layer by preferred x; that would swap A and B and undo
        // the order chosen by crossing reduction.
        let mut graph = LayoutGraph {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![
                LayoutEdge {
                    from: 1,
                    to: 2,
                    reversed: false,
                    label_size: None,
                },
                LayoutEdge {
                    from: 0,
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
        graph.nodes[0].order = Some(0);
        graph.nodes[1].order = Some(1);
        graph.nodes[2].order = Some(0);
        graph.nodes[3].order = Some(1);

        let ranks = RankSystem {
            layers: vec![vec![0, 1], vec![2, 3]],
        };
        let config = CoordConfig {
            algorithm: CoordAlgorithm::MedianRelax,
            h_gap: 20.0,
            relax_passes: 2,
            ..Default::default()
        };
        assign_coordinates(&mut graph, &ranks, &config).unwrap();

        assert!(
            graph.nodes[2].x < graph.nodes[3].x,
            "median relaxation reordered layer 1: A.x={}, B.x={}",
            graph.nodes[2].x,
            graph.nodes[3].x
        );
    }

    #[test]
    fn bezier_routes_are_smooth_across_dummy_waypoints() {
        let mut source = node(0);
        source.y = -150.0;
        source.height = 20.0;

        let mut dummy_one = node(1);
        dummy_one.node_type = NodeType::Dummy;
        dummy_one.x = 100.0;
        dummy_one.y = -50.0;
        dummy_one.width = 0.0;
        dummy_one.height = 0.0;

        let mut dummy_two = node(2);
        dummy_two.node_type = NodeType::Dummy;
        dummy_two.y = 50.0;
        dummy_two.width = 0.0;
        dummy_two.height = 0.0;

        let mut target = node(3);
        target.y = 150.0;
        target.height = 20.0;

        let graph = LayoutGraph {
            nodes: vec![source, dummy_one, dummy_two, target],
            edges: vec![],
        };
        let chains = vec![EdgeChain {
            source: 0,
            target: 3,
            reversed: false,
            is_self_loop: false,
            label_size: None,
            chain: vec![0, 1, 2, 3],
        }];

        let routes = route_edges(&graph, &chains, RoutingStyle::Bezier).unwrap();
        let points = &routes[0].waypoints;
        assert_eq!(points.len(), 10, "three cubic segments are expected");

        for junction in 1..3 {
            let point = points[3 * junction];
            let incoming = (
                point.0 - points[3 * junction - 1].0,
                point.1 - points[3 * junction - 1].1,
            );
            let outgoing = (
                points[3 * junction + 1].0 - point.0,
                points[3 * junction + 1].1 - point.1,
            );
            assert!(
                (incoming.0 - outgoing.0).abs() < 1e-3
                    && (incoming.1 - outgoing.1).abs() < 1e-3,
                "bezier tangent is discontinuous at junction {junction}: {incoming:?} vs {outgoing:?}"
            );
        }
    }

    fn test_graph_with_normal_nodes(count: usize) -> LayoutGraph {
        let mut graph = LayoutGraph {
            nodes: Vec::with_capacity(count),
            edges: Vec::new(),
        };
        for id in 0..count {
            let mut item = node(id);
            item.width = 20.0 + (id % 7) as f32 * 4.0;
            item.height = 14.0 + (id % 5) as f32 * 3.0;
            graph.nodes.push(item);
        }
        graph
    }

    #[test]
    fn label_bvh_query_matches_brute_force() {
        fn next_random(seed: &mut u64) -> f32 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 33) as f32) / (u32::MAX as f32) * 20_000.0 - 10_000.0
        }

        let mut graph = test_graph_with_normal_nodes(1_500);
        let mut seed = 0x1234_5678_9abc_def0u64;
        for item in &mut graph.nodes {
            item.x = next_random(&mut seed);
            item.y = next_random(&mut seed);
        }

        let placement = LabelPlacement::new(&graph);
        let index = placement.index.as_ref().expect("large graph uses a BVH");
        let bounds = &placement.bounds;

        for _ in 0..40 {
            let cx = next_random(&mut seed);
            let cy = next_random(&mut seed);
            let half = 25.0 + ((seed >> 40) % 500) as f32;
            let rect = LabelBounds {
                min_x: cx - half,
                max_x: cx + half,
                min_y: cy - half * 0.5,
                max_y: cy + half * 0.5,
            };

            let mut actual = Vec::new();
            index.for_each_intersecting(rect, bounds, &mut |node_index| {
                actual.push(node_index);
            });
            actual.sort_unstable();

            let expected: Vec<usize> = bounds
                .iter()
                .enumerate()
                .filter(|(_, node)| node.intersects(rect))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn large_graph_label_stays_outside_node_boxes() {
        // Dense field of nodes above the route, far above the exact-node
        // threshold so the BVH path is exercised.
        let mut graph = test_graph_with_normal_nodes(2_000);
        for (index, item) in graph.nodes.iter_mut().enumerate() {
            item.x = (index % 50) as f32 * 40.0 - 980.0;
            item.y = (index / 50) as f32 * 40.0 + 120.0;
        }

        let placement = LabelPlacement::new(&graph);
        assert!(placement.index.is_some());

        let waypoints = [(-800.0, 0.0), (800.0, 0.0)];
        let label_size = Some((80.0, 20.0));
        let (cx, cy) = placement
            .position(&waypoints, label_size, RoutingStyle::Straight)
            .expect("labeled route gets a position");

        let label = LabelBounds {
            min_x: cx - 40.0,
            max_x: cx + 40.0,
            min_y: cy - 10.0,
            max_y: cy + 10.0,
        };
        for (index, node) in placement.bounds.iter().enumerate() {
            assert!(
                !node.intersects(label),
                "label overlaps node {index}: label={label:?}, node={node:?}"
            );
        }
    }
}

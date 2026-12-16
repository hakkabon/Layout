# Layout Engine

A hierarchical graph layout engine implementing the Sugiyama algorithm for directed acyclic graphs (DAGs).

## Overview

This library produces clean, readable layouts for directed graphs by arranging nodes in hierarchical layers and computing edge routes. It's suitable for visualizing:

- Flowcharts and process diagrams
- Dependency graphs
- Class hierarchies
- Data flow diagrams
- Organizational charts

## Pipeline Phases

The layout process consists of four main phases:

### Cycle Breaking

**Function:** `break_cycles(graph)`

Uses iterative DFS to detect and break cycles by reversing back-edges. Returns indices of reversed edges for potential restoration during rendering. Note: this index list becomes stale after `insert_dummy_nodes` rewrites `graph.edges`, so treat it as informational/debug-only rather than something to hold onto across phases.

Self-loops (`from == to`) are a separate concern: reversing one is a no-op, so it survives `break_cycles` unchanged, and rank assignment can never resolve it (its own in-degree contribution can't be cleared until the node itself is processed). Call `graph.extract_self_loops()` before `break_cycles` to pull these out and render them separately — see the Usage Example below.

- **Algorithm:** DFS back-edge reversal (iterative, stack-based)
- **Complexity:** O(N + E)
- **Output:** Modified graph with `reversed` flags on affected edges

### Rank Assignment

**Function:** `assign_ranks(graph) -> Result<RankSystem, LayoutError>`

Assigns nodes to ranks (layers) using longest-path ranking, which minimizes the number of layers (minimum height). Internally calls `validate_graph` first, so a malformed graph (dangling edge, non-dense node ids, a self-loop) reports a specific `LayoutError` variant instead of panicking.

- **Algorithm:** Kahn's algorithm with longest-path tracking
- **Complexity:** O(N + E)
- **Output:** `RankSystem` with nodes grouped by layer

### Dummy Node Insertion

**Function:** `insert_dummy_nodes(graph, &mut ranks) -> Result<Vec<EdgeChain>, LayoutError>`

Splits long edges (spanning multiple ranks) into chains of single-rank segments by inserting dummy nodes. Takes `ranks` by `&mut` because new dummy nodes are appended to their layer as they're created.

- **Algorithm:** Edge decomposition
- **Complexity:** O(E · S) where S = average edge span
- **Output:** `Vec<EdgeChain>` tracking original edge decomposition

### Layer Ordering

**Function:** `order_layers(graph, &mut ranks, sweeps) -> Result<(), LayoutError>`

Orders nodes within each layer to minimize edge crossings using the barycentric heuristic, followed by a bounded transpose cleanup pass. The best ordering seen across all sweeps is kept, so a late sweep cannot make the result worse than an earlier one. Transpose is capped at 100 passes for ordinary graphs, with a total per-sweep budget of `MAX_TRANSPOSE_NODE_VISITS` node visits; very large graphs therefore get fewer cleanup passes instead of spending unbounded time there.

- **Algorithm:** Barycentric ordering with median relaxation
- **Complexity:** O(N + E) per barycenter sweep; the transpose pass adds at most `MAX_TRANSPOSE_PASSES` additional O(N) sweeps, bounded by the node-visit budget
- **Output:** Graph with updated `order` field on nodes

### Coordinate Assignment

**Function:** `assign_coordinates(graph, ranks, config) -> Result<(), LayoutError>`

Assigns x/y coordinates to nodes. Supports two algorithms:

#### Median Relaxation (Default)

Simpler and faster, uses weighted median relaxation with compaction.
The layer order chosen by `order_layers` is preserved: preferred positions are
applied through an isotonic-regression spacing repair, never by re-sorting
siblings.

- **Complexity:** O((N + E) · passes)
- **Best for:** Quick layouts, smaller graphs

#### Brandes-Köpf-Inspired Alignment

**Not the published Brandes-Köpf algorithm** — that algorithm resolves type-1/type-2 conflicts between dummy-node chains and regular edges and aligns nodes within the resulting blocks. What's implemented here is a cheaper approximation: four directional weighted-average passes (top-down/bottom-up × left/right-aligned), averaged together, followed by a repair pass (isotonic regression / pool-adjacent-violators) that restores minimum spacing and a damped recentering loop that pulls each node toward the mean of all its neighbors. The repair step matters: naively averaging four independently-compacted layouts can otherwise collapse siblings with identical local structure — e.g. two children of the same single parent — onto the exact same x-coordinate. See `coordinates::tests::brandes_kopf_no_sibling_overlap` for the regression case.

- **Complexity:** O(N + E) per pass, small constant number of passes
- **Best for:** Publication-quality layouts, graphs with many dummy chains — but without true BK's guarantee that dummy chains crossing other edges come out straight

### Edge Routing

**Function:** `route_edges(graph, chains, style) -> Result<Vec<EdgeRoute>, LayoutError>`

Computes edge routes based on node positions and edge chains. Three routing styles available:

- **Straight:** Direct line from source to target (2 waypoints)
- **Orthogonal:** Right-angle polylines through dummy node midpoints
- **Bezier:** Smooth cubic Bézier curves using Catmull-Rom conversion

Waypoints always run from `EdgeRoute::source` to `EdgeRoute::target`, including
for edges reversed by cycle breaking, and the arrowhead sits at `target`. The
route's `reversed` flag is informational only.

Label placement evaluates up to 21 candidates per labeled edge. For graphs
with up to 1,024 normal nodes it scores every node exactly; larger graphs build
one bounding-volume hierarchy per layout and score only nearby obstacles.
Overlap detection against the chosen rectangle remains exact, so the BVH only
drops the long-range tie-breaking term, not collision checks.

## Usage Example

```rust
use layout::*;

// Build your graph. `add_node` assigns a dense NodeId automatically —
// every phase below indexes nodes directly by id, so ids must match their
// position in `graph.nodes`. Prefer add_node over pushing LayoutNodes by hand.
let mut graph = LayoutGraph::default();
let a = graph.add_node(LayoutNode { width: 50.0, height: 30.0, ..Default::default() });
let b = graph.add_node(LayoutNode { width: 50.0, height: 30.0, ..Default::default() });
graph.edges.push(LayoutEdge { from: a, to: b, reversed: false, label_size: None });

// Optional: pull out self-loops before ranking. Sugiyama ranking has no
// way to place a self-loop (from == to); leaving one in place causes
// assign_ranks to report LayoutError::CyclicGraph even after break_cycles.
// Render extracted self-loops separately, e.g. as a small loop decoration.
let _self_loops = graph.extract_self_loops();

// Phase 0: Break cycles (if any)
let _reversed = break_cycles(&mut graph);

// Phase 1: Assign ranks
let mut ranks = assign_ranks(&mut graph)?;

// Phase 2a: Insert dummy nodes for long edges (mutates `ranks` in place —
// new dummy nodes get added to their layer)
let chains = insert_dummy_nodes(&mut graph, &mut ranks)?;

// Phase 2b: Order layers to minimize crossings (`sweeps` controls how many
// barycenter passes to run; each is followed by a bounded transpose cleanup)
order_layers(&mut graph, &mut ranks, 4)?;

// Phase 3: Assign coordinates
let config = CoordConfig {
    h_gap: 20.0,
    v_gap: 40.0,
    relax_passes: 4,
    algorithm: CoordAlgorithm::BrandesKopf, // or CoordAlgorithm::MedianRelax
};
assign_coordinates(&mut graph, &ranks, &config)?;

// Route edges
let routes = route_edges(&graph, &chains, RoutingStyle::Bezier)?;

// Use graph.nodes[i].x and graph.nodes[i].y for rendering
// Use routes for edge drawing
```

Every phase after `break_cycles` returns `Result<_, LayoutError>`: `CyclicGraph`
if a cycle survives cycle breaking, `InvalidNodeId`/`DanglingEdge` if the
graph violates the dense-id invariant, `SelfLoop` if a self-loop edge wasn't
extracted first, `MissingRank` if a phase runs before `assign_ranks`, or
`InvalidRankSystem` if the supplied rank layers disagree with the nodes' rank
fields. You can also call `validate_graph(&graph)` and
`validate_rank_system(&graph, &ranks)` explicitly up front — `assign_ranks`
and the later phases already do this internally, so it's mainly useful for
surfacing a bad graph earlier, before you've done any other work.

## Configuration

### CoordConfig

| Field          | Type              | Default        | Description                                           |
| -------------- | ----------------- | -------------- | ----------------------------------------------------- |
| `h_gap`        | `f32`             | 20.0           | Minimum horizontal gap between adjacent nodes         |
| `v_gap`        | `f32`             | 40.0           | Vertical gap between rank layers                      |
| `relax_passes` | `usize`           | 4              | Number of median-relaxation passes (MedianRelax only) |
| `algorithm`    | `CoordAlgorithm`  | `MedianRelax`  | Coordinate assignment algorithm                       |
| `direction`    | `LayoutDirection` | `TopToBottom`  | Layout direction (`TopToBottom` or `LeftToRight`)     |

### CoordAlgorithm

- `MedianRelax` - Weighted median relaxation (faster, simpler)
- `BrandesKopf` - Four-pass alignment averaging (better quality)

### LayoutDirection

- `TopToBottom` - Standard vertical tree/DAG layout (ranks along Y, layers along X)
- `LeftToRight` - Horizontal flow layout (ranks along X, layers along Y)

### RoutingStyle

- `Straight` - Direct lines with parallel edge displacement
- `Orthogonal` - Right-angle bends with connected start and end attachments
- `Bezier` - Smooth cubic Bézier curves (valid 4-point quadruples `(P0, C1, C2, P1)` for single-rank, self-loops, and multi-rank segments)


## Module Structure

```
src/
├── coordinates.rs  — Coordinate assignment and edge routing
├── crossings.rs    — Layer ordering (crossing minimization)
├── cycles.rs       — Cycle breaking (DFS back-edge reversal)
├── dummy_nodes.rs  — Dummy node insertion (edge splitting)
├── lib.rs          — Module declarations and re-exports
├── ranks.rs        — Rank assignment (longest-path)
├── types.rs        — Shared types (LayoutNode, LayoutEdge, etc.)
└── validate.rs     — Graph and rank-system validation
```

## Algorithm Comparison

### X-Coordinate Assignment

| Algorithm              | Quality | Speed    | Best Use Case                                    |
| ---------------------- | ------- | -------- | ------------------------------------------------- |
| Median Relaxation      | Good    | Fast     | Interactive applications, large graphs             |
| Brandes-Köpf (approx.) | Better  | Moderate | Static diagrams, graphs with many dummy chains     |

The Brandes-Köpf-inspired algorithm produces more balanced layouts than median relaxation, especially for graphs with many long edges and dummy chains, by averaging four independent alignments computed from different corners and repairing the result for minimum spacing and symmetry. It's an approximation of the published algorithm, not a full implementation — see the note in [Coordinate Assignment](#coordinate-assignment).

## Performance Notes

- All phases are linear or near-linear in graph size
- The layout engine handles graphs with thousands of nodes efficiently
- For very large graphs (>10k nodes), consider reducing `relax_passes` or using fewer iterations in `order_layers`

## Optional Features

### `serde`

Enables `Serialize`/`Deserialize` on all public types (`LayoutGraph`, `LayoutNode`, `LayoutEdge`, `RankSystem`, `EdgeChain`, `EdgeRoute`, `CoordConfig`, `LayoutError`, etc.):

```toml
layout = { path = "...", features = ["serde"] }
```

Useful as a quick JSON bridge to another language (e.g. serialize a `LayoutGraph` + `Vec<EdgeRoute>` to JSON and decode it into `Codable` structs on the Swift side) before committing to a binding generator, or as a format for golden-file tests.

## Swift Release Boundary

Tagged releases build `Layout.xcframework.zip` plus the generated UniFFI Swift
source and publish the archive. The release workflow then passes only the Rust
tag, archive, and generated-source directory to `Swift-Layout`'s
`Scripts/update-native-release.sh` interface. `Swift-Layout` owns where those
inputs live in its source tree and how its binary target URL and checksum are
represented; this repository does not rewrite the Swift package manifest or
copy files into package-internal paths directly.

## UniFFI Layout Contract

The `ffi` feature exports two batched entry points:

- `layout` performs hierarchical layout with cycle breaking. Each `FfiNode`
  may carry a `Preferred` or exact `Pinned` rank hint. Preferred ranks move
  later when edges require it; infeasible pinned ranks return an input error.
- `layout_bipartite` validates complete, disjoint partitions, rejects same-side
  edges, normalizes undirected cross-partition edges (while preserving directed
  edge orientation), pins the partitions to ranks 0 and 1, and applies
  deterministic crossing reduction with early stopping and a configurable
  iteration cap (zero selects the default of eight).

`FfiPosition` reports the assigned, uncompressed rank. `FfiEdgeRoute` echoes a
stable caller-provided edge ID and includes explicit line/cubic segments,
reversal state, arrowhead geometry, self-loop geometry, and an obstacle-free
label position. Result bounds include normal-node extents, every route
waypoint, and every reserved edge-label rectangle.

## License

MIT License - see LICENSE file for details.

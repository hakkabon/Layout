//! Layout engine modules
#![warn(missing_docs)]
pub mod coordinates;
pub mod crossings;
pub mod cycles;
pub mod dummy_nodes;
#[cfg(feature = "ffi")]
pub mod ffi;
pub mod ranks;
pub mod types;
pub mod validate;
#[cfg(feature = "ffi")]
uniffi::setup_scaffolding!();
pub use coordinates::{assign_coordinates, route_edges, CoordAlgorithm, CoordConfig};
pub use crossings::{count_total_crossings, order_bipartite_layers, order_layers};
pub use cycles::break_cycles;
pub use dummy_nodes::insert_dummy_nodes;
pub use ranks::{assign_ranks, assign_ranks_constrained};
pub use types::*;
pub use validate::{validate_graph, validate_rank_system};

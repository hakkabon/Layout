//! Layout engine modules
#![warn(missing_docs)]
pub mod types;
pub mod validate;
pub mod cycles;
pub mod ranks;
pub mod dummy_nodes;
pub mod crossings;
pub mod coordinates;
#[cfg(feature = "ffi")]
pub mod ffi;
#[cfg(feature = "ffi")]
uniffi::setup_scaffolding!();
pub use types::*;
pub use validate::validate_graph;
pub use cycles::break_cycles;
pub use ranks::{assign_ranks, assign_ranks_constrained};
pub use dummy_nodes::insert_dummy_nodes;
pub use crossings::{order_bipartite_layers, order_layers, count_total_crossings};
pub use coordinates::{assign_coordinates, route_edges, CoordConfig, CoordAlgorithm};

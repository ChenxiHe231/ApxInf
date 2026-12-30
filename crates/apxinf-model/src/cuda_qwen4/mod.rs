//! Native CUDA Qwen4-35B-A3B model family.
//!
//! Checkpoint contracts are available without a CUDA build. The in-development
//! text runtime composes a captured scalar target; full port acceptance is pending.

pub mod config;
pub mod loader;
pub mod weights;

#[cfg(feature = "cuda")]
pub mod hyper_connection;

#[cfg(feature = "cuda")]
pub mod ple_lookup;

#[cfg(feature = "cuda")]
pub mod nvfp4_weights;

#[cfg(feature = "cuda")]
pub mod device_weights;

#[cfg(feature = "cuda")]
pub mod ple_math;

#[cfg(feature = "cuda")]
pub mod qsa_indexer;

#[cfg(feature = "cuda")]
pub mod attention;

#[cfg(feature = "cuda")]
pub mod state_audit;

#[cfg(feature = "cuda")]
pub mod gdn;

#[cfg(feature = "cuda")]
pub mod moe;

#[cfg(feature = "cuda")]
pub mod decoder;

#[cfg(feature = "cuda")]
pub mod model_weights;

#[cfg(feature = "cuda")]
pub mod model;

pub mod rotary;

#[cfg(feature = "cuda")]
pub mod llm;

#[cfg(feature = "cuda")]
pub mod load;

#[cfg(feature = "cuda")]
pub mod mtp_input;

#[cfg(feature = "cuda")]
pub mod draft;

#[cfg(feature = "cuda")]
mod draft_runtime;

mod mtp_schedule;

#[cfg(feature = "cuda")]
pub mod draft_weights;

mod prefix_cache;

#[cfg(feature = "cuda")]
mod state_checkpoint;

#[cfg(feature = "cuda")]
mod sampling_resources;

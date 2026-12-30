pub(crate) mod contracts;
mod embedding;
mod gather;
pub(crate) mod launch;

pub use contracts::{EmbeddingScale, GatherArgs, GatherSemantic, PatchGeometry};
pub use embedding::embedding_gather;
pub use gather::gather;

mod fp8;
pub use fp8::{fp8_embedding_gather, Fp8EmbeddingGatherArgs};

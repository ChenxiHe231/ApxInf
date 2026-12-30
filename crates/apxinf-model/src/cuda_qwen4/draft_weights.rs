//! Independent nonquantized MTP weight bindings. These retain source BF16
//! semantics or the explicitly converted FP16 deployment representation.
use super::{
    attention::AttentionWeights, hyper_connection::HyperConnectionWeights, moe::DenseWeights,
    qsa_indexer::IndexerWeights,
};
use apxinf_core::Tensor;

/// MTP experts are source BF16 stacked tensors, never the target's NVFP4
/// experts. Loading this tree does not assert a working MTP execution path.
pub struct DraftWeights {
    pub embedding_projection: Tensor,
    pub hidden_projection: Tensor,
    pub embedding_norm: Tensor,
    pub hidden_norm: Tensor,
    pub final_mixer: HyperConnectionWeights,
    pub attention_hc: HyperConnectionWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub attention: AttentionWeights,
    pub indexer: IndexerWeights,
    pub dense_moe: DenseWeights,
    pub expert_gate_up: Tensor,
    pub expert_down: Tensor,
}

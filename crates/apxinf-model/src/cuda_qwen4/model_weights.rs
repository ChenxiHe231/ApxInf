//! Complete device weight tree. Target and draft own independent attention
//! weights; only the checkpoint's embedding and LM head are shared by design.
use std::path::Path;
use std::rc::Rc;

use apxinf_core::{Result, Tensor};
use apxinf_cuda_new::CudaContext;

use super::{
    attention::AttentionWeights,
    config::{PrecisionProfile, Qwen4Config},
    decoder::LayerWeights,
    device_weights::{load_hyper_connection, load_tensor},
    hyper_connection::HyperConnectionWeights,
    loader::CheckpointReader,
    moe::DenseWeights,
    ple_lookup::PleLookup,
    qsa_indexer::IndexerWeights,
};

pub struct TargetWeights {
    pub embedding: Tensor,
    pub head: Tensor,
    /// Per-row symmetric packed INT6 copy of `head` for the single-token decode GEMV.
    pub head_int6: Tensor,
    pub head_int6_scales: Tensor,
    pub final_mixer: HyperConnectionWeights,
    pub layers: Vec<Rc<LayerWeights>>,
    pub ple: PleLookup,
}

pub use super::draft_weights::DraftWeights;

pub struct ModelWeights {
    pub target: Rc<TargetWeights>,
    pub draft: Rc<DraftWeights>,
    pub profile: PrecisionProfile,
    pub source_payload_bytes: usize,
}

impl ModelWeights {
    /// Validate the full source inventory before uploads; consume each source
    /// once, including MTP. The resident PLE table is uploaded shard by shard.
    pub fn load(
        ctx: &CudaContext,
        config: &Qwen4Config,
        path: &Path,
        profile: PrecisionProfile,
        source_exact: bool,
    ) -> Result<Self> {
        config.validate()?;
        let mut reader = CheckpointReader::open(config, path)?;
        let embedding = load_tensor(
            ctx,
            &mut reader,
            "model.language_model.embed_tokens.weight",
            profile,
        )?;
        let head = load_tensor(ctx, &mut reader, "lm_head.weight", profile)?;
        let head_dims = head.shape().dims().to_vec();
        if head_dims.as_slice() != [248320, 2048] {
            return Err(apxinf_core::Error::Contract(
                "unexpected lm_head.weight shape",
            ));
        }
        let head_int6 =
            ctx.allocate_output(vec![head_dims[0], head_dims[1] * 3 / 4].into(), apxinf_core::DType::I8)?;
        let head_int6_scales =
            ctx.allocate_output(vec![head_dims[0]].into(), apxinf_core::DType::F32)?;
        apxinf_cuda_new::ops::head_int6_quantize(
            ctx,
            &head,
            &head_int6,
            &head_int6_scales,
        )?;
        let final_mixer = load_hyper_connection(
            ctx,
            &mut reader,
            "model.language_model.hyper_connection_mixer",
            false,
            profile,
        )?;
        let mut layers = Vec::with_capacity(config.text_config.num_hidden_layers);
        for index in 0..config.text_config.num_hidden_layers {
            layers.push(Rc::new(LayerWeights::load(
                ctx,
                config,
                &mut reader,
                index,
                profile,
                source_exact,
            )?));
        }
        let ple = PleLookup::load(ctx, config, &mut reader)?;
        let draft = DraftWeights::load(ctx, &mut reader, profile)?;
        let source_payload_bytes = reader.finish()?;
        Ok(Self {
            target: Rc::new(TargetWeights {
                embedding,
                head,
                head_int6,
                head_int6_scales,
                final_mixer,
                layers,
                ple,
            }),
            draft: Rc::new(draft),
            profile,
            source_payload_bytes,
        })
    }
}

impl DraftWeights {
    fn load(
        ctx: &CudaContext,
        reader: &mut CheckpointReader,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        Ok(Self {
            embedding_projection: load_tensor(ctx, reader, "mtp.fc_embedding.weight", profile)?,
            hidden_projection: load_tensor(ctx, reader, "mtp.fc_hidden.weight", profile)?,
            embedding_norm: load_tensor(ctx, reader, "mtp.pre_fc_norm_embedding.weight", profile)?,
            hidden_norm: load_tensor(ctx, reader, "mtp.pre_fc_norm_hidden.weight", profile)?,
            final_mixer: load_hyper_connection(
                ctx,
                reader,
                "mtp.hyper_connection_mixer",
                false,
                profile,
            )?,
            attention_hc: load_hyper_connection(
                ctx,
                reader,
                "mtp.layers.0.attn_hyper_connection",
                true,
                profile,
            )?,
            mlp_hc: load_hyper_connection(
                ctx,
                reader,
                "mtp.layers.0.mlp_hyper_connection",
                true,
                profile,
            )?,
            attention: AttentionWeights::load(ctx, reader, "mtp.layers.0.self_attn", profile)?,
            indexer: IndexerWeights::load(ctx, reader, "mtp.layers.0.self_attn.indexer", profile)?,
            dense_moe: DenseWeights::load(ctx, reader, "mtp.layers.0.mlp", profile)?,
            expert_gate_up: load_tensor(
                ctx,
                reader,
                "mtp.layers.0.mlp.experts.gate_up_proj",
                profile,
            )?,
            expert_down: load_tensor(ctx, reader, "mtp.layers.0.mlp.experts.down_proj", profile)?,
        })
    }
}

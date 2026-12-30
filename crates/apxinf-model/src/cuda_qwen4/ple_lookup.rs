//! Resident FP8 PLE table and transactional GPU hash/lookup stage.
//! Gating projections and the dilated convolution are separate decoder work.
use super::{
    config::{PrecisionProfile, Qwen4Config},
    loader::CheckpointReader,
    weights::PLE_SHARD_ROWS,
};
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::copy_tensor;
use apxinf_cuda_new::transfers::{copy_cpu_rows_to_cuda_on_stream, to_cuda_on_stream};
use apxinf_cuda_new::{
    fp8_embedding_gather, ngram_hash, CudaContext, Fp8EmbeddingGatherArgs, NgramHashArgs,
    NgramHashConfig, PreparedNgramHash,
};

const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding";
const HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const SHARDS: usize = 128;

pub struct PleLookup {
    table: Tensor,
    hash: PreparedNgramHash,
    scale: f32,
}

impl PleLookup {
    /// Allocate one resident table; each original FP8 shard is staged, uploaded
    /// into its numeric row range and released before the next is requested.
    pub fn load(
        ctx: &CudaContext,
        config: &Qwen4Config,
        reader: &mut CheckpointReader,
    ) -> Result<Self> {
        config.validate()?;
        let mut ints = |suffix: &str| -> Result<Vec<i64>> {
            Ok(reader
                .take(&format!("{PREFIX}.{suffix}"))?
                .as_i64()?
                .to_vec())
        };
        let multipliers = ints("layer_multipliers")?;
        let vocab_sizes = ints("ngram_heads_vocab_sizes")?;
        let offsets = ints("ngram_heads_offsets")?;
        let scale_tensor = reader.take(&format!("{PREFIX}.ngram_embedding.weight_scale"))?;
        let scale = scale_tensor.as_f32()?[0];
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::Contract("PLE FP8 scale must be finite and positive"));
        }
        let hash = PreparedNgramHash::new(
            ctx,
            NgramHashConfig {
                token_vocab_size: config.text_config.vocab_size as u32,
                eos_token_id: config.text_config.eos_token_id,
                heads_per_ngram: config.text_config.heads_per_ngram,
                multipliers,
                vocab_sizes,
                offsets,
                table_rows: PLE_SHARD_ROWS * SHARDS,
            },
        )?;
        let table = ctx.allocate_output(
            vec![PLE_SHARD_ROWS * SHARDS, HEAD_DIM].into(),
            DType::F8E4M3,
        )?;
        for shard in 0..SHARDS {
            let host = reader.take(&format!("{PREFIX}.ngram_embedding.shard_{shard}.weight"))?;
            copy_cpu_rows_to_cuda_on_stream(ctx, host, &table, shard * PLE_SHARD_ROWS)?;
        }
        Ok(Self { table, hash, scale })
    }

    /// Read-only history input; accepted history is committed by the model's
    /// state controller, never implicitly by hash or gather.
    pub fn lookup(
        &self,
        ctx: &CudaContext,
        tokens: &Tensor,
        previous_context: &Tensor,
        buffers: &PleLookupBuffers,
    ) -> Result<()> {
        ngram_hash(
            ctx,
            NgramHashArgs {
                prepared: &self.hash,
                tokens,
                previous_context,
                indices: &buffers.indices,
                context_after: &buffers.context_after,
                error_flags: &buffers.error_flags,
            },
        )?;
        fp8_embedding_gather(
            ctx,
            Fp8EmbeddingGatherArgs {
                table: &self.table,
                ids: &buffers.flat_indices,
                output: &buffers.flat_embeddings,
                scale: self.scale,
            },
        )
    }
}

pub struct PleLookupBuffers {
    indices: Tensor,
    flat_indices: Tensor,
    flat_embeddings: Tensor,
    pub embeddings: Tensor,
    /// Per-token raw histories. Selection/commit stays on GPU.
    pub context_after: Tensor,
    /// Sticky request error bits, checked at the public completion boundary.
    pub error_flags: Tensor,
    zero_flag: Tensor,
}

impl PleLookupBuffers {
    pub(super) fn diagnostic_indices(&self) -> Tensor {
        self.indices.clone()
    }

    pub fn new(ctx: &CudaContext, tokens: usize, profile: PrecisionProfile) -> Result<Self> {
        if tokens == 0 || tokens > i32::MAX as usize / HEADS {
            return Err(Error::Contract("invalid PLE phase token count"));
        }
        let indices = ctx.allocate_output(vec![tokens, HEADS].into(), DType::I32)?;
        let flat_indices = indices.reshape(vec![tokens * HEADS])?;
        let flat_embeddings = ctx.allocate_output(
            vec![tokens * HEADS, HEAD_DIM].into(),
            profile.nonquantized_dtype(),
        )?;
        let embeddings = flat_embeddings.reshape(vec![tokens, HEADS * HEAD_DIM])?;
        let context_after = ctx.allocate_output(vec![tokens, 2].into(), DType::I32)?;
        let error_flags = ctx.allocate_output(vec![1].into(), DType::I32)?;
        let zero_flag = to_cuda_on_stream(ctx, Tensor::from_i32(vec![1], &[0])?)?;
        copy_tensor(ctx, &zero_flag, &error_flags)?;
        Ok(Self {
            indices,
            flat_indices,
            flat_embeddings,
            embeddings,
            context_after,
            error_flags,
            zero_flag,
        })
    }

    /// Clear once per public request, before any chunk/verify phase. Never
    /// clear between chunks or after speculative rejection.
    pub fn reset_request_errors(&self, ctx: &CudaContext) -> Result<()> {
        copy_tensor(ctx, &self.zero_flag, &self.error_flags)
    }
}

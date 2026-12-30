//! Index projection and four-token compression over explicit, caller-bound state.
//! Scoring, canonical selection and sparse GQA remain separate required stages.
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::block_indexer::SourceBlockIndexerWorkspace;
use apxinf_cuda_new::ops::{gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::{
    block_indexer_prepare, block_indexer_select, BlockIndexerPrepareArgs, BlockIndexerSelectArgs,
    CudaContext,
};

use super::{config::PrecisionProfile, device_weights::load_tensor, loader::CheckpointReader};

pub struct IndexerWeights {
    pub projection: Tensor,
    pub q_gamma: Tensor,
    pub k_gamma: Tensor,
}

impl IndexerWeights {
    /// `prefix` names the target or MTP self_attn.indexer in the validated
    /// checkpoint. Raw norm weights are never pre-folded with one.
    pub fn load(
        ctx: &CudaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        let mut take =
            |name: &str| load_tensor(ctx, reader, &format!("{prefix}.{name}.weight"), profile);
        let result = Self {
            projection: take("index_qk_proj")?,
            q_gamma: take("q_layernorm")?,
            k_gamma: take("k_layernorm")?,
        };
        result.validate()?;
        Ok(result)
    }

    fn validate(&self) -> Result<()> {
        let dt = self.projection.dtype();
        if !matches!(dt, DType::BF16 | DType::F16)
            || self.projection.shape().dims() != [640, 2048]
            || self.q_gamma.shape().dims() != [128]
            || self.k_gamma.shape().dims() != [128]
            || self.q_gamma.dtype() != dt
            || self.k_gamma.dtype() != dt
        {
            return Err(Error::Contract("invalid Qwen4 indexer weights"));
        }
        Ok(())
    }
}

pub struct IndexerCache {
    /// Chronological raw index keys. Only the committed prefix and phase rows
    /// are initialized/readable; uncommitted storage is not model state.
    pub raw: Tensor,
    /// Complete blocks only. A partial group's raw keys stay in `raw`.
    pub compressed: Tensor,
    capacity: usize,
}

impl IndexerCache {
    /// New storage has committed length zero. A reused prefix must be copied
    /// explicitly before binding a nonzero position. Resetting position to zero
    /// invalidates old rows without reading or clearing them.
    pub fn new(ctx: &CudaContext, capacity: usize, profile: PrecisionProfile) -> Result<Self> {
        if capacity == 0 || capacity > 33792 {
            return Err(Error::Contract("invalid Qwen4 index cache capacity"));
        }
        Ok(Self {
            raw: ctx.allocate_output(vec![capacity, 128].into(), profile.nonquantized_dtype())?,
            compressed: ctx.allocate_output(
                vec![capacity.div_ceil(4), 128].into(),
                profile.nonquantized_dtype(),
            )?,
            capacity,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

pub struct IndexerBuffers {
    projection: Tensor,
    /// Multi-tile prefill supplies `projection` from one batched GEMM.
    projection_precomputed: bool,
    pub query: Tensor,
}

impl IndexerBuffers {
    pub fn new(ctx: &CudaContext, tokens: usize, profile: PrecisionProfile) -> Result<Self> {
        if tokens == 0 || tokens > 32768 {
            return Err(Error::Contract("invalid Qwen4 index phase length"));
        }
        Ok(Self {
            projection: ctx
                .allocate_output(vec![tokens, 640].into(), profile.nonquantized_dtype())?,
            projection_precomputed: false,
            query: ctx
                .allocate_output(vec![tokens, 4, 128].into(), profile.nonquantized_dtype())?,
        })
    }
    /// Point `projection` at a multi-tile prefill slice (host descriptor only).
    pub(super) fn retarget_projection(&mut self, projection: Tensor) -> Result<()> {
        let tokens = self.projection.shape().dims()[0];
        if projection.shape().dims() != [tokens, 640]
            || projection.dtype() != self.projection.dtype()
        {
            return Err(Error::Contract(
                "retargeted indexer projection shape/dtype mismatch",
            ));
        }
        self.projection = projection;
        self.projection_precomputed = true;
        Ok(())
    }
    /// Restore the phase-owned projection buffer and per-tile GEMM path.
    pub(super) fn restore_projection(&mut self, projection: Tensor) -> Result<()> {
        self.retarget_projection(projection)?;
        self.projection_precomputed = false;
        Ok(())
    }
    pub(super) fn projection_tensor(&self) -> Tensor {
        self.projection.clone()
    }
}

/// Append proposed index keys and compute query/complete-block features. This
/// never commits the position; target/draft runners own acceptance and rollback.
/// The shared FP32 rope table is prepared before the phase, not on the host
/// during forward. Flags are sticky across chunks and speculative rejection.
pub fn prepare(
    ctx: &CudaContext,
    weights: &IndexerWeights,
    hidden: &Tensor,
    cos_sin: &Tensor,
    position: &Tensor,
    error_flags: &Tensor,
    cache: &IndexerCache,
    buffers: &mut IndexerBuffers,
) -> Result<()> {
    weights.validate()?;
    let tokens = buffers.projection.shape().dims()[0];
    if hidden.shape().dims() != [tokens, 2048]
        || hidden.dtype() != weights.projection.dtype()
        || buffers.projection.dtype() != weights.projection.dtype()
    {
        return Err(Error::Contract("invalid Qwen4 indexer phase input"));
    }
    if !buffers.projection_precomputed {
        let mut args = GemmArgs::new(hidden, &weights.projection, &mut buffers.projection);
        args.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, args)?;
    }
    block_indexer_prepare(
        ctx,
        BlockIndexerPrepareArgs {
            projection: &buffers.projection,
            q_gamma: &weights.q_gamma,
            k_gamma: &weights.k_gamma,
            cos_sin,
            position,
            query: &buffers.query,
            raw_cache: &cache.raw,
            compressed_cache: &cache.compressed,
            error_flags,
        },
    )
}

pub struct SelectionBuffers {
    pub scores: Tensor,
    pub indices: Tensor,
}

impl SelectionBuffers {
    /// One bounded tile is reused by the phase's sparse-attention consumer.
    /// A full32768-row score matrix is never required.
    pub fn new(ctx: &CudaContext, rows: usize, capacity: usize) -> Result<Self> {
        if !(1..=128).contains(&rows) || capacity < rows || capacity > 33792 {
            return Err(Error::Contract("invalid Qwen4 selection workspace"));
        }
        Ok(Self {
            scores: ctx.allocate_output(vec![rows, capacity.div_ceil(4)].into(), DType::F32)?,
            indices: ctx.allocate_output(vec![rows, 2051].into(), DType::I32)?,
        })
    }
}

/// Read the complete keys produced by `prepare` and select causal physical
/// token IDs for one tile. Prefix position and caches remain caller-owned;
/// target/draft acceptance is never hidden inside this calculation.
pub fn select(
    ctx: &CudaContext,
    query_tile: &Tensor,
    position: &Tensor,
    row_offset: usize,
    error_flags: &Tensor,
    cache: &IndexerCache,
    buffers: &SelectionBuffers,
    source: Option<(&SourceBlockIndexerWorkspace, usize)>,
) -> Result<()> {
    let selection = BlockIndexerSelectArgs {
        query: query_tile,
        compressed_cache: &cache.compressed,
        position,
        scores: &buffers.scores,
        indices: &buffers.indices,
        error_flags,
        row_offset,
        capacity: cache.capacity,
    };
    match source {
        Some((workspace, prefix)) => workspace.select(ctx, selection, prefix),
        None => block_indexer_select(ctx, selection),
    }
}

//! QSA main projections, explicit paged KV, prepared sparse tiles and output
//! gating/projection. The caller owns index selection and position publication.
use super::{config::PrecisionProfile, device_weights::load_tensor, loader::CheckpointReader};
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::{gemm, grouped_mixer, GemmArgs, GemmWeightLayout, GroupedMixerArgs};
use apxinf_cuda_new::transfers::{matrix_rows, to_cuda_on_stream};
use apxinf_cuda_new::{
    paged_gated_qkv_prepare, CudaContext, PagedGatedQkvArgs, PagedSparseAttentionArgs,
    PreparedPagedSparseAttention,
};

pub struct AttentionWeights {
    pub query_gate: Tensor,
    pub key: Tensor,
    pub value: Tensor,
    pub output: Tensor,
    pub q_gamma: Tensor,
    pub k_gamma: Tensor,
}
impl AttentionWeights {
    pub fn load(
        ctx: &CudaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        let mut take =
            |name: &str| load_tensor(ctx, reader, &format!("{prefix}.{name}.weight"), profile);
        let result = Self {
            query_gate: take("q_proj")?,
            key: take("k_proj")?,
            value: take("v_proj")?,
            output: take("o_proj")?,
            q_gamma: take("q_norm")?,
            k_gamma: take("k_norm")?,
        };
        result.validate()?;
        Ok(result)
    }
    fn validate(&self) -> Result<()> {
        let dt = self.query_gate.dtype();
        if !matches!(dt, DType::BF16 | DType::F16) {
            return Err(Error::Contract("invalid Qwen4 attention dtype"));
        }
        let expected: [(&Tensor, &[usize]); 6] = [
            (&self.query_gate, &[8192, 2048]),
            (&self.key, &[512, 2048]),
            (&self.value, &[512, 2048]),
            (&self.output, &[2048, 4096]),
            (&self.q_gamma, &[256]),
            (&self.k_gamma, &[256]),
        ];
        for (tensor, shape) in expected {
            if tensor.dtype() != dt || tensor.shape().dims() != shape {
                return Err(Error::Contract(
                    "invalid Qwen4 attention weight shape/dtype",
                ));
            }
        }
        Ok(())
    }
}

pub struct AttentionCache {
    /// Target or draft has its own pool. No cache alias is implied by matching
    /// shapes; the runner owns prefix snapshots and accepted-length publication.
    pub pool: Tensor,
    pages: Tensor,
    capacity: usize,
}
impl AttentionCache {
    pub fn new(ctx: &CudaContext, capacity: usize, profile: PrecisionProfile) -> Result<Self> {
        if capacity == 0 || capacity > 33792 {
            return Err(Error::Contract("invalid Qwen4 KV capacity"));
        }
        let count = capacity.div_ceil(128);
        let pages = (0..2 * count).map(|i| i as i32).collect::<Vec<_>>();
        Ok(Self {
            pool: ctx.allocate_output(
                vec![2 * count, 128, 2, 256].into(),
                profile.nonquantized_dtype(),
            )?,
            pages: to_cuda_on_stream(ctx, Tensor::from_i32(vec![2, count], &pages)?)?,
            capacity,
        })
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn pages(&self) -> &Tensor {
        &self.pages
    }
}

pub struct AttentionBuffers {
    query_projection: Tensor,
    key_projection: Tensor,
    value_projection: Tensor,
    query_gate_view: Tensor,
    key_view: Tensor,
    value_view: Tensor,
    pub query: Tensor,
    pub gate: Tensor,
    attended: Tensor,
    attended_group: Tensor,
    gate_group: Tensor,
    gated: Tensor,
    pub output: Tensor,
    /// Multi-tile prefill supplies the q/k/v projections from batched GEMMs
    /// over all tiles (bitwise identical); the per-tile projections are skipped.
    projections_precomputed: bool,
}
impl AttentionBuffers {
    pub fn new(ctx: &CudaContext, tokens: usize, profile: PrecisionProfile) -> Result<Self> {
        if tokens == 0 || tokens > 32768 {
            return Err(Error::Contract("invalid Qwen4 attention phase length"));
        }
        let dt = profile.nonquantized_dtype();
        let query_projection = ctx.allocate_output(vec![tokens, 8192].into(), dt)?;
        let key_projection = ctx.allocate_output(vec![tokens, 512].into(), dt)?;
        let value_projection = ctx.allocate_output(vec![tokens, 512].into(), dt)?;
        let gate = ctx.allocate_output(vec![tokens, 16, 256].into(), dt)?;
        let attended = ctx.allocate_output(vec![tokens, 4096].into(), dt)?;
        Ok(Self {
            query_gate_view: query_projection.reshape(vec![tokens, 16, 512])?,
            key_view: key_projection.reshape(vec![tokens, 2, 256])?,
            value_view: value_projection.reshape(vec![tokens, 2, 256])?,
            query_projection,
            key_projection,
            value_projection,
            query: ctx.allocate_output(vec![tokens, 16, 256].into(), dt)?,
            gate_group: gate.reshape(vec![tokens, 1, 4096])?,
            attended_group: attended.reshape(vec![tokens, 1, 4096])?,
            gate,
            attended,
            gated: ctx.allocate_output(vec![tokens, 4096].into(), dt)?,
            output: ctx.allocate_output(vec![tokens, 2048].into(), dt)?,
            projections_precomputed: false,
        })
    }

    /// Point the q/k/v projection buffers (and their prepared views) at
    /// multi-tile prefill slices (host descriptor only).
    pub(super) fn retarget_projections(
        &mut self,
        query_gate: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Result<()> {
        let tokens = self.query_projection.shape().dims()[0];
        let dt = self.query_projection.dtype();
        if query_gate.shape().dims() != [tokens, 8192]
            || key.shape().dims() != [tokens, 512]
            || value.shape().dims() != [tokens, 512]
            || query_gate.dtype() != dt
            || key.dtype() != dt
            || value.dtype() != dt
        {
            return Err(Error::Contract(
                "retargeted attention projection shape/dtype mismatch",
            ));
        }
        self.query_gate_view = query_gate.reshape(vec![tokens, 16, 512])?;
        self.key_view = key.reshape(vec![tokens, 2, 256])?;
        self.value_view = value.reshape(vec![tokens, 2, 256])?;
        self.query_projection = query_gate;
        self.key_projection = key;
        self.value_projection = value;
        self.projections_precomputed = true;
        Ok(())
    }
    /// Restore the phase-owned projection buffers and the per-tile GEMM path.
    pub(super) fn restore_projections(
        &mut self,
        query_gate: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Result<()> {
        self.retarget_projections(query_gate, key, value)?;
        self.projections_precomputed = false;
        Ok(())
    }
    pub(super) fn projection_tensors(&self) -> (Tensor, Tensor, Tensor) {
        (
            self.query_projection.clone(),
            self.key_projection.clone(),
            self.value_projection.clone(),
        )
    }
}

/// Bind one tile outside capture. Selection may reuse a bounded index buffer
/// between serial tiles; it must enqueue before its corresponding sparse tile.
/// Every tile retains its actual Q/O, page map, KV and indices through Graph.
pub fn prepare_sparse_tile(
    ctx: &CudaContext,
    cache: &AttentionCache,
    buffers: &AttentionBuffers,
    indices: &Tensor,
    position: &Tensor,
    error_flags: &Tensor,
    start: usize,
    rows: usize,
    source_exact: bool,
    scalar_order: bool,
) -> Result<PreparedPagedSparseAttention> {
    let tokens = buffers.query.shape().dims()[0];
    if rows == 0 || rows > 128 || start > tokens || rows > tokens - start {
        return Err(Error::Contract("invalid Qwen4 sparse query tile"));
    }
    let query = matrix_rows(
        ctx,
        &buffers.query.reshape(vec![tokens, 4096])?,
        start,
        rows,
    )?
    .reshape(vec![rows, 16, 256])?;
    let output = matrix_rows(ctx, &buffers.attended, start, rows)?.reshape(vec![rows, 16, 256])?;
    let args = PagedSparseAttentionArgs {
        query: &query,
        pool: &cache.pool,
        pages: &cache.pages,
        indices,
        position,
        output: &output,
        error_flags,
        capacity: cache.capacity,
        row_offset: start,
        scale: 1.0 / 16.0,
    };
    if source_exact {
        if rows != tokens || start != 0 {
            return Err(Error::Contract("source-order attention requires a complete query phase"));
        }
        if scalar_order {
            PreparedPagedSparseAttention::new_source_order_verifier(ctx, args)
        } else {
            PreparedPagedSparseAttention::new_source_order(ctx, args)
        }
    } else if tokens == 128 && rows == tokens && start == 0 {
        PreparedPagedSparseAttention::new_source_order_prefill(ctx, args)
    } else {
        PreparedPagedSparseAttention::new_staged(ctx, args)
    }
}

/// Profile-rounded sigmoid gate followed by output projection. A one-group
/// read is exactly T(T(sigmoid(gate))*attended); mean over one adds no change.
/// This reuses the existing safe semantic without a BF16-only gate detour.
pub fn finish(
    ctx: &CudaContext,
    weights: &AttentionWeights,
    buffers: &mut AttentionBuffers,
) -> Result<()> {
    weights.validate()?;
    grouped_mixer(
        ctx,
        GroupedMixerArgs::Read {
            normalized: &buffers.attended_group,
            logits: &buffers.gate_group,
            output: &buffers.gated,
        },
    )?;
    let mut projection = GemmArgs::new(&buffers.gated, &weights.output, &mut buffers.output);
    projection.weight_layout = GemmWeightLayout::OutputMajor;
    gemm(ctx, projection)
}

/// Preserve per-head Q/gate interleaving. Projections, views and buffers are
/// prepared once; forward has no allocation and never advances the position.
pub fn prepare(
    ctx: &CudaContext,
    weights: &AttentionWeights,
    hidden: &Tensor,
    cos_sin: &Tensor,
    position: &Tensor,
    error_flags: &Tensor,
    cache: &AttentionCache,
    buffers: &mut AttentionBuffers,
) -> Result<()> {
    weights.validate()?;
    let rows = buffers.query.shape().dims()[0];
    if hidden.shape().dims() != [rows, 2048]
        || hidden.dtype() != weights.query_gate.dtype()
        || buffers.query.dtype() != hidden.dtype()
        || cache.pool.dtype() != hidden.dtype()
        || cos_sin.shape().dims() != [cache.capacity, 64]
    {
        return Err(Error::Contract(
            "invalid Qwen4 main attention preparation input",
        ));
    }
    if !buffers.projections_precomputed {
        let mut q = GemmArgs::new(hidden, &weights.query_gate, &mut buffers.query_projection);
        q.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, q)?;
        let mut k = GemmArgs::new(hidden, &weights.key, &mut buffers.key_projection);
        k.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, k)?;
        let mut v = GemmArgs::new(hidden, &weights.value, &mut buffers.value_projection);
        v.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, v)?;
    }
    paged_gated_qkv_prepare(
        ctx,
        PagedGatedQkvArgs {
            query_gate: &buffers.query_gate_view,
            key: &buffers.key_view,
            value: &buffers.value_view,
            q_gamma: &weights.q_gamma,
            k_gamma: &weights.k_gamma,
            cos_sin,
            position,
            pages: &cache.pages,
            query: &buffers.query,
            gate: &buffers.gate,
            pool: &cache.pool,
            error_flags,
        },
    )
}

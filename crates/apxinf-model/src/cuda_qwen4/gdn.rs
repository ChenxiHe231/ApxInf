//! GDN profile composition with source-order FP32 state proposals. Scalar,
//! prefill and short verification share arithmetic; verification proposes
//! every rollback prefix. Whole-model acceptance remains separate.
use super::{config::PrecisionProfile, device_weights::load_tensor, loader::CheckpointReader};
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::{
    gdn_recurrent_scan_separate, gdn_sigmoid_norm, gdn_staged_prepare_source_order, gemm, GdnGate,
    GdnGatedNormArgs, GdnRecurrentScanArgs, GemmArgs, GemmWeightLayout,
};
use apxinf_cuda_new::transfers::{copy_cuda_to_cuda, matrix_rows, zero_cuda};
use apxinf_cuda_new::{
    CudaContext, GdnStagedPrepareArgs, PreparedGdnChunkScan, PreparedGdnChunkScanArgs,
};

/// Supported deployment weights originate in the strict BF16 checkpoint loader;
/// the FP16 profile converts those source values once before upload.
pub struct GdnWeights {
    pub qkv: Tensor,
    pub z: Tensor,
    pub a: Tensor,
    pub b: Tensor,
    pub output: Tensor,
    pub convolution: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
}
impl GdnWeights {
    pub fn load(
        ctx: &CudaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        let mut take =
            |suffix: &str| load_tensor(ctx, reader, &format!("{prefix}.{suffix}"), profile);
        let result = Self {
            qkv: take("in_proj_qkv.weight")?,
            z: take("in_proj_z.weight")?,
            a: take("in_proj_a.weight")?,
            b: take("in_proj_b.weight")?,
            output: take("out_proj.weight")?,
            convolution: take("conv1d.weight")?.reshape(vec![8192, 4])?,
            a_log: take("A_log")?,
            dt_bias: take("dt_bias")?,
            norm: take("norm.weight")?,
        };
        result.validate()?;
        Ok(result)
    }
    pub fn validate(&self) -> Result<DType> {
        let dt = self.qkv.dtype();
        if !matches!(dt, DType::BF16 | DType::F16) {
            return Err(Error::Contract("invalid GDN profile dtype"));
        }
        let tensors: [(&Tensor, &[usize]); 9] = [
            (&self.qkv, &[8192, 2048]),
            (&self.z, &[4096, 2048]),
            (&self.a, &[32, 2048]),
            (&self.b, &[32, 2048]),
            (&self.output, &[2048, 4096]),
            (&self.convolution, &[8192, 4]),
            (&self.a_log, &[32]),
            (&self.dt_bias, &[32]),
            (&self.norm, &[128]),
        ];
        for (tensor, shape) in tensors {
            if tensor.dtype() != dt || tensor.shape().dims() != shape {
                return Err(Error::Contract("invalid GDN weight shape/dtype"));
            }
        }
        Ok(dt)
    }
}

pub struct GdnState {
    /// Chronological source-profile samples, not post-convolution activations.
    pub history: Tensor,
    /// Value-major storage, transpose of the official key-major state.
    pub recurrent: Tensor,
}
impl GdnState {
    pub fn new(ctx: &CudaContext, profile: PrecisionProfile) -> Result<Self> {
        let result = Self {
            history: ctx.allocate_output(vec![4, 8192].into(), profile.nonquantized_dtype())?,
            recurrent: ctx.allocate_output(vec![32, 128, 128].into(), DType::F32)?,
        };
        result.reset(ctx)?;
        Ok(result)
    }
    pub fn reset(&self, ctx: &CudaContext) -> Result<()> {
        zero_cuda(ctx, &self.history)?;
        zero_cuda(ctx, &self.recurrent)
    }
    /// Publish a complete accepted phase. Partial acceptance uses `commit_prefix`
    /// with checkpoints prepared by `GdnBuffers::new_verifier`.
    pub fn commit_final(&self, ctx: &CudaContext, phase: &GdnBuffers) -> Result<()> {
        copy_cuda_to_cuda(ctx, &phase.proposed_history, &self.history)?;
        copy_cuda_to_cuda(ctx, &phase.proposed_recurrent, &self.recurrent)
    }
    /// Select a verified prefix without publishing any rejected token history.
    /// Zero accepts preserve the original state. All views were bound at prepare.
    pub fn commit_prefix(
        &self,
        ctx: &CudaContext,
        phase: &GdnBuffers,
        accepted: usize,
    ) -> Result<()> {
        let verifier = phase
            .verifier
            .as_ref()
            .ok_or(Error::Contract("GDN phase has no verifier checkpoints"))?;
        if accepted > phase.tokens {
            return Err(Error::Contract("GDN accepted prefix exceeds verifier rows"));
        }
        if accepted == 0 {
            return Ok(());
        }
        if accepted == phase.tokens {
            return self.commit_final(ctx, phase);
        }
        copy_cuda_to_cuda(ctx, &verifier.histories[accepted - 1], &self.history)?;
        copy_cuda_to_cuda(ctx, &verifier.states[accepted - 1], &self.recurrent)
    }
}

struct VerifierBuffers {
    checkpoints: Tensor,
    states: Vec<Tensor>,
    old_history: Tensor,
    histories: Vec<Tensor>,
    history_copies: Vec<(Tensor, Tensor)>,
}
pub struct GdnBuffers {
    qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    core: Tensor,
    core_heads: Tensor,
    z_heads: Tensor,
    gated: Tensor,
    gated_heads: Tensor,
    tokens: usize,
    verifier: Option<VerifierBuffers>,
    chunk: Option<PreparedGdnChunkScan>,
    pub proposed_history: Tensor,
    pub proposed_recurrent: Tensor,
    pub output: Tensor,
}
impl GdnBuffers {
    /// Read-only views of completed phase intermediates. Read before replay
    /// or reuse; this performs no GPU work or state publication.
    pub fn diagnostic_tensors(&self) -> Vec<(&'static str, Tensor)> {
        vec![
            ("qkv", self.qkv.clone()),
            ("z", self.z.clone()),
            ("a", self.a.clone()),
            ("b", self.b.clone()),
            ("q", self.q.clone()),
            ("k", self.k.clone()),
            ("v", self.v.clone()),
            ("g", self.g.clone()),
            ("beta", self.beta.clone()),
            ("core", self.core.clone()),
            ("gated", self.gated.clone()),
            ("output", self.output.clone()),
        ]
    }

    pub fn new(ctx: &CudaContext, tokens: usize, profile: PrecisionProfile) -> Result<Self> {
        if !(1..=32768).contains(&tokens) {
            return Err(Error::Contract("invalid GDN phase length"));
        }
        let dt = profile.nonquantized_dtype();
        let alloc = |shape: Vec<usize>, dt| ctx.allocate_output(shape.into(), dt);
        let q = alloc(vec![tokens, 2048], DType::F32)?;
        let k = alloc(vec![tokens, 2048], DType::F32)?;
        let v = alloc(vec![tokens, 4096], dt)?;
        let g = alloc(vec![tokens, 32], DType::F32)?;
        let beta = alloc(vec![tokens, 32], DType::F32)?;
        let core = alloc(vec![tokens, 4096], dt)?;
        let z = alloc(vec![tokens, 4096], dt)?;
        let gated = alloc(vec![tokens, 4096], dt)?;
        Ok(Self {
            q: q.reshape(vec![tokens, 16, 128])?,
            k: k.reshape(vec![tokens, 16, 128])?,
            v: v.reshape(vec![tokens, 32, 128])?,
            g,
            beta,
            qkv: alloc(vec![tokens, 8192], dt)?,
            a: alloc(vec![tokens, 32], dt)?,
            b: alloc(vec![tokens, 32], dt)?,
            z_heads: z.reshape(vec![tokens, 32, 128])?,
            z,
            core_heads: core.reshape(vec![tokens, 32, 128])?,
            core,
            gated_heads: gated.reshape(vec![tokens, 32, 128])?,
            gated,
            tokens,
            verifier: None,
            chunk: None,
            proposed_history: alloc(vec![4, 8192], dt)?,
            proposed_recurrent: alloc(vec![32, 128, 128], DType::F32)?,
            output: alloc(vec![tokens, 2048], dt)?,
        })
    }

    /// Bind the source chunk transform to the canonical FP32 recurrent state.
    pub(super) fn bind_chunk(&mut self, ctx: &CudaContext, state: &GdnState) -> Result<()> {
        if self.verifier.is_some() || self.tokens > 129 {
            return Err(Error::Contract(
                "GDN chunk binding requires a final-only phase with at most 129 rows",
            ));
        }
        self.chunk = Some(PreparedGdnChunkScan::new(
            ctx,
            PreparedGdnChunkScanArgs {
                source: &state.recurrent,
                query: &self.q,
                key: &self.k,
                value: &self.v,
                gate_log: &self.g,
                beta: &self.beta,
                state: &self.proposed_recurrent,
                output: &self.core_heads,
            },
        )?);
        Ok(())
    }

    /// Bounded MTP verifier profile. Final-only scalar/prefill buffers retain
    /// their existing path and do not allocate rollback checkpoint storage.
    pub fn new_verifier(
        ctx: &CudaContext,
        tokens: usize,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        if !(1..=8).contains(&tokens) {
            return Err(Error::Contract("GDN verifier supports1..=8 rows"));
        }
        let mut result = Self::new(ctx, tokens, profile)?;
        let old_history =
            ctx.allocate_output(vec![4, 8192].into(), profile.nonquantized_dtype())?;
        let checkpoints = ctx.allocate_output(vec![tokens, 32, 128, 128].into(), DType::F32)?;
        let flat = checkpoints.reshape(vec![tokens, 32 * 128 * 128])?;
        let mut states = Vec::with_capacity(tokens - 1);
        let mut histories = Vec::with_capacity(tokens - 1);
        let mut history_copies = Vec::with_capacity(2 * (tokens - 1));
        for accepted in 1..tokens {
            states.push(matrix_rows(ctx, &flat, accepted - 1, 1)?.reshape(vec![32, 128, 128])?);
            let history =
                ctx.allocate_output(vec![4, 8192].into(), profile.nonquantized_dtype())?;
            let rows = accepted.min(4);
            if rows < 4 {
                history_copies.push((
                    matrix_rows(ctx, &old_history, rows, 4 - rows)?,
                    matrix_rows(ctx, &history, 0, 4 - rows)?,
                ));
            }
            history_copies.push((
                matrix_rows(ctx, &result.qkv, accepted - rows, rows)?,
                matrix_rows(ctx, &history, 4 - rows, rows)?,
            ));
            histories.push(history);
        }
        result.verifier = Some(VerifierBuffers {
            checkpoints,
            states,
            old_history,
            histories,
            history_copies,
        });
        Ok(result)
    }
}

/// Five projections, source-rounded convolution/gates, FP32 state recurrence
/// and sigmoid output norm. Old state remains read-only until explicit commit.
/// All row views are precreated; this traversal allocates no device storage.
pub fn forward(
    ctx: &CudaContext,
    weights: &GdnWeights,
    hidden: &Tensor,
    state: &GdnState,
    buffers: &mut GdnBuffers,
) -> Result<()> {
    forward_with_scalar_state(ctx, weights, hidden, state, buffers, false)
}

/// Cached scalar calls follow the original recurrent branch. Cold scalar and
/// multirow calls retain the chunk transform; verifier buffers remain recurrent.
pub(super) fn forward_with_scalar_state(
    ctx: &CudaContext,
    weights: &GdnWeights,
    hidden: &Tensor,
    state: &GdnState,
    buffers: &mut GdnBuffers,
    scalar_with_state: bool,
) -> Result<()> {
    if scalar_with_state && buffers.tokens != 1 {
        return Err(Error::Contract("cached scalar GDN requires one token"));
    }
    let dt = weights.validate()?;
    if hidden.shape().dims() != [buffers.tokens, 2048]
        || hidden.dtype() != dt
        || buffers.qkv.dtype() != dt
        || state.history.dtype() != dt
        || state.history.shape().dims() != [4, 8192]
        || state.recurrent.dtype() != DType::F32
        || state.recurrent.shape().dims() != [32, 128, 128]
    {
        return Err(Error::Contract("invalid GDN phase input/state"));
    }
    for (weight, out) in [
        (&weights.qkv, &mut buffers.qkv),
        (&weights.z, &mut buffers.z),
        (&weights.a, &mut buffers.a),
        (&weights.b, &mut buffers.b),
    ] {
        let mut args = GemmArgs::new(hidden, weight, out);
        args.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, args)?;
    }
    gdn_staged_prepare_source_order(
        ctx,
        GdnStagedPrepareArgs {
            qkv: &buffers.qkv,
            conv_weight: &weights.convolution,
            history: &state.history,
            a: &buffers.a,
            b: &buffers.b,
            a_log: &weights.a_log,
            dt_bias: &weights.dt_bias,
            query: &buffers.q,
            key: &buffers.k,
            value: &buffers.v,
            gate_log: &buffers.g,
            beta: &buffers.beta,
            proposed_history: &buffers.proposed_history,
        },
    )?;
    if let Some(chunk) = buffers.chunk.as_ref().filter(|_| !scalar_with_state) {
        chunk.enqueue()?;
    } else {
        gdn_recurrent_scan_separate(
            ctx,
            GdnRecurrentScanArgs {
                source: &state.recurrent,
                query: &buffers.q,
                key: &buffers.k,
                value: &buffers.v,
                gate_log: &buffers.g,
                beta: &buffers.beta,
                state: &buffers.proposed_recurrent,
                output: &buffers.core_heads,
                checkpoints: buffers.verifier.as_ref().map(|v| &v.checkpoints),
            },
        )?;
    }
    if let Some(verifier) = &buffers.verifier {
        copy_cuda_to_cuda(ctx, &state.history, &verifier.old_history)?;
        for (source, destination) in &verifier.history_copies {
            copy_cuda_to_cuda(ctx, source, destination)?;
        }
    }
    gdn_sigmoid_norm(
        ctx,
        GdnGatedNormArgs {
            input: &buffers.core_heads,
            gate: GdnGate::Dense(&buffers.z_heads),
            weight: &weights.norm,
            output: &buffers.gated_heads,
            epsilon: 1e-6,
            quantized: None,
        },
    )?;
    let mut args = GemmArgs::new(&buffers.gated, &weights.output, &mut buffers.output);
    args.weight_layout = GemmWeightLayout::OutputMajor;
    gemm(ctx, args)
}

//! PLE projections, stream-local lexical gating and dilated convolution.
//! State is explicit/read-only; accepted history is committed by the runner.
use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::ops::{elementwise_add, gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{copy_cuda_to_cuda, matrix_rows};
use apxinf_cuda_new::{
    dilated_causal_conv4, grouped_mixer, CudaContext, DilatedCausalConv4Args, GroupedMixerArgs,
};

use super::{config::PrecisionProfile, device_weights::load_tensor, loader::CheckpointReader};

const GROUPS: usize = 4;
const HIDDEN: usize = 2048;
const BUS: usize = GROUPS * HIDDEN;

/// Prepared FIFO proposals for dilation3's nine normalized history rows.
/// Forward leaves the canonical history unchanged. Prefix publication is
/// available only for a bounded verifier; no views or buffers are made at commit.
pub struct PleHistoryProposal {
    canonical: Tensor,
    final_history: Tensor,
    prefixes: Option<Vec<Tensor>>,
    copies: Vec<(Tensor, Tensor)>,
    rows: usize,
}
impl PleHistoryProposal {
    pub fn new(ctx: &CudaContext, history: &Tensor, normalized: &Tensor) -> Result<Self> {
        Self::prepare(ctx, history, normalized, false)
    }
    pub fn new_verifier(ctx: &CudaContext, history: &Tensor, normalized: &Tensor) -> Result<Self> {
        Self::prepare(ctx, history, normalized, true)
    }
    fn prepare(
        ctx: &CudaContext,
        history: &Tensor,
        normalized: &Tensor,
        verifier: bool,
    ) -> Result<Self> {
        let shape = normalized.shape().dims();
        if shape.len() != 2
            || shape[1] != BUS
            || !(1..=32768).contains(&shape[0])
            || (verifier && shape[0] > 8)
            || history.shape().dims() != [9, BUS]
            || !matches!(history.dtype(), DType::BF16 | DType::F16)
            || normalized.dtype() != history.dtype()
            || history.device() != Device::Cuda(ctx.device_id())
            || normalized.device() != history.device()
        {
            return Err(Error::Contract("invalid PLE history proposal bindings"));
        }
        let rows = shape[0];
        let allocate = || ctx.allocate_output(vec![9, BUS].into(), history.dtype());
        let final_history = allocate()?;
        let mut copies = Vec::new();
        let mut bind = |accepted: usize, destination: &Tensor| -> Result<()> {
            let keep = 9usize.saturating_sub(accepted);
            if keep > 0 {
                copies.push((
                    matrix_rows(ctx, history, accepted, keep)?,
                    matrix_rows(ctx, destination, 0, keep)?,
                ));
            }
            let count = accepted.min(9);
            copies.push((
                matrix_rows(ctx, normalized, accepted - count, count)?,
                matrix_rows(ctx, destination, keep, count)?,
            ));
            Ok(())
        };
        bind(rows, &final_history)?;
        let prefixes = if verifier {
            let mut prefixes = Vec::with_capacity(rows - 1);
            for accepted in 1..rows {
                let proposal = allocate()?;
                bind(accepted, &proposal)?;
                prefixes.push(proposal);
            }
            Some(prefixes)
        } else {
            None
        };
        Ok(Self {
            canonical: history.clone(),
            final_history,
            prefixes,
            copies,
            rows,
        })
    }
    pub fn propose(&self, ctx: &CudaContext) -> Result<()> {
        for (source, destination) in &self.copies {
            copy_cuda_to_cuda(ctx, source, destination)?;
        }
        Ok(())
    }
    pub fn commit_final(&self, ctx: &CudaContext) -> Result<()> {
        copy_cuda_to_cuda(ctx, &self.final_history, &self.canonical)
    }
    pub fn commit_prefix(&self, ctx: &CudaContext, accepted: usize) -> Result<()> {
        let prefixes = self.prefixes.as_ref().ok_or(Error::Contract(
            "PLE phase has no verifier history proposals",
        ))?;
        if accepted > self.rows {
            return Err(Error::Contract("PLE accepted prefix exceeds verifier rows"));
        }
        if accepted == 0 {
            return Ok(());
        }
        if accepted == self.rows {
            return self.commit_final(ctx);
        }
        copy_cuda_to_cuda(ctx, &prefixes[accepted - 1], &self.canonical)
    }
}

pub struct PleWeights {
    pub key: Tensor,
    pub value: Tensor,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    pub conv: Tensor,
}

impl PleWeights {
    pub fn load(
        ctx: &CudaContext,
        reader: &mut CheckpointReader,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        let mut take = |name: &str| {
            load_tensor(
                ctx,
                reader,
                &format!("model.language_model.layers.1.ple.{name}.weight"),
                profile,
            )
        };
        let weights = Self {
            key: take("key_proj")?,
            value: take("value_proj")?,
            norm_key: take("norm_key")?.reshape(vec![GROUPS, HIDDEN])?,
            norm_query: take("norm_query")?.reshape(vec![GROUPS, HIDDEN])?,
            norm_conv: take("norm_conv")?.reshape(vec![GROUPS, HIDDEN])?,
            conv: take("conv1d")?.reshape(vec![BUS, 4])?,
        };
        weights.validate()?;
        Ok(weights)
    }

    fn validate(&self) -> Result<()> {
        let dtype = self.key.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) {
            return Err(Error::Contract("invalid PLE weight dtype"));
        }
        let expected: [(&Tensor, &[usize]); 6] = [
            (&self.key, &[BUS, HIDDEN]),
            (&self.value, &[HIDDEN, HIDDEN]),
            (&self.norm_key, &[GROUPS, HIDDEN]),
            (&self.norm_query, &[GROUPS, HIDDEN]),
            (&self.norm_conv, &[GROUPS, HIDDEN]),
            (&self.conv, &[BUS, 4]),
        ];
        for (tensor, shape) in expected {
            if tensor.dtype() != dtype || tensor.shape().dims() != shape {
                return Err(Error::Contract("invalid PLE weight shape/dtype"));
            }
        }
        Ok(())
    }
}

pub struct PleBuffers {
    rms_lanes: u32,
    gate_lanes: Option<u32>,
    key: Tensor,
    key_groups: Tensor,
    key_normalized: Tensor,
    query_normalized: Tensor,
    value: Tensor,
    gated: Tensor,
    gated_matrix: Tensor,
    normalized: Tensor,
    /// Chronological normalized rows; the state controller retains the final
    /// nine accepted rows, combining with prior history for short phases.
    pub normalized_history_source: Tensor,
    convolution: Tensor,
    output_matrix: Tensor,
    /// Lexical contribution only. The decoder adds it to the four-stream bus.
    pub contribution: Tensor,
}

impl PleBuffers {
    pub(super) fn use_source_gate_reduction(&mut self) {
        self.gate_lanes = Some(super::config::grouped_rms_lanes(self.key.shape().dims()[0], GROUPS));
    }

    pub(super) fn diagnostic_tensors(&self) -> Vec<(&'static str, Tensor)> {
        vec![
            ("key", self.key.clone()),
            ("key_normalized", self.key_normalized.clone()),
            ("query_normalized", self.query_normalized.clone()),
            ("value", self.value.clone()),
            ("gated", self.gated.clone()),
            ("normalized", self.normalized.clone()),
            ("convolution", self.convolution.clone()),
            ("contribution", self.contribution.clone()),
        ]
    }

    pub fn new(ctx: &CudaContext, tokens: usize, profile: PrecisionProfile) -> Result<Self> {
        Self::prepare(ctx, tokens, profile, false)
    }
    pub(super) fn new_verifier(
        ctx: &CudaContext,
        tokens: usize,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        if tokens > 4 {
            return Err(Error::Contract("PLE verifier supports at most four rows"));
        }
        Self::prepare(ctx, tokens, profile, true)
    }
    fn prepare(
        ctx: &CudaContext,
        tokens: usize,
        profile: PrecisionProfile,
        verifier: bool,
    ) -> Result<Self> {
        if tokens == 0 || tokens > 32768 {
            return Err(Error::Contract("invalid PLE phase length"));
        }
        let dtype = profile.nonquantized_dtype();
        let alloc = |dims: Vec<usize>| ctx.allocate_output(dims.into(), dtype);
        let key = alloc(vec![tokens, BUS])?;
        let gated = alloc(vec![tokens, GROUPS, HIDDEN])?;
        let normalized = alloc(vec![tokens, GROUPS, HIDDEN])?;
        let output_matrix = alloc(vec![tokens, BUS])?;
        Ok(Self {
            rms_lanes: if verifier {
                128
            } else {
                super::config::grouped_rms_lanes(tokens, GROUPS)
            },
            gate_lanes: None,
            key_groups: key.reshape(vec![tokens, GROUPS, HIDDEN])?,
            key,
            key_normalized: alloc(vec![tokens, GROUPS, HIDDEN])?,
            query_normalized: alloc(vec![tokens, GROUPS, HIDDEN])?,
            value: alloc(vec![tokens, HIDDEN])?,
            gated_matrix: gated.reshape(vec![tokens, BUS])?,
            gated,
            normalized_history_source: normalized.reshape(vec![tokens, BUS])?,
            normalized,
            convolution: alloc(vec![tokens, BUS])?,
            contribution: output_matrix.reshape(vec![tokens, GROUPS, HIDDEN])?,
            output_matrix,
        })
    }
}

fn project(ctx: &CudaContext, input: &Tensor, weight: &Tensor, output: &mut Tensor) -> Result<()> {
    let mut args = GemmArgs::new(input, weight, output);
    args.weight_layout = GemmWeightLayout::OutputMajor;
    gemm(ctx, args)
}

fn normalize(
    ctx: &CudaContext,
    input: &Tensor,
    gamma: &Tensor,
    output: &Tensor,
    lanes: u32,
) -> Result<()> {
    grouped_mixer(
        ctx,
        GroupedMixerArgs::RmsNormOrderedWithLanes {
            input,
            gamma,
            output,
            epsilon: 1e-6,
            lanes,
        },
    )
}

pub fn forward(
    ctx: &CudaContext,
    weights: &PleWeights,
    embeddings: &Tensor,
    hidden: &Tensor,
    previous_conv_history: &Tensor,
    buffers: &mut PleBuffers,
) -> Result<()> {
    weights.validate()?;
    let tokens = buffers.key.shape().dims()[0];
    let dtype = weights.key.dtype();
    if embeddings.shape().dims() != [tokens, HIDDEN]
        || hidden.shape().dims() != [tokens, GROUPS, HIDDEN]
        || previous_conv_history.shape().dims() != [9, BUS]
        || [embeddings, hidden, previous_conv_history, &buffers.key]
            .iter()
            .any(|t| t.dtype() != dtype)
    {
        return Err(Error::Contract("invalid PLE phase input"));
    }
    // The key projection + its normalization and the value projection + the
    // query normalization write disjoint buffers; during graph capture fork
    // them into parallel branches with disjoint provider scratch (same host
    // order and arithmetic; eager keeps the serial order).
    let captured = apxinf_cuda_new::capture_independent(
        ctx,
        buffers,
        |bufs| {
            apxinf_cuda_new::with_scratch_group(1, || {
                project(ctx, embeddings, &weights.key, &mut bufs.key)?;
                normalize(
                    ctx,
                    &bufs.key_groups,
                    &weights.norm_key,
                    &bufs.key_normalized,
                    bufs.rms_lanes,
                )
            })
        },
        |bufs| {
            apxinf_cuda_new::with_scratch_group(2, || {
                project(ctx, embeddings, &weights.value, &mut bufs.value)?;
                normalize(
                    ctx,
                    hidden,
                    &weights.norm_query,
                    &bufs.query_normalized,
                    bufs.rms_lanes,
                )
            })
        },
    )?;
    if !captured {
        project(ctx, embeddings, &weights.key, &mut buffers.key)?;
        project(ctx, embeddings, &weights.value, &mut buffers.value)?;
        normalize(
            ctx,
            &buffers.key_groups,
            &weights.norm_key,
            &buffers.key_normalized,
            buffers.rms_lanes,
        )?;
        normalize(
            ctx,
            hidden,
            &weights.norm_query,
            &buffers.query_normalized,
            buffers.rms_lanes,
        )?;
    }
    let gate = match buffers.gate_lanes {
        Some(lanes) => GroupedMixerArgs::SignedSqrtDotGateOrdered {
            key: &buffers.key_normalized,
            query: &buffers.query_normalized,
            value: &buffers.value,
            output: &buffers.gated,
            lanes,
        },
        None => GroupedMixerArgs::SignedSqrtDotGate {
            key: &buffers.key_normalized,
            query: &buffers.query_normalized,
            value: &buffers.value,
            output: &buffers.gated,
        },
    };
    grouped_mixer(ctx, gate)?;
    normalize(
        ctx,
        &buffers.gated,
        &weights.norm_conv,
        &buffers.normalized,
        buffers.rms_lanes,
    )?;
    dilated_causal_conv4(
        ctx,
        DilatedCausalConv4Args {
            input: &buffers.normalized_history_source,
            history: previous_conv_history,
            weight: &weights.conv,
            output: &buffers.convolution,
        },
    )?;
    elementwise_add(
        ctx,
        &buffers.gated_matrix,
        &buffers.convolution,
        &buffers.output_matrix,
    )
}

//! Four-stream HC read/write composed exclusively from safe CUDA semantics.
//! Buffers and their GEMM views are allocated before phase preparation.
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::{gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{copy_cuda_to_cuda, matrix_rows};
use apxinf_cuda_new::{grouped_mixer, CudaContext, GroupedMixerArgs};

const GROUPS: usize = 4;
const HIDDEN: usize = 2048;
const RANK: usize = 256;
const EPSILON: f32 = 1e-6;

pub struct HyperConnectionWeights {
    /// Original zero-centered gamma, shape `[4, 2048]`.
    pub norm: Tensor,
    pub down: Tensor,
    pub up: Tensor,
    /// Absent only for the final read mixer.
    pub injection: Option<Tensor>,
}

impl HyperConnectionWeights {
    pub fn validate(&self) -> Result<DType> {
        let dt = self.norm.dtype();
        if !matches!(dt, DType::BF16 | DType::F16)
            || self.norm.shape().dims() != [GROUPS, HIDDEN]
            || self.down.shape().dims() != [RANK, GROUPS * HIDDEN]
            || self.up.shape().dims() != [GROUPS * HIDDEN, RANK]
            || self.down.dtype() != dt
            || self.up.dtype() != dt
            || self
                .injection
                .as_ref()
                .is_some_and(|w| w.dtype() != dt || w.shape().dims() != [GROUPS, GROUPS * HIDDEN])
        {
            return Err(Error::Contract("invalid Qwen4 hyper-connection weights"));
        }
        Ok(dt)
    }
}

pub struct HyperConnectionBuffers {
    normalized: Tensor,
    normalized_matrix: Tensor,
    down: Tensor,
    activated: Tensor,
    up: Tensor,
    up_groups: Tensor,
    pub mixed: Tensor,
    injection_logits: Tensor,
    // Preserve the single-row GEMM arithmetic and aligned output in verification.
    injection_rows: Vec<InjectionRow>,
    rms_lanes: u32,
    pub injection_weights: Tensor,
}

struct InjectionRow {
    input: Tensor,
    scratch: Tensor,
    output: Tensor,
}

impl HyperConnectionBuffers {
    pub(super) fn diagnostic_tensors(&self) -> Vec<(&'static str, Tensor)> {
        vec![
            ("normalized", self.normalized.clone()),
            ("down", self.down.clone()),
            ("activated", self.activated.clone()),
            ("up", self.up.clone()),
            ("mixed", self.mixed.clone()),
            ("injection_logits", self.injection_logits.clone()),
            ("injection_weights", self.injection_weights.clone()),
        ]
    }

    pub fn new(ctx: &CudaContext, tokens: usize, dtype: DType) -> Result<Self> {
        Self::prepare(ctx, tokens, dtype, false)
    }
    pub(super) fn new_verifier(ctx: &CudaContext, tokens: usize, dtype: DType) -> Result<Self> {
        if tokens > 4 {
            return Err(Error::Contract("HC verifier supports at most four rows"));
        }
        Self::prepare(ctx, tokens, dtype, true)
    }
    fn prepare(ctx: &CudaContext, tokens: usize, dtype: DType, verifier: bool) -> Result<Self> {
        if tokens == 0 || !matches!(dtype, DType::BF16 | DType::F16) {
            return Err(Error::Contract("invalid Qwen4 HC phase shape or precision"));
        }
        let alloc = |shape: Vec<usize>| ctx.allocate_output(shape.into(), dtype);
        let normalized = alloc(vec![tokens, GROUPS, HIDDEN])?;
        let normalized_matrix = normalized.reshape(vec![tokens, GROUPS * HIDDEN])?;
        let up = alloc(vec![tokens, GROUPS * HIDDEN])?;
        let up_groups = up.reshape(vec![tokens, GROUPS, HIDDEN])?;
        let injection_logits = alloc(vec![tokens, GROUPS])?;
        let mut injection_rows = Vec::new();
        if verifier && tokens > 1 {
            for row in 0..tokens {
                injection_rows.push(InjectionRow {
                    input: matrix_rows(ctx, &normalized_matrix, row, 1)?,
                    scratch: alloc(vec![1, GROUPS])?,
                    output: matrix_rows(ctx, &injection_logits, row, 1)?,
                });
            }
        }
        Ok(Self {
            rms_lanes: if verifier {
                128
            } else {
                super::config::grouped_rms_lanes(tokens, GROUPS)
            },
            injection_rows,
            normalized,
            normalized_matrix,
            down: alloc(vec![tokens, RANK])?,
            activated: alloc(vec![tokens, RANK])?,
            up,
            up_groups,
            mixed: alloc(vec![tokens, HIDDEN])?,
            injection_logits,
            injection_weights: alloc(vec![tokens, GROUPS])?,
        })
    }
}

fn project(ctx: &CudaContext, input: &Tensor, weight: &Tensor, output: &mut Tensor) -> Result<()> {
    let mut args = GemmArgs::new(input, weight, output);
    args.weight_layout = GemmWeightLayout::OutputMajor;
    gemm(ctx, args)
}

/// Reads the current four-stream bus. No snapshot/rollback state is modified.
/// If this is a block mixer, also produce its injection weights; the caller
/// invokes `write` only after the attention/MoE contribution has completed.
pub fn read(
    ctx: &CudaContext,
    weights: &HyperConnectionWeights,
    input: &Tensor,
    buffers: &mut HyperConnectionBuffers,
) -> Result<()> {
    weights.validate()?;
    grouped_mixer(
        ctx,
        GroupedMixerArgs::RmsNormOrderedWithLanes {
            input,
            gamma: &weights.norm,
            output: &buffers.normalized,
            epsilon: EPSILON,
            lanes: buffers.rms_lanes,
        },
    )?;
    project(
        ctx,
        &buffers.normalized_matrix,
        &weights.down,
        &mut buffers.down,
    )?;
    grouped_mixer(
        ctx,
        GroupedMixerArgs::ScaledSilu {
            input: &buffers.down,
            groups: GROUPS,
            output: &buffers.activated,
        },
    )?;
    project(ctx, &buffers.activated, &weights.up, &mut buffers.up)?;
    grouped_mixer(
        ctx,
        GroupedMixerArgs::Read {
            normalized: &buffers.normalized,
            logits: &buffers.up_groups,
            output: &buffers.mixed,
        },
    )?;
    if let Some(injection) = &weights.injection {
        if buffers.injection_rows.is_empty() {
            project(
                ctx,
                &buffers.normalized_matrix,
                injection,
                &mut buffers.injection_logits,
            )?;
        } else {
            for row in &mut buffers.injection_rows {
                project(ctx, &row.input, injection, &mut row.scratch)?;
                copy_cuda_to_cuda(ctx, &row.scratch, &row.output)?;
            }
        }
        grouped_mixer(
            ctx,
            GroupedMixerArgs::InjectionWeights {
                input: &buffers.injection_logits,
                output: &buffers.injection_weights,
            },
        )?;
    }
    Ok(())
}

/// Keep the original bus alive through this write. Source-dtype product
/// rounding happens before residual addition, matching both precision profiles.
pub fn write(
    ctx: &CudaContext,
    input: &Tensor,
    contribution: &Tensor,
    buffers: &HyperConnectionBuffers,
    output: &Tensor,
) -> Result<()> {
    grouped_mixer(
        ctx,
        GroupedMixerArgs::Write {
            residual: input,
            block: contribution,
            gates: &buffers.injection_weights,
            output,
        },
    )
}

//! Four-stream HC read/write composed exclusively from safe CUDA semantics.
//! Buffers and their GEMM views are allocated before phase preparation.
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::{gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{copy_cuda_to_cuda, matrix_rows};
use apxinf_cuda_new::{
    grouped_mixer, CudaContext, CudaEvent, CudaStream, GroupedMixerArgs,
};
use std::cell::RefCell;

/// Persistent side stream for eager multi-row prefill: the injection GEMM is
/// independent of the down/silu/up/read chain and runs concurrently with it
/// (same shapes, inputs and arithmetic as the serial path).
struct SideOverlap {
    device: usize,
    stream: CudaStream,
    ready: CudaEvent,
    done: CudaEvent,
}

thread_local! {
    static HC_SIDE: RefCell<Option<&'static SideOverlap>> = const { RefCell::new(None) };
}

fn hc_side_overlap(device: usize) -> Result<&'static SideOverlap> {
    HC_SIDE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some(existing) = *slot {
            if existing.device == device {
                return Ok(existing);
            }
        }
        let created = Box::leak(Box::new(SideOverlap {
            device,
            stream: CudaStream::new().map_err(Error::Cuda)?,
            ready: CudaEvent::new(device).map_err(Error::Cuda)?,
            done: CudaEvent::new(device).map_err(Error::Cuda)?,
        }));
        *slot = Some(created);
        Ok(created)
    })
}

const GROUPS: usize = 4;
const HIDDEN: usize = 2048;
const RANK: usize = 256;
pub const EPSILON: f32 = 1e-6;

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
    // Non-verifier decode fuses the InjectionWeights kernel into `write`, so
    // `injection_weights` is not materialised for diagnostics on that path.
    fused_write: bool,
    // Verifier phases never share buffers; this only gates the fused
    // write+next-norm path on the non-verifier decode buffers.
    permit_norm_fusion: bool,
}

struct InjectionRow {
    input: Tensor,
    scratch: Tensor,
    output: Tensor,
}

impl HyperConnectionBuffers {
    pub(super) fn injection_weights_view(&self) -> &Tensor {
        &self.injection_weights
    }

    /// Logits consumed by the fused `write` path in place of materialised
    /// `injection_weights`.
    pub(super) fn injection_logits_view(&self) -> &Tensor {
        &self.injection_logits
    }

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
    /// Non-verifier buffers whose `normalized` storage is prefilled by the
    /// preceding layer's fused write kernel. The norm launch in `read` is
    /// skipped by the caller through `read_prepared`.
    pub(super) fn prepare_adopting(
        ctx: &CudaContext,
        tokens: usize,
        dtype: DType,
        normalized: &Tensor,
    ) -> Result<Self> {
        Self::prepare_with_normalized(ctx, tokens, dtype, false, Some(normalized))
    }

    fn prepare(ctx: &CudaContext, tokens: usize, dtype: DType, verifier: bool) -> Result<Self> {
        Self::prepare_with_normalized(ctx, tokens, dtype, verifier, None)
    }

    fn prepare_with_normalized(
        ctx: &CudaContext,
        tokens: usize,
        dtype: DType,
        verifier: bool,
        adopt: Option<&Tensor>,
    ) -> Result<Self> {
        if tokens == 0 || !matches!(dtype, DType::BF16 | DType::F16) {
            return Err(Error::Contract("invalid Qwen4 HC phase shape or precision"));
        }
        let alloc = |shape: Vec<usize>| ctx.allocate_output(shape.into(), dtype);
        let normalized = match adopt {
            Some(existing) => {
                if existing.dtype() != dtype
                    || existing.shape().dims() != [tokens, GROUPS, HIDDEN]
                {
                    return Err(Error::Contract(
                        "adopted Qwen4 HC normalized shape or precision differs",
                    ));
                }
                existing.clone()
            }
            None => alloc(vec![tokens, GROUPS, HIDDEN])?,
        };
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
            fused_write: !verifier,
            permit_norm_fusion: !verifier,
        })
    }
}

impl HyperConnectionBuffers {
    pub(super) fn normalized(&self) -> &Tensor {
        &self.normalized
    }
    pub(super) fn rms_lanes(&self) -> u32 {
        self.rms_lanes
    }
    /// Point the mixed output at a multi-tile slice (host descriptor only).
    pub(super) fn retarget_mixed(&mut self, mixed: Tensor) -> Result<()> {
        if mixed.shape().dims() != self.mixed.shape().dims()
            || mixed.dtype() != self.mixed.dtype()
        {
            return Err(Error::Contract("retargeted HC mixed shape/dtype mismatch"));
        }
        self.mixed = mixed;
        Ok(())
    }
    /// Point the injection logits at a multi-tile slice (non-verifier only).
    pub(super) fn retarget_injection_logits(&mut self, logits: Tensor) -> Result<()> {
        if !self.injection_rows.is_empty()
            || logits.shape().dims() != self.injection_logits.shape().dims()
            || logits.dtype() != self.injection_logits.dtype()
        {
            return Err(Error::Contract(
                "retargeted HC injection logits shape/dtype mismatch",
            ));
        }
        self.injection_logits = logits;
        Ok(())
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
    read_after_norm(ctx, weights, buffers)
}

/// Same as `read` when the preceding fused write kernel already produced
/// `buffers.normalized` for this input.
pub fn read_prepared(
    ctx: &CudaContext,
    weights: &HyperConnectionWeights,
    buffers: &mut HyperConnectionBuffers,
) -> Result<()> {
    weights.validate()?;
    read_after_norm(ctx, weights, buffers)
}

fn read_mixer_chain(
    ctx: &CudaContext,
    weights: &HyperConnectionWeights,
    buffers: &mut HyperConnectionBuffers,
) -> Result<()> {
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
    Ok(())
}

fn read_after_norm(
    ctx: &CudaContext,
    weights: &HyperConnectionWeights,
    buffers: &mut HyperConnectionBuffers,
) -> Result<()> {
    if let Some(injection) = &weights.injection {
        if buffers.injection_rows.is_empty() {
            let rows = buffers.normalized_matrix.shape().dims()[0];
            if rows > 1 && !apxinf_cuda_new::is_capturing() {
                // Eager multi-row prefill: the injection projection only
                // consumes `normalized_matrix` and writes `injection_logits`,
                // disjoint from every buffer written by the down/silu/up/read
                // chain, so fork it onto a persistent side stream (same shape,
                // inputs and arithmetic as the serial path).
                let side = hc_side_overlap(ctx.device_id())?;
                side.ready.record(ctx.stream()).map_err(Error::Cuda)?;
                side.stream.wait_event(&side.ready).map_err(Error::Cuda)?;
                {
                    let mut args = GemmArgs::new(
                        &buffers.normalized_matrix,
                        injection,
                        &mut buffers.injection_logits,
                    );
                    args.weight_layout = GemmWeightLayout::OutputMajor;
                    args.stream = Some(&side.stream);
                    apxinf_cuda_new::with_scratch_group(2, || gemm(ctx, args))?;
                }
                side.done.record(&side.stream).map_err(Error::Cuda)?;
                apxinf_cuda_new::with_scratch_group(1, || {
                    read_mixer_chain(ctx, weights, buffers)
                })?;
                ctx.stream().wait_event(&side.done).map_err(Error::Cuda)?;
            } else {
                // The injection projection only consumes `normalized_matrix` and
                // writes `injection_logits`, disjoint from every buffer written by
                // the down/silu/up/read chain. During graph capture fork the two
                // independent branches (same host order and arithmetic).
                let captured = apxinf_cuda_new::capture_independent(
                    ctx,
                    buffers,
                    |bufs| {
                        apxinf_cuda_new::with_scratch_group(1, || {
                            read_mixer_chain(ctx, weights, bufs)
                        })
                    },
                    |bufs| {
                        apxinf_cuda_new::with_scratch_group(2, || {
                            project(
                                ctx,
                                &bufs.normalized_matrix,
                                injection,
                                &mut bufs.injection_logits,
                            )
                        })
                    },
                )?;
                if !captured {
                    apxinf_cuda_new::with_scratch_group(1, || {
                        read_mixer_chain(ctx, weights, buffers)
                    })?;
                    apxinf_cuda_new::with_scratch_group(2, || {
                        project(
                            ctx,
                            &buffers.normalized_matrix,
                            injection,
                            &mut buffers.injection_logits,
                        )
                    })?;
                }
            }
        } else {
            read_mixer_chain(ctx, weights, buffers)?;
            for row in &mut buffers.injection_rows {
                project(ctx, &row.input, injection, &mut row.scratch)?;
                copy_cuda_to_cuda(ctx, &row.scratch, &row.output)?;
            }
        }
        if buffers.fused_write {
            // InjectionWeights is fused into `write`.
        } else {
            grouped_mixer(
                ctx,
                GroupedMixerArgs::InjectionWeights {
                    input: &buffers.injection_logits,
                    output: &buffers.injection_weights,
                },
            )?;
        }
    } else {
        read_mixer_chain(ctx, weights, buffers)?;
        // Final read mixer has no injection; keep `write` on the plain path.
        buffers.fused_write = false;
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
    if buffers.fused_write {
        return grouped_mixer(
            ctx,
            GroupedMixerArgs::WriteWithInjectionLogits {
                residual: input,
                block: contribution,
                logits: &buffers.injection_logits,
                output,
            },
        );
    }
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

/// Non-verifier `write` that also emits the ordered RMS norm of the written
/// output for the following HC read (which then uses `read_prepared`).
#[allow(clippy::too_many_arguments)]
pub fn write_with_norm(
    ctx: &CudaContext,
    input: &Tensor,
    contribution: &Tensor,
    buffers: &HyperConnectionBuffers,
    output: &Tensor,
    next_gamma: &Tensor,
    normalized_next: &Tensor,
    epsilon: f32,
    lanes: u32,
) -> Result<()> {
    if !buffers.fused_write || !buffers.permit_norm_fusion {
        return Err(Error::Contract(
            "fused HC write+norm requires non-verifier decode buffers",
        ));
    }
    grouped_mixer(
        ctx,
        GroupedMixerArgs::WriteWithInjectionLogitsAndNorm {
            residual: input,
            block: contribution,
            logits: &buffers.injection_logits,
            next_gamma,
            output,
            normalized_next,
            epsilon,
            lanes,
        },
    )
}

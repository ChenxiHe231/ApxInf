//! Fixed group mixer arithmetic with explicit low-precision round boundaries.
//! Projections remain ordinary GEMM semantics; this API owns only group-local
//! normalization, gating and broadcast/reduction arithmetic.
use crate::ffi::abi::{grouped_mixer as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext};
use apxinf_core::{DType, Result, Tensor};

pub(crate) const DOC_IDS: &[&str] = &[
    "GroupedRmsNorm",
    "GroupedRmsNormOrdered",
    "GroupScaledSilu",
    "SigmoidGroupMean",
    "GroupInjectionWeights",
    "GroupResidualWrite",
    "SignedSqrtDotGate",
];

pub enum GroupedMixerArgs<'a> {
    /// Key/query `[tokens, groups, cols]`, shared value `[tokens, cols]`.
    /// Round product, dot sum, division by sqrt(cols), signed sqrt,
    /// sigmoid and final broadcast product to the input dtype in that order.
    SignedSqrtDotGate {
        key: &'a Tensor,
        query: &'a Tensor,
        value: &'a Tensor,
        output: &'a Tensor,
    },
    /// Signed square-root dot gate with source-ordered FP32 accumulation.
    /// The last dimension is 2048 and the reduction width is explicit.
    SignedSqrtDotGateOrdered {
        key: &'a Tensor,
        query: &'a Tensor,
        value: &'a Tensor,
        output: &'a Tensor,
        lanes: u32,
    },
    /// `[tokens, groups, cols]`, distinct gamma `[groups, cols]`. Statistics
    /// and `(1 + gamma)` multiplication are FP32, followed by one dtype cast.
    RmsNorm {
        input: &'a Tensor,
        gamma: &'a Tensor,
        output: &'a Tensor,
        epsilon: f32,
    },
    /// Fixed FP32 four-accumulator reduction, one 128-lane tree per row.
    /// Batch-invariant rounding for `[tokens, groups, 2048]`; each group
    /// retains its own zero-centered gamma. Other column counts reject.
    RmsNormOrdered {
        input: &'a Tensor,
        gamma: &'a Tensor,
        output: &'a Tensor,
        epsilon: f32,
    },
    /// Same rounding as the ordered RMS norm with an explicit reduction
    /// width. Valid lane counts are 32, 64, 128, 256 and 512.
    RmsNormOrderedWithLanes {
        input: &'a Tensor,
        gamma: &'a Tensor,
        output: &'a Tensor,
        epsilon: f32,
        lanes: u32,
    },
    /// For rank-2 input: `T(silu(T(input / groups)))`.
    ScaledSilu {
        input: &'a Tensor,
        groups: usize,
        output: &'a Tensor,
    },
    /// `T(mean_groups(T(T(sigmoid(logits)) * normalized)))` over rank-3
    /// operands; the sum/mean uses FP32 after the dtype-rounded product.
    Read {
        normalized: &'a Tensor,
        logits: &'a Tensor,
        output: &'a Tensor,
    },
    /// Rank-2 `[tokens, groups]`: `T(2 * T(sigmoid(T(input / groups))))`.
    InjectionWeights {
        input: &'a Tensor,
        output: &'a Tensor,
    },
    /// `T(residual + T(block[:,None,:] * gates[:,:,None]))`.
    /// Residual is rank-3, block rank-2 and gates `[tokens, groups]`.
    Write {
        residual: &'a Tensor,
        block: &'a Tensor,
        gates: &'a Tensor,
        output: &'a Tensor,
    },
    /// `Write` fused with `InjectionWeights`: `logits` is `[tokens, groups]`.
    WriteWithInjectionLogits {
        residual: &'a Tensor,
        block: &'a Tensor,
        logits: &'a Tensor,
        output: &'a Tensor,
    },
    /// `Write` fused with the unit-normalized `Read` gate: `logits` is
    /// `[tokens, groups]`, the gate is the rounded group mean of rounded
    /// sigmoids, and residual/block follow `Write`.
    WriteWithSharedLogits {
        residual: &'a Tensor,
        block: &'a Tensor,
        logits: &'a Tensor,
        output: &'a Tensor,
    },
    /// `WriteWithInjectionLogits` followed by the ordered RMS norm of its
    /// written output, with the next read's `next_gamma` and reduction width.
    WriteWithInjectionLogitsAndNorm {
        residual: &'a Tensor,
        block: &'a Tensor,
        logits: &'a Tensor,
        next_gamma: &'a Tensor,
        output: &'a Tensor,
        normalized_next: &'a Tensor,
        epsilon: f32,
        lanes: u32,
    },
    /// `T(T(silu(T(input / groups))) * auxiliary)` over equal rank-2 shapes.
    ScaledSiluMultiply {
        input: &'a Tensor,
        auxiliary: &'a Tensor,
        groups: usize,
        output: &'a Tensor,
    },
}

/// All operands share BF16/F16 dtype and the context device. Output is
/// preallocated and must not overlap a read-only input. Enqueue is allocation,
/// synchronization and tuning free at the device level and is capture-safe.
pub fn grouped_mixer(ctx: &CudaContext, args: GroupedMixerArgs<'_>) -> Result<()> {
    let reduction_lanes = match &args {
        GroupedMixerArgs::RmsNormOrderedWithLanes { lanes, .. }
        | GroupedMixerArgs::SignedSqrtDotGateOrdered { lanes, .. }
        | GroupedMixerArgs::WriteWithInjectionLogitsAndNorm { lanes, .. } => {
            if !matches!(*lanes, 32 | 64 | 128 | 256 | 512) {
                return Err(invalid("unsupported ordered grouped reduction width"));
            }
            *lanes
        }
        _ => 0,
    };
    let next_gamma_tensor = match &args {
        GroupedMixerArgs::WriteWithInjectionLogitsAndNorm { next_gamma, .. } => Some(*next_gamma),
        _ => None,
    };
    let normalized_next_tensor = match &args {
        GroupedMixerArgs::WriteWithInjectionLogitsAndNorm { normalized_next, .. } => {
            Some(*normalized_next)
        }
        _ => None,
    };
    let (operation, input, auxiliary, weight, output, groups, epsilon) = match args {
        GroupedMixerArgs::SignedSqrtDotGate {
            key,
            query,
            value,
            output,
        }
        | GroupedMixerArgs::SignedSqrtDotGateOrdered {
            key,
            query,
            value,
            output,
            ..
        } => {
            let s = key.shape().dims();
            if s.len() != 3
                || (reduction_lanes != 0 && s[2] != 2048)
                || query.shape().dims() != s
                || output.shape().dims() != s
                || value.shape().dims() != [s[0], s[2]]
            {
                return Err(invalid("invalid signed sqrt dot gate shapes"));
            }
            (5, key, Some(query), Some(value), output, s[1], 1e-6)
        }
        GroupedMixerArgs::RmsNorm {
            input,
            gamma,
            output,
            epsilon,
        } => {
            let s = input.shape().dims();
            if s.len() != 3
                || gamma.shape().dims() != [s[1], s[2]]
                || output.shape().dims() != s
                || !(epsilon.is_finite() && epsilon > 0.0)
            {
                return Err(invalid("invalid grouped RMS norm geometry or epsilon"));
            }
            (0, input, None, Some(gamma), output, s[1], epsilon)
        }
        GroupedMixerArgs::RmsNormOrdered {
            input,
            gamma,
            output,
            epsilon,
        }
        | GroupedMixerArgs::RmsNormOrderedWithLanes {
            input,
            gamma,
            output,
            epsilon,
            ..
        } => {
            let s = input.shape().dims();
            if s.len() != 3
                || s[2] != 2048
                || gamma.shape().dims() != [s[1], s[2]]
                || output.shape().dims() != s
                || !(epsilon.is_finite() && epsilon > 0.0)
            {
                return Err(invalid(
                    "invalid ordered grouped RMS norm geometry or epsilon",
                ));
            }
            (6, input, None, Some(gamma), output, s[1], epsilon)
        }
        GroupedMixerArgs::ScaledSilu {
            input,
            groups,
            output,
        } => {
            if input.ndim() != 2 || output.shape() != input.shape() {
                return Err(invalid("scaled SiLU requires equal rank-2 shapes"));
            }
            (1, input, None, None, output, groups, 0.0)
        }
        GroupedMixerArgs::Read {
            normalized,
            logits,
            output,
        } => {
            let s = normalized.shape().dims();
            if s.len() != 3 || logits.shape().dims() != s || output.shape().dims() != [s[0], s[2]] {
                return Err(invalid("invalid sigmoid group mean shapes"));
            }
            (2, normalized, Some(logits), None, output, s[1], 0.0)
        }
        GroupedMixerArgs::InjectionWeights { input, output } => {
            let s = input.shape().dims();
            if s.len() != 2 || output.shape() != input.shape() {
                return Err(invalid("injection weights require equal rank-2 shapes"));
            }
            (3, input, None, None, output, s[1], 0.0)
        }
        GroupedMixerArgs::Write {
            residual,
            block,
            gates,
            output,
        } => {
            let s = residual.shape().dims();
            if s.len() != 3
                || block.shape().dims() != [s[0], s[2]]
                || gates.shape().dims() != [s[0], s[1]]
                || output.shape().dims() != s
            {
                return Err(invalid("invalid grouped residual write shapes"));
            }
            (4, residual, Some(block), Some(gates), output, s[1], 0.0)
        }
        GroupedMixerArgs::WriteWithInjectionLogits {
            residual,
            block,
            logits,
            output,
        } => {
            let s = residual.shape().dims();
            if s.len() != 3
                || block.shape().dims() != [s[0], s[2]]
                || logits.shape().dims() != [s[0], s[1]]
                || output.shape().dims() != s
            {
                return Err(invalid("invalid grouped residual write shapes"));
            }
            (7, residual, Some(block), Some(logits), output, s[1], 0.0)
        }
        GroupedMixerArgs::WriteWithSharedLogits {
            residual,
            block,
            logits,
            output,
        } => {
            let s = residual.shape().dims();
            if s.len() != 3
                || block.shape().dims() != [s[0], s[2]]
                || logits.shape().dims() != [s[0], s[1]]
                || output.shape().dims() != s
            {
                return Err(invalid("invalid grouped residual write shapes"));
            }
            (8, residual, Some(block), Some(logits), output, s[1], 0.0)
        }
        GroupedMixerArgs::WriteWithInjectionLogitsAndNorm {
            residual,
            block,
            logits,
            output,
            epsilon,
            ..
        } => {
            let s = residual.shape().dims();
            let g = next_gamma_tensor.map(|t| t.shape().dims().to_vec());
            let n = normalized_next_tensor.map(|t| t.shape().dims().to_vec());
            if s.len() != 3
                || s[2] != 2048
                || block.shape().dims() != [s[0], s[2]]
                || logits.shape().dims() != [s[0], s[1]]
                || output.shape().dims() != s
                || g.as_deref() != Some(&[s[1], s[2]][..])
                || n.as_deref() != Some(&s[..])
                || !(epsilon.is_finite() && epsilon > 0.0)
            {
                return Err(invalid("invalid grouped residual write/norm shapes"));
            }
            (10, residual, Some(block), Some(logits), output, s[1], epsilon)
        }
        GroupedMixerArgs::ScaledSiluMultiply {
            input,
            auxiliary,
            groups,
            output,
        } => {
            if input.ndim() != 2
                || auxiliary.shape() != input.shape()
                || output.shape() != input.shape()
            {
                return Err(invalid("scaled SiLU multiply requires equal rank-2 shapes"));
            }
            (9, input, Some(auxiliary), None, output, groups, 0.0)
        }
    };
    let dims = input.shape().dims();
    let (tokens, cols) = (dims[0], dims[dims.len() - 1]);
    if tokens == 0
        || cols == 0
        || groups == 0
        || groups > 32
        || tokens > i32::MAX as usize / groups
        || cols > i32::MAX as usize / groups
        || !matches!(input.dtype(), DType::F16 | DType::BF16)
    {
        return Err(invalid("grouped mixer geometry or dtype is unsupported"));
    }
    let dt = input.dtype();
    let inp = tensor_storage(ctx, input, dt, dims)?;
    let out = tensor_storage(ctx, output, dt, output.shape().dims())?;
    let aux = auxiliary
        .map(|t| tensor_storage(ctx, t, dt, t.shape().dims()))
        .transpose()?;
    let w = weight
        .map(|t| tensor_storage(ctx, t, dt, t.shape().dims()))
        .transpose()?;
    let ng = next_gamma_tensor
        .map(|t| tensor_storage(ctx, t, dt, t.shape().dims()))
        .transpose()?;
    let nn = normalized_next_tensor
        .map(|t| tensor_storage(ctx, t, dt, t.shape().dims()))
        .transpose()?;
    let out_start = out.ptr() as usize;
    let out_end = out_start
        .checked_add(output.size_in_bytes())
        .ok_or_else(|| invalid("grouped mixer output address overflow"))?;
    let disjoint = |buffer: &CudaBuffer, tensor: &Tensor| -> Result<()> {
        let start = buffer.ptr() as usize;
        let end = start
            .checked_add(tensor.size_in_bytes())
            .ok_or_else(|| invalid("grouped mixer input address overflow"))?;
        if out_start < end && start < out_end {
            return Err(invalid("grouped mixer output overlaps a read-only input"));
        }
        Ok(())
    };
    disjoint(&inp, input)?;
    if let (Some(buffer), Some(tensor)) = (&aux, auxiliary) {
        disjoint(buffer, tensor)?;
    }
    if let (Some(buffer), Some(tensor)) = (&w, weight) {
        disjoint(buffer, tensor)?;
    }
    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        operation,
        dtype: dtype(dt)?,
        reserved: reduction_lanes,
        tokens: tokens as i64,
        groups: groups as i64,
        cols: cols as i64,
    };
    let bindings = abi::Bindings {
        input: inp.ptr(),
        auxiliary: aux.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
        weight: w.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
        output: out.ptr(),
        stream: ctx.stream().handle(),
        epsilon,
        next_gamma: ng.as_ref().map_or(std::ptr::null(), |b| b.ptr() as *const _),
        normalized_next: nn
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.ptr() as *mut _),
    };
    unsafe {
        status::check(abi::apxinf_grouped_mixer_launch(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

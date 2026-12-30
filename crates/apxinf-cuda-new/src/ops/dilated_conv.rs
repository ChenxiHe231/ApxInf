//! Four-tap, dilation-three causal depthwise convolution followed by SiLU.
use crate::ffi::abi::{dilated_conv as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::CudaContext;
use apxinf_core::{DType, Result, Tensor};

pub(crate) const DOC_IDS: &[&str] = &["DilatedCausalConv4"];

pub struct DilatedCausalConv4Args<'a> {
    /// `[tokens, channels]` in BF16/F16.
    pub input: &'a Tensor,
    /// Exactly nine prior rows, oldest first. Read-only; no implicit commit.
    pub history: &'a Tensor,
    /// `[channels, 4]`, tap order matches cross-correlation/Conv1d.
    pub weight: &'a Tensor,
    pub output: &'a Tensor,
}

/// Preallocated, allocation/tuning/synchronization-free enqueue. Each convolution
/// result is rounded to input dtype before SiLU, followed by the output cast.
/// Output must be disjoint from input/history/weight. Changing accepted history
/// and speculative rollback are caller-owned device state operations.
pub fn dilated_causal_conv4(ctx: &CudaContext, args: DilatedCausalConv4Args<'_>) -> Result<()> {
    let dims = args.input.shape().dims();
    if dims.len() != 2
        || dims[0] == 0
        || dims[0] > i32::MAX as usize
        || dims[1] == 0
        || dims[1] > i32::MAX as usize / 9
        || args.output.shape().dims() != dims
        || args.history.shape().dims() != [9, dims[1]]
        || args.weight.shape().dims() != [dims[1], 4]
        || !matches!(args.input.dtype(), DType::F16 | DType::BF16)
    {
        return Err(invalid(
            "invalid four-tap dilated causal convolution shape or dtype",
        ));
    }
    let dt = args.input.dtype();
    let input = tensor_storage(ctx, args.input, dt, dims)?;
    let history = tensor_storage(ctx, args.history, dt, &[9, dims[1]])?;
    let weight = tensor_storage(ctx, args.weight, dt, &[dims[1], 4])?;
    let output = tensor_storage(ctx, args.output, dt, dims)?;
    let start = output.ptr() as usize;
    let end = start
        .checked_add(args.output.size_in_bytes())
        .ok_or_else(|| invalid("convolution output range overflow"))?;
    for (storage, tensor) in [
        (&input, args.input),
        (&history, args.history),
        (&weight, args.weight),
    ] {
        let read = storage.ptr() as usize;
        let read_end = read
            .checked_add(tensor.size_in_bytes())
            .ok_or_else(|| invalid("convolution input range overflow"))?;
        if start < read_end && read < end {
            return Err(invalid("convolution output overlaps a read-only input"));
        }
    }
    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        dtype: dtype(dt)?,
        tokens: dims[0] as i64,
        channels: dims[1] as i64,
    };
    let bindings = abi::Bindings {
        input: input.ptr(),
        history: history.ptr(),
        weight: weight.ptr(),
        output: output.ptr(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_dilated_conv_launch(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

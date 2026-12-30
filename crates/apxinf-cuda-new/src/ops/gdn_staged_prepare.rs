//! Source-rounded convolution/gates with FP32 Q/K and read-only state proposal.
use crate::ffi::abi::{gdn_staged_prepare as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext};
use apxinf_core::{DType, Result, Tensor};
pub(crate) const DOC_IDS: &[&str] = &["GdnStagedPrepare"];

/// Separate normalized Q/K layout for readonly-source verifier recurrence.
pub struct GdnRecurrentVerifyArgs<'a> {
    pub source: &'a Tensor,
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub gate_log: &'a Tensor,
    pub beta: &'a Tensor,
    pub state: &'a Tensor,
    pub output: &'a Tensor,
    pub checkpoints: &'a Tensor,
}

/// K16/V32/D128 verifier for 1..=8 sequence-major rows. Q/K are normalized
/// FP32; V/output retain BF16 or F16. Source/state are FP32 [32,128,128].
/// Checkpoints are FP32 [tokens,32,128,128]: only the first T-1 are written,
/// and the final proposed state goes to `state`. No accepted state is changed.
/// This extends the existing fused-BF16 readonly-source verifier's storage
/// policy without rounding Q/K to BF16. Every destination must be disjoint
/// from all other operands; all resources are retained during Graph capture.
pub fn gdn_recurrent_verify_separate(
    ctx: &CudaContext,
    args: GdnRecurrentVerifyArgs<'_>,
) -> Result<()> {
    recurrent_separate(
        ctx,
        GdnRecurrentScanArgs {
            source: args.source,
            query: args.query,
            key: args.key,
            value: args.value,
            gate_log: args.gate_log,
            beta: args.beta,
            state: args.state,
            output: args.output,
            checkpoints: Some(args.checkpoints),
        },
        false,
        false,
    )
}

/// Read-only FP32 committed state and explicit scan proposals. Q/K remain
/// FP32; V/output retain BF16/F16. Optional checkpoints use the verifier's
/// T-1-prefix policy, with the final checkpoint slot left untouched.
pub struct GdnRecurrentScanArgs<'a> {
    pub source: &'a Tensor,
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub gate_log: &'a Tensor,
    pub beta: &'a Tensor,
    pub state: &'a Tensor,
    pub output: &'a Tensor,
    pub checkpoints: Option<&'a Tensor>,
}

/// Source-order FP32 scan, K16/V32/D128, tokens1..=32768. With checkpoints,
/// tokens1..=8. No initial-state copy or per-token launch is required. Scalar,
/// chunked and verifier calls use identical FP32 state update arithmetic.
/// Destinations must be disjoint; captured graphs retain all operand storage.
pub fn gdn_recurrent_scan_separate(
    ctx: &CudaContext,
    args: GdnRecurrentScanArgs<'_>,
) -> Result<()> {
    recurrent_separate(ctx, args, true, false)
}

/// Scalar (one-row) source-order scan that writes the new state back into
/// `source` (`args.state` must alias `args.source`). The kernel reads each
/// thread's state elements before writing them, so in-place is exact.
pub fn gdn_recurrent_scan_in_place(
    ctx: &CudaContext,
    args: GdnRecurrentScanArgs<'_>,
) -> Result<()> {
    if args.checkpoints.is_some() || args.value.shape().dims().first() != Some(&1) {
        return Err(invalid(
            "in-place GDN scan requires one token without checkpoints",
        ));
    }
    recurrent_separate(ctx, args, true, true)
}

fn recurrent_separate(
    ctx: &CudaContext,
    args: GdnRecurrentScanArgs<'_>,
    source_order: bool,
    allow_in_place: bool,
) -> Result<()> {
    let shape = args.value.shape().dims();
    let dt = args.value.dtype();
    if shape.len() != 3
        || shape[1..] != [32, 128]
        || !(1..=if args.checkpoints.is_some() { 8 } else { 32768 }).contains(&shape[0])
        || !matches!(dt, DType::BF16 | DType::F16)
    {
        return Err(invalid("invalid separate GDN verifier value shape/dtype"));
    }
    let rows = shape[0];
    let get = |tensor, dt, shape: &[usize]| tensor_storage(ctx, tensor, dt, shape);
    let source = get(args.source, DType::F32, &[32, 128, 128])?;
    let query = get(args.query, DType::F32, &[rows, 16, 128])?;
    let key = get(args.key, DType::F32, &[rows, 16, 128])?;
    let value = get(args.value, dt, shape)?;
    let gate_log = get(args.gate_log, DType::F32, &[rows, 32])?;
    let beta = get(args.beta, DType::F32, &[rows, 32])?;
    let state = get(args.state, DType::F32, &[32, 128, 128])?;
    if allow_in_place && (rows != 1 || state.ptr() != source.ptr()) {
        return Err(invalid(
            "in-place GDN scan requires one token and state aliasing source",
        ));
    }
    let output = get(args.output, dt, shape)?;
    let checkpoints = args
        .checkpoints
        .map(|t| get(t, DType::F32, &[rows, 32, 128, 128]))
        .transpose()?;
    for buffer in [&source, &state].into_iter().chain(checkpoints.iter()) {
        if buffer.ptr() as usize % 16 != 0 {
            return Err(invalid(
                "separate GDN verifier state requires16-byte alignment",
            ));
        }
    }
    let reads = [
        (&source, args.source),
        (&query, args.query),
        (&key, args.key),
        (&value, args.value),
        (&gate_log, args.gate_log),
        (&beta, args.beta),
    ];
    let writes = [
        Some((&state, args.state)),
        Some((&output, args.output)),
        checkpoints.as_ref().zip(args.checkpoints),
    ];
    let range = |buffer: &CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
        let start = buffer.ptr() as usize;
        Ok((
            start,
            start
                .checked_add(tensor.size_in_bytes())
                .ok_or_else(|| invalid("separate GDN verifier address overflow"))?,
        ))
    };
    for (i, destination) in writes.iter().enumerate() {
        let Some((buffer, tensor)) = destination else {
            continue;
        };
        let (start, end) = range(buffer, tensor)?;
        for (other, tensor) in reads.iter().chain(writes[..i].iter().flatten()) {
            if allow_in_place && i == 0 && other.ptr() == source.ptr() {
                continue;
            }
            let (lo, hi) = range(other, tensor)?;
            if start < hi && lo < end {
                return Err(invalid(
                    "separate GDN verifier destination overlaps another operand",
                ));
            }
        }
    }
    if crate::workspace::is_capturing() {
        let buffers = reads
            .iter()
            .chain(writes.iter().flatten())
            .map(|(buffer, _)| buffer.retained_for_execution())
            .collect::<Vec<_>>();
        crate::workspace::retain_resource(&std::rc::Rc::new(buffers));
    }
    let spec = abi::Spec {
        version: 1,
        dtype: dtype(dt)?,
        tokens: rows as i64,
    };
    let bindings = abi::VerifyBindings {
        source: source.ptr().cast(),
        query: query.ptr().cast(),
        key: key.ptr().cast(),
        value: value.ptr(),
        gate_log: gate_log.ptr().cast(),
        beta: beta.ptr().cast(),
        state: state.ptr().cast(),
        output: output.ptr(),
        checkpoints: checkpoints
            .as_ref()
            .map_or(std::ptr::null_mut(), |t| t.ptr().cast()),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(if source_order {
            abi::apxinf_gdn_recurrent_scan_f32_qk(ctx.runtime(), &spec, &bindings)
        } else {
            abi::apxinf_gdn_recurrent_verify_f32_qk(ctx.runtime(), &spec, &bindings)
        })
    }
}

pub struct GdnStagedPrepareArgs<'a> {
    pub qkv: &'a Tensor,
    pub conv_weight: &'a Tensor,
    pub history: &'a Tensor,
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub a_log: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub gate_log: &'a Tensor,
    pub beta: &'a Tensor,
    pub proposed_history: &'a Tensor,
}

/// QKV is T `[tokens,8192]`, with K16/V32/D128 and a four-tap depthwise
/// convolution. History/proposal are T `[4,8192]` in chronological order.
/// Query/key are L2-normalized FP32 `[tokens,16,128]`, with epsilon1e-6;
/// query scaling remains the recurrent consumer's responsibility. Value is
/// T `[tokens,32,128]`. A/B are T `[tokens,32]`; A_log/dt_bias T `[32]`.
/// Gate log and beta are FP32 `[tokens,32]`, with beta rounded through T.
/// Convolution rounds to T before SiLU and once more after SiLU.
///
/// Reads never alias any output. The caller publishes accepted history
/// explicitly; enqueue does not advance position or alter the old history.
/// All buffers are preallocated and device work is asynchronous/capture-safe.
pub fn gdn_staged_prepare(ctx: &CudaContext, args: GdnStagedPrepareArgs<'_>) -> Result<()> {
    staged_prepare(ctx, args, false, false)
}

/// Retains all source profile rounding boundaries while matching the source
/// vectorized FP32 Q/K normalization reduction. Other preparation is identical.
pub fn gdn_staged_prepare_source_order(
    ctx: &CudaContext,
    args: GdnStagedPrepareArgs<'_>,
) -> Result<()> {
    staged_prepare(ctx, args, true, false)
}

/// Scalar (one-row) source-order preparation that shifts `history` in place
/// (`args.proposed_history` must alias `args.history`). Each thread reads its
/// history taps before writing the shifted rows, so in-place is exact.
pub fn gdn_staged_prepare_source_order_in_place(
    ctx: &CudaContext,
    args: GdnStagedPrepareArgs<'_>,
) -> Result<()> {
    staged_prepare(ctx, args, true, true)
}

fn staged_prepare(
    ctx: &CudaContext,
    args: GdnStagedPrepareArgs<'_>,
    source_order: bool,
    allow_in_place: bool,
) -> Result<()> {
    let shape = args.qkv.shape().dims();
    let dt = args.qkv.dtype();
    if shape.len() != 2
        || shape[1] != 8192
        || !(1..=32768).contains(&shape[0])
        || !matches!(dt, DType::BF16 | DType::F16)
    {
        return Err(invalid("invalid staged GDN QKV shape/dtype"));
    }
    let rows = shape[0];
    let get = |tensor, dt, shape: &[usize]| tensor_storage(ctx, tensor, dt, shape);
    let qkv = get(args.qkv, dt, &[rows, 8192])?;
    let conv = get(args.conv_weight, dt, &[8192, 4])?;
    let history = get(args.history, dt, &[4, 8192])?;
    let a = get(args.a, dt, &[rows, 32])?;
    let b = get(args.b, dt, &[rows, 32])?;
    let a_log = get(args.a_log, dt, &[32])?;
    let dt_bias = get(args.dt_bias, dt, &[32])?;
    let query = get(args.query, DType::F32, &[rows, 16, 128])?;
    let key = get(args.key, DType::F32, &[rows, 16, 128])?;
    let value = get(args.value, dt, &[rows, 32, 128])?;
    let gate_log = get(args.gate_log, DType::F32, &[rows, 32])?;
    let beta = get(args.beta, DType::F32, &[rows, 32])?;
    let proposal = get(args.proposed_history, dt, &[4, 8192])?;
    if allow_in_place && (rows != 1 || proposal.ptr() != history.ptr()) {
        return Err(invalid(
            "in-place GDN prepare requires one token and history aliasing proposal",
        ));
    }
    let reads = [
        (&qkv, args.qkv),
        (&conv, args.conv_weight),
        (&history, args.history),
        (&a, args.a),
        (&b, args.b),
        (&a_log, args.a_log),
        (&dt_bias, args.dt_bias),
    ];
    let writes = [
        (&query, args.query),
        (&key, args.key),
        (&value, args.value),
        (&gate_log, args.gate_log),
        (&beta, args.beta),
        (&proposal, args.proposed_history),
    ];
    let range = |buffer: &CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
        let begin = buffer.ptr() as usize;
        Ok((
            begin,
            begin
                .checked_add(tensor.size_in_bytes())
                .ok_or_else(|| invalid("staged GDN buffer range overflow"))?,
        ))
    };
    for (i, (output, tensor)) in writes.iter().enumerate() {
        let (start, end) = range(output, tensor)?;
        for (input, tensor) in reads.iter().chain(writes[..i].iter()) {
            if allow_in_place && i == 5 && input.ptr() == history.ptr() {
                continue;
            }
            let (other_start, other_end) = range(input, tensor)?;
            if start < other_end && other_start < end {
                return Err(invalid("staged GDN outputs overlap another operand"));
            }
        }
    }
    if crate::workspace::is_capturing() {
        let buffers = reads
            .iter()
            .chain(writes.iter())
            .map(|(buffer, _)| buffer.retained_for_execution())
            .collect::<Vec<_>>();
        crate::workspace::retain_resource(&std::rc::Rc::new(buffers));
    }
    let spec = abi::Spec {
        version: 1,
        dtype: dtype(dt)?,
        tokens: rows as i64,
    };
    let bindings = abi::Bindings {
        qkv: qkv.ptr(),
        conv_weight: conv.ptr(),
        history: history.ptr(),
        a: a.ptr(),
        b: b.ptr(),
        a_log: a_log.ptr(),
        dt_bias: dt_bias.ptr(),
        query: query.ptr().cast(),
        key: key.ptr().cast(),
        value: value.ptr(),
        gate_log: gate_log.ptr().cast(),
        beta: beta.ptr().cast(),
        proposed_history: proposal.ptr(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(if source_order {
            abi::apxinf_gdn_staged_prepare_source_order(ctx.runtime(), &spec, &bindings)
        } else {
            abi::apxinf_gdn_staged_prepare(ctx.runtime(), &spec, &bindings)
        })
    }
}

//! Prepared dense routed experts with canonical stacked profile weights.
use super::RoutedMoeConfig;
use crate::ffi::abi::{moe_dense as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{DType, Error, Result, Tensor};
use std::{ffi::c_void, ptr::NonNull, rc::Rc, sync::Arc};

pub(crate) const DOC_IDS: &[&str] = &["DenseRoutedMoe"];

pub struct PreparedDenseRoutedMoeArgs<'a> {
    pub config: RoutedMoeConfig,
    pub input: &'a Tensor,
    pub expert_ids: &'a Tensor,
    pub expert_weights: &'a Tensor,
    /// Canonical `[256,1024,2048]`, gate then up.
    pub gate_up_weight: &'a Tensor,
    pub down_weight: &'a Tensor,
    pub output: &'a Tensor,
    /// Sticky I32 `[1]`: invalid IDs/duplicates/nonfinite or negative weights OR1.
    /// The caller clears it at the request boundary and checks it before commit.
    pub error_flags: &'a Tensor,
}
struct Execution {
    raw: NonNull<c_void>,
    stream: Arc<CudaStream>,
    _storage: Vec<CudaBuffer>,
}
impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.set_current_device();
        let _ = self.stream.synchronize();
        unsafe {
            let _ = abi::apxinf_moe_dense_destroy(self.raw.as_ptr());
        }
    }
}
pub struct PreparedDenseRoutedMoe {
    execution: Rc<Execution>,
}
impl PreparedDenseRoutedMoe {
    pub const fn available() -> bool {
        cfg!(apxinf_dense_moe_aot)
    }
    /// SM110, E256/top8/H2048/I512 and1..=128 rows, matching BF16/F16 operands.
    /// Activations and weights stay unquantized. Linear outputs, SiLU, product,
    /// per-route weighted output and expert-ID-ordered partial sums round to
    /// the profile. No repacked weight copy or tuning is required.
    pub fn new(ctx: &CudaContext, args: PreparedDenseRoutedMoeArgs<'_>) -> Result<Self> {
        if !Self::available() {
            return Err(Error::UnsupportedOp("dense routed MoE AOT unavailable"));
        }
        if !crate::workspace::may_prepare_native_resources() {
            return Err(invalid("prepare dense MoE outside capture/hot traversal"));
        }
        args.config.validate()?;
        let shape = args.input.shape().dims();
        let dt = args.input.dtype();
        if shape.len() != 2
            || shape[1] != 2048
            || !(1..=128).contains(&shape[0])
            || args.config.experts != 256
            || args.config.top_k != 8
            || !args.config.renormalize
            || !matches!(dt, DType::BF16 | DType::F16)
        {
            return Err(invalid("invalid dense routed MoE geometry/profile"));
        }
        let rows = shape[0];
        let get = |t, dt, shape: &[usize]| tensor_storage(ctx, t, dt, shape);
        let input = get(args.input, dt, shape)?;
        let ids = get(args.expert_ids, DType::I32, &[rows, 8])?;
        let weights = get(args.expert_weights, DType::F32, &[rows, 8])?;
        let gate_up = get(args.gate_up_weight, dt, &[256, 1024, 2048])?;
        let down = get(args.down_weight, dt, &[256, 2048, 512])?;
        let output = get(args.output, dt, shape)?;
        let flags = get(args.error_flags, DType::I32, &[1])?;
        let reads = [
            (&input, args.input),
            (&ids, args.expert_ids),
            (&weights, args.expert_weights),
            (&gate_up, args.gate_up_weight),
            (&down, args.down_weight),
        ];
        let writes = [(&output, args.output), (&flags, args.error_flags)];
        let range = |b: &CudaBuffer, t: &Tensor| -> Result<(usize, usize)> {
            let start = b.ptr() as usize;
            Ok((
                start,
                start
                    .checked_add(t.size_in_bytes())
                    .ok_or_else(|| invalid("dense MoE address overflow"))?,
            ))
        };
        for (i, (b, t)) in writes.iter().enumerate() {
            let (lo, hi) = range(b, t)?;
            for (b, t) in reads.iter().chain(writes[..i].iter()) {
                let (start, end) = range(b, t)?;
                if lo < end && start < hi {
                    return Err(invalid("dense MoE destination overlaps another operand"));
                }
            }
        }
        let spec = abi::Spec {
            version: 1,
            dtype: dtype(dt)?,
            tokens: rows as u32,
            experts: 256,
            top_k: 8,
            hidden: 2048,
            intermediate: 512,
        };
        let mut bytes = 0;
        unsafe {
            status::check(abi::apxinf_moe_dense_workspace_size(&spec, &mut bytes))?;
        }
        let workspace = CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
        let bindings = abi::Bindings {
            input: input.ptr(),
            expert_ids: ids.ptr().cast(),
            expert_weights: weights.ptr().cast(),
            gate_up_weight: gate_up.ptr(),
            down_weight: down.ptr(),
            output: output.ptr(),
            error_flags: flags.ptr().cast(),
            workspace: workspace.ptr(),
            workspace_bytes: workspace.len(),
            stream: ctx.stream().handle(),
        };
        let mut raw = std::ptr::null_mut();
        unsafe {
            status::check(abi::apxinf_moe_dense_prepare(
                ctx.runtime(),
                &spec,
                &bindings,
                &mut raw,
            ))?;
        }
        let raw = NonNull::new(raw)
            .ok_or_else(|| invalid("dense MoE prepare returned null execution"))?;
        Ok(Self {
            execution: Rc::new(Execution {
                raw,
                stream: ctx.shared_stream(),
                _storage: vec![input, ids, weights, gate_up, down, output, flags, workspace]
                    .iter()
                    .map(CudaBuffer::retained_for_execution)
                    .collect(),
            }),
        })
    }
    pub fn enqueue(&self, ctx: &CudaContext) -> Result<()> {
        let e = &self.execution;
        if ctx.device_id() != e.stream.device() || ctx.stream().handle() != e.stream.handle() {
            return Err(invalid(
                "dense MoE context/stream differs from prepared bindings",
            ));
        }
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        crate::workspace::use_execution(e)?;
        e.stream.set_current_device().map_err(Error::Cuda)?;
        unsafe { status::check(abi::apxinf_moe_dense_enqueue(e.raw.as_ptr())) }
    }
}

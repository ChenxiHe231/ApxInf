//! Ordinary grouped source-profile NVFP4 execution retained by captured graphs.
use super::{
    cuda_contracts::normalize_edge_nvfp4, EdgeNvfp4MoeArgs, PreparedRoutedMoeArgs,
    SourceExactMoeWorkspace,
};
use crate::ffi::abi::{moe as abi, status};
use crate::ops::gemm::contracts::{invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{DType, Result, Tensor};
use std::{ffi::c_void, ptr::NonNull, rc::Rc, sync::Arc};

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
            let _ = abi::apxinf_moe_source_grouped_graph_destroy(self.raw.as_ptr());
        }
    }
}

/// Ordinary grouped Prefill for1..=128 rows. Each expert uses its actual
/// assigned row count for both source-profile FP32 GEMMs. This is separate
/// from scalar-equivalent T2/T4 verification.
pub struct PreparedSourceGroupedMoeGraph {
    execution: Rc<Execution>,
}

impl PreparedSourceGroupedMoeGraph {
    /// Bind storage and create the BLAS handle outside capture and requests.
    /// Flags are sticky I32[1]; the caller clears them at request boundaries.
    pub fn new(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
        workspace: &SourceExactMoeWorkspace,
        error_flags: &Tensor,
    ) -> Result<Self> {
        if !crate::workspace::may_prepare_native_resources() {
            return Err(invalid("prepare source-grouped MoE Graph outside capture/hot traversal"));
        }
        let shape = args.input.shape().dims();
        if shape.len() != 2 || !(1..=128).contains(&shape[0]) {
            return Err(invalid("source-grouped MoE Graph requires1..=128 rows"));
        }
        let storage = workspace.buffer_for(ctx)?;
        let flags = tensor_storage(ctx, error_flags, DType::I32, &[1])?;
        let mut output = args.output.clone();
        let normalized = normalize_edge_nvfp4(
            ctx,
            EdgeNvfp4MoeArgs {
                config: args.config,
                intermediate: args.intermediate,
                input: args.input,
                expert_ids: args.expert_ids,
                expert_weights: args.expert_weights,
                weights: args.weights,
                workspace: storage,
                output: &mut output,
            },
        )?;
        let lo = flags.ptr() as usize;
        let hi = lo.checked_add(4).ok_or_else(|| invalid("source-grouped flags address overflow"))?;
        for operand in &normalized.storage {
            let start = operand.ptr() as usize;
            let end = start.checked_add(operand.len())
                .ok_or_else(|| invalid("source-grouped operand address overflow"))?;
            if lo < end && start < hi {
                return Err(invalid("source-grouped error flags overlap another operand"));
            }
        }
        let mut raw = std::ptr::null_mut();
        unsafe {
            status::check(abi::apxinf_moe_source_grouped_graph_create(
                ctx.runtime(), &normalized.spec, &normalized.bindings,
                flags.ptr().cast(), &mut raw,
            ))?;
        }
        let raw = NonNull::new(raw).ok_or_else(|| invalid("source-grouped Graph returned a null plan"))?;
        let mut retained: Vec<_> = normalized.storage.iter()
            .map(CudaBuffer::retained_for_execution).collect();
        retained.push(flags.retained_for_execution());
        Ok(Self {
            execution: Rc::new(Execution {
                raw, stream: ctx.shared_stream(), _storage: retained,
            }),
        })
    }

    pub fn enqueue(&self, ctx: &CudaContext) -> Result<()> {
        let execution = &self.execution;
        if ctx.device_id() != execution.stream.device()
            || ctx.stream().handle() != execution.stream.handle()
        {
            return Err(invalid("source-grouped MoE Graph context/stream differs from prepared bindings"));
        }
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        crate::workspace::use_execution(execution)?;
        execution.stream.set_current_device().map_err(apxinf_core::Error::Cuda)?;
        unsafe { status::check(abi::apxinf_moe_source_grouped_graph_enqueue(execution.raw.as_ptr())) }
    }
}

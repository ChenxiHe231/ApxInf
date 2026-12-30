//! Fixed routed-MoE bindings and private workspace retained by captured graphs.
use super::{
    cuda_contracts::normalize_edge_nvfp4, fused_routed_moe_workspace_size, EdgeNvfp4MoeArgs,
    EdgeNvfp4MoeWeights, RoutedMoeConfig,
};
use crate::ffi::abi::{moe as abi, status};
use crate::ops::gemm::contracts::invalid;
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{Error, Result, Tensor};
use std::rc::Rc;
use std::sync::Arc;

pub struct PreparedRoutedMoeArgs<'a> {
    pub config: RoutedMoeConfig,
    pub intermediate: usize,
    pub input: &'a Tensor,
    pub expert_ids: &'a Tensor,
    pub expert_weights: &'a Tensor,
    pub weights: EdgeNvfp4MoeWeights<'a>,
    pub output: &'a Tensor,
}
#[derive(Clone, Copy)]
enum ExecutionKind {
    Default,
    SourceActivation,
    SourceProfile,
    SourceExact,
    SourceExactVerifier,
}

struct Execution {
    kind: ExecutionKind,
    spec: abi::EdgeNvfp4Spec,
    bindings: abi::EdgeNvfp4Bindings,
    stream: Arc<CudaStream>,
    _storage: Vec<CudaBuffer>,
}
impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}
/// Scratch for source-exact MoE phases on one owning stream.
pub struct SourceExactMoeWorkspace {
    buffer: CudaBuffer,
    stream: Arc<CudaStream>,
}

impl SourceExactMoeWorkspace {
    pub(super) fn buffer_for(&self, ctx: &CudaContext) -> Result<&CudaBuffer> {
        if ctx.device_id() != self.stream.device() || ctx.stream().handle() != self.stream.handle() {
            return Err(invalid("Source-exact MoE workspace belongs to another CUDA stream"));
        }
        Ok(&self.buffer)
    }
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        if !cfg!(apxinf_edge_nvfp4_moe) || ctx.caps().sm != 110 {
            return Err(Error::UnsupportedOp("Source-exact NVFP4 requires the Thor CUDA build"));
        }
        let mut bytes = 0;
        unsafe { status::check(abi::apxinf_moe_source_exact_workspace_size(&mut bytes))? };
        let bindings_bytes =
            fused_routed_moe_workspace_size(RoutedMoeConfig::new(256, 8), 128, 2048, 512)?;
        let buffer = CudaBuffer::alloc(bytes.max(bindings_bytes), ctx.device_id()).map_err(Error::Cuda)?;
        Ok(Self { buffer, stream: ctx.shared_stream() })
    }
}

pub struct PreparedRoutedMoe {
    execution: Rc<Execution>,
}
impl PreparedRoutedMoe {
    pub const fn source_activation_available() -> bool {
        cfg!(apxinf_edge_nvfp4_source_activation_aot)
    }

    /// Bind storage and preload the fixed native modules without executing
    /// uninitialized route IDs or model inputs. Construction is outside capture.
    pub fn new(ctx: &CudaContext, args: PreparedRoutedMoeArgs<'_>) -> Result<Self> {
        Self::prepare(ctx, args, ExecutionKind::Default, None)
    }

    /// Round FC1 gate/up projections, SiLU and their product to the input
    /// profile before group16 activation QDQ. FC2/combine keep the provider's
    /// existing arithmetic. Requires its separate, real fixed AOT artifacts.
    pub fn new_source_activation(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
    ) -> Result<Self> {
        if !Self::source_activation_available() {
            return Err(Error::UnsupportedOp(
                "source-profile NVFP4 activation AOT artifacts unavailable",
            ));
        }
        Self::prepare(ctx, args, ExecutionKind::SourceActivation, None)
    }

    /// Preserve source-profile FC1 activation and FC2 output rounding, then
    /// round route products and every expert-ID-ordered partial sum to the
    /// input profile. Default and activation-only entries retain their math.
    pub fn new_source_profile(ctx: &CudaContext, args: PreparedRoutedMoeArgs<'_>) -> Result<Self> {
        if !Self::source_activation_available() {
            return Err(Error::UnsupportedOp(
                "source-profile NVFP4 activation AOT artifacts unavailable",
            ));
        }
        Self::prepare(ctx, args, ExecutionKind::SourceProfile, None)
    }

    /// Evaluate both NVFP4 QDQ projections with compact source FP32 GEMMs.
    /// Use an owning-stream workspace prepared for source-exact MoE.
    pub fn new_source_exact(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
        workspace: &SourceExactMoeWorkspace,
    ) -> Result<Self> {
        Self::prepare_source_exact(ctx, args, workspace, false)
    }

    /// Preserve scalar GEMM reductions for two/four-row target verification.
    /// QDQ and unpacked expert weights remain grouped across verifier rows.
    pub fn new_source_exact_verifier(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
        workspace: &SourceExactMoeWorkspace,
    ) -> Result<Self> {
        if !matches!(args.input.shape().dims().first(), Some(2 | 4)) {
            return Err(invalid("Source-exact verifier requires two or four rows"));
        }
        Self::prepare_source_exact(ctx, args, workspace, true)
    }

    fn prepare_source_exact(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
        workspace: &SourceExactMoeWorkspace,
        verifier: bool,
    ) -> Result<Self> {
        if ctx.device_id() != workspace.stream.device()
            || ctx.stream().handle() != workspace.stream.handle()
        {
            return Err(invalid("Source-exact MoE workspace belongs to another CUDA stream"));
        }
        let kind = if verifier {
            ExecutionKind::SourceExactVerifier
        } else {
            ExecutionKind::SourceExact
        };
        Self::prepare(ctx, args, kind, Some(&workspace.buffer))
    }

    fn prepare(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
        kind: ExecutionKind,
        shared_workspace: Option<&CudaBuffer>,
    ) -> Result<Self> {
        if !crate::workspace::may_prepare_native_resources() {
            return Err(invalid(
                "routed MoE must be prepared outside capture/hot traversal",
            ));
        }
        let shape = args.input.shape().dims();
        if shape.len() != 2 {
            return Err(invalid("routed MoE input must be rank two"));
        }
        let workspace = match shared_workspace {
            Some(workspace) => workspace.clone(),
            None => {
                let bytes = fused_routed_moe_workspace_size(args.config, shape[0], shape[1], args.intermediate)?;
                CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?
            }
        };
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
                workspace: &workspace,
                output: &mut output,
            },
        )?;
        if !matches!(kind, ExecutionKind::SourceExact | ExecutionKind::SourceExactVerifier) {
            unsafe {
                let prepare = match kind {
                    ExecutionKind::Default => abi::apxinf_moe_edge_nvfp4_prepare_profile,
                    _ => abi::apxinf_moe_edge_nvfp4_prepare_source_activation,
                };
                status::check(prepare(ctx.runtime(), &normalized.spec, ctx.stream().handle()))?;
            }
        }
        Ok(Self {
            execution: Rc::new(Execution {
                kind,
                spec: normalized.spec,
                bindings: normalized.bindings,
                stream: ctx.shared_stream(),
                _storage: normalized
                    .storage
                    .iter()
                    .map(CudaBuffer::retained_for_execution)
                    .collect(),
            }),
        })
    }
    pub fn enqueue(&self, ctx: &CudaContext) -> Result<()> {
        let execution = &self.execution;
        if ctx.device_id() != execution.stream.device()
            || ctx.stream().handle() != execution.stream.handle()
        {
            return Err(invalid(
                "prepared routed MoE context/stream differs from its bindings",
            ));
        }
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        crate::workspace::use_execution(execution)?;
        execution.stream.set_current_device().map_err(Error::Cuda)?;
        unsafe {
            let launch = match execution.kind {
                ExecutionKind::Default => abi::apxinf_moe_edge_nvfp4,
                ExecutionKind::SourceActivation => abi::apxinf_moe_edge_nvfp4_source_activation,
                ExecutionKind::SourceProfile => abi::apxinf_moe_edge_nvfp4_source_profile,
                ExecutionKind::SourceExact => abi::apxinf_moe_source_exact,
                ExecutionKind::SourceExactVerifier => abi::apxinf_moe_source_exact_verifier,
            };
            status::check(launch(ctx.runtime(), &execution.spec, &execution.bindings))
        }
    }
}

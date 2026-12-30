//! Fixed routed-MoE bindings and private workspace retained by captured graphs.
use super::{
    cuda_contracts::normalize_edge_nvfp4, fused_routed_moe_workspace_size, EdgeNvfp4MoeArgs,
    EdgeNvfp4MoeWeights, RoutedMoeConfig,
};
use crate::ffi::abi::{moe as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{DType, Error, Result, Tensor};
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
        let mut multi_bytes = 0usize;
        unsafe {
            status::check(abi::apxinf_moe_source_exact_multi_workspace_size(
                16,
                128,
                &mut multi_bytes,
            ))?
        };
        let buffer = CudaBuffer::alloc(
            bytes.max(bindings_bytes).max(multi_bytes),
            ctx.device_id(),
        )
        .map_err(Error::Cuda)?;
        Ok(Self { buffer, stream: ctx.shared_stream() })
    }
}

/// Multi-tile source-exact routed MoE (up to 16 tiles of up to 128 rows).
/// Each expert's NVFP4 weights are unpacked once per call and reused across
/// all tiles with the seed's per-tile arithmetic and GEMM shapes. Eager only.
pub struct PreparedSourceExactMultiMoe {
    spec: abi::EdgeNvfp4Spec,
    base: abi::EdgeNvfp4Bindings,
    dtype: DType,
    workspace: CudaBuffer,
    stream: Arc<CudaStream>,
    _storage: Vec<CudaBuffer>,
}

impl PreparedSourceExactMultiMoe {
    pub const MAX_TILES: usize = 16;

    pub fn new(
        ctx: &CudaContext,
        args: PreparedRoutedMoeArgs<'_>,
        workspace: &SourceExactMoeWorkspace,
    ) -> Result<Self> {
        if !crate::workspace::may_prepare_native_resources() {
            return Err(invalid(
                "source-exact multi MoE must be prepared outside capture/hot traversal",
            ));
        }
        if !cfg!(apxinf_edge_nvfp4_moe) || ctx.caps().sm != 110 {
            return Err(Error::UnsupportedOp(
                "Source-exact multi NVFP4 requires the Thor CUDA build",
            ));
        }
        if ctx.device_id() != workspace.stream.device()
            || ctx.stream().handle() != workspace.stream.handle()
        {
            return Err(invalid(
                "Source-exact multi MoE workspace belongs to another CUDA stream",
            ));
        }
        let shape = args.input.shape().dims();
        if shape.len() != 2
            || shape[0] == 0
            || shape[0] > 128
            || args.intermediate != 512
            || args.config.experts != 256
            || args.config.top_k != 8
        {
            return Err(invalid(
                "source-exact multi MoE requires 1..=128 rows, 256 experts and intermediate 512",
            ));
        }
        let dtype = args.input.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) {
            return Err(invalid(
                "source-exact multi MoE input must use BF16 or F16",
            ));
        }
        let storage = workspace.buffer_for(ctx)?.clone();
        let mut required = 0usize;
        unsafe {
            status::check(abi::apxinf_moe_source_exact_multi_workspace_size(
                Self::MAX_TILES as i32,
                shape[0] as i32,
                &mut required,
            ))?;
        }
        if storage.len() < required {
            return Err(invalid(
                "Source-exact multi MoE workspace is too small",
            ));
        }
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
                workspace: &storage,
                output: &mut output,
            },
        )?;
        Ok(Self {
            spec: normalized.spec,
            base: normalized.bindings,
            dtype,
            workspace: storage,
            stream: ctx.shared_stream(),
            _storage: normalized
                .storage
                .iter()
                .map(CudaBuffer::retained_for_execution)
                .collect(),
        })
    }

    pub fn enqueue(
        &self,
        ctx: &CudaContext,
        tiles: usize,
        rows: usize,
        input_tiles: &Tensor,
        expert_ids_tiles: &Tensor,
        expert_weights_tiles: &Tensor,
        output_tiles: &Tensor,
    ) -> Result<()> {
        if ctx.device_id() != self.stream.device()
            || ctx.stream().handle() != self.stream.handle()
        {
            return Err(invalid(
                "source-exact multi MoE context/stream differs from its bindings",
            ));
        }
        if tiles == 0
            || tiles > Self::MAX_TILES
            || rows == 0
            || rows > 128
            || rows != self.spec.tokens as usize
        {
            return Err(invalid("invalid source-exact multi MoE tile/row count"));
        }
        let total = tiles
            .checked_mul(rows)
            .ok_or_else(|| invalid("source-exact multi MoE tile overflow"))?;
        let input = tensor_storage(ctx, input_tiles, self.dtype, &[total, 2048])?;
        let ids = tensor_storage(ctx, expert_ids_tiles, DType::I32, &[total, 8])?;
        let weights = tensor_storage(ctx, expert_weights_tiles, DType::F32, &[total, 8])?;
        let output = tensor_storage(ctx, output_tiles, self.dtype, &[total, 2048])?;
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        ctx.stream().set_current_device().map_err(Error::Cuda)?;
        unsafe {
            status::check(abi::apxinf_moe_source_exact_multi(
                ctx.runtime(),
                &self.spec,
                &self.base,
                tiles as i32,
                rows as i32,
                input.ptr(),
                ids.ptr().cast(),
                weights.ptr().cast(),
                output.ptr(),
                self.workspace.ptr(),
                self.workspace.len(),
            ))
        }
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

    /// Single-row source-exact decode stage A: activation quantization, fused
    /// FC1, SwiGLU/QDQ and FC2. Writes the routed expert outputs into the
    /// retained workspace; follow with `enqueue_source_exact_decode_combine_shared_write`
    /// after any independently scheduled peer work has been enqueued.
    pub fn enqueue_source_exact_decode_experts(&self, ctx: &CudaContext) -> Result<()> {
        let execution = &self.execution;
        if !matches!(execution.kind, ExecutionKind::SourceExact) || execution.spec.tokens != 1 {
            return Err(invalid(
                "source-exact decode experts require the single-row decode execution",
            ));
        }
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
            status::check(abi::apxinf_moe_source_exact_decode_experts(
                ctx.runtime(),
                &execution.spec,
                &execution.bindings,
            ))
        }
    }

    /// Single-row source-exact decode stage B: combine over the expert outputs
    /// written by `enqueue_source_exact_decode_experts`, fused with the
    /// single-group shared-expert write (`WriteWithSharedLogits`):
    /// `block` is the shared projection `[1, hidden]`, `shared_logits` the
    /// shared gate logit `[1, 1]`, and `output` receives `[1, hidden]`.
    pub fn enqueue_source_exact_decode_combine_shared_write(
        &self,
        ctx: &CudaContext,
        block: &Tensor,
        shared_logits: &Tensor,
        output: &Tensor,
    ) -> Result<()> {
        let execution = &self.execution;
        if !matches!(execution.kind, ExecutionKind::SourceExact) || execution.spec.tokens != 1 {
            return Err(invalid(
                "source-exact decode combine requires the single-row decode execution",
            ));
        }
        if ctx.device_id() != execution.stream.device()
            || ctx.stream().handle() != execution.stream.handle()
        {
            return Err(invalid(
                "prepared routed MoE context/stream differs from its bindings",
            ));
        }
        let dt = block.dtype();
        if !matches!(dt, DType::BF16 | DType::F16) || dtype(dt)? != execution.spec.dtype {
            return Err(invalid("source-exact shared write dtype differs from the MoE"));
        }
        let block_storage = tensor_storage(ctx, block, dt, &[1, 2048])?;
        let logits_storage = tensor_storage(ctx, shared_logits, dt, &[1, 1])?;
        let output_storage = tensor_storage(ctx, output, dt, &[1, 2048])?;
        let shared = abi::SourceExactSharedBindings {
            block: block_storage.ptr() as *const std::ffi::c_void,
            shared_logits: logits_storage.ptr() as *const std::ffi::c_void,
            output: output_storage.ptr(),
        };
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        crate::workspace::use_execution(execution)?;
        execution.stream.set_current_device().map_err(Error::Cuda)?;
        unsafe {
            status::check(abi::apxinf_moe_source_exact_decode_combine(
                ctx.runtime(),
                &execution.spec,
                &execution.bindings,
                &shared,
            ))
        }
    }

    /// Single-row source-exact decode whose final combine kernel also performs
    /// the single-group shared-expert write (`WriteWithSharedLogits`):
    /// `block` is the shared projection `[1, hidden]`, `shared_logits` the
    /// shared gate logit `[1, 1]`, and `output` receives `[1, hidden]`.
    pub fn enqueue_source_exact_shared_write(
        &self,
        ctx: &CudaContext,
        block: &Tensor,
        shared_logits: &Tensor,
        output: &Tensor,
    ) -> Result<()> {
        let execution = &self.execution;
        if !matches!(execution.kind, ExecutionKind::SourceExact) || execution.spec.tokens != 1 {
            return Err(invalid(
                "source-exact shared write requires the single-row decode execution",
            ));
        }
        if ctx.device_id() != execution.stream.device()
            || ctx.stream().handle() != execution.stream.handle()
        {
            return Err(invalid(
                "prepared routed MoE context/stream differs from its bindings",
            ));
        }
        let dt = block.dtype();
        if !matches!(dt, DType::BF16 | DType::F16) || dtype(dt)? != execution.spec.dtype {
            return Err(invalid("source-exact shared write dtype differs from the MoE"));
        }
        let block_storage = tensor_storage(ctx, block, dt, &[1, 2048])?;
        let logits_storage = tensor_storage(ctx, shared_logits, dt, &[1, 1])?;
        let output_storage = tensor_storage(ctx, output, dt, &[1, 2048])?;
        let shared = abi::SourceExactSharedBindings {
            block: block_storage.ptr() as *const std::ffi::c_void,
            shared_logits: logits_storage.ptr() as *const std::ffi::c_void,
            output: output_storage.ptr(),
        };
        crate::workspace::validate_capture_target(ctx.device_id(), ctx.stream().handle() as usize)?;
        crate::workspace::use_execution(execution)?;
        execution.stream.set_current_device().map_err(Error::Cuda)?;
        unsafe {
            status::check(abi::apxinf_moe_source_exact_shared_write(
                ctx.runtime(),
                &execution.spec,
                &execution.bindings,
                &shared,
            ))
        }
    }
}

//! Device-side token selection operators.

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::ffi::abi::{elementwise as elementwise_abi, sampling as sampling_abi, status};
use crate::{CudaBuffer, CudaContext};
use std::rc::Rc;

mod suppress;

pub use suppress::suppress_logits;

/// Caller-owned temporary storage for repeated argmax calls. Retain it until
/// queued work and any graph using it have finished; serialize its users.
/// Preparation queries native capabilities. Unsupported devices need no storage
/// and keep the original fixed launcher.
pub struct ArgmaxWorkspace {
    device: usize,
    storage: Option<Rc<CudaBuffer>>,
}

impl ArgmaxWorkspace {
    pub fn new(ctx: &CudaContext) -> Result<Self> {
        let mut bytes = 0;
        unsafe {
            status::check(sampling_abi::apxinf_sampling_argmax_f16_workspace_bytes(
                ctx.device_id() as i32,
                &mut bytes,
            ))?;
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Other("argmax workspace size overflow".into()))?;
        let storage = if bytes == 0 {
            None
        } else {
            Some(Rc::new(
                CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?,
            ))
        };
        Ok(Self {
            device: ctx.device_id(),
            storage,
        })
    }
}

/// Device argmax. `remap`, when present, maps the winning local column to the
/// token id written to `index`; without it, `index` receives the column index.
/// The remapped branch preserves the legacy strided-lane tie/NaN rules.
/// Qualified prepared sessions own up to 64KiB of private scratch. Preparation
/// allocates it once; captures retain scratch and bindings. Other scopes use
/// the existing zero-workspace implementation.
pub struct ArgmaxArgs<'a> {
    pub logits: &'a Tensor,
    pub index: &'a Tensor,
    pub remap: Option<&'a Tensor>,
    pub workspace: Option<&'a ArgmaxWorkspace>,
}

impl<'a> ArgmaxArgs<'a> {
    pub fn new(logits: &'a Tensor, index: &'a Tensor) -> Self {
        Self {
            logits,
            index,
            remap: None,
            workspace: None,
        }
    }

    pub fn with_remap(mut self, remap: &'a Tensor) -> Self {
        self.remap = Some(remap);
        self
    }

    pub fn with_workspace(mut self, workspace: &'a ArgmaxWorkspace) -> Self {
        self.workspace = Some(workspace);
        self
    }
}

fn tensor_buffer(
    ctx: &CudaContext,
    tensor: &Tensor,
    dtype: DType,
    elements: usize,
    name: &str,
) -> Result<CudaBuffer> {
    if tensor.device() != Device::Cuda(ctx.device_id())
        || tensor.dtype() != dtype
        || tensor.shape().numel() != elements
    {
        return Err(Error::Other(format!(
            "argmax {name} must contain {elements} {dtype} values on CUDA{}",
            ctx.device_id()
        )));
    }
    let buffer = CudaBuffer::from_tensor(tensor).map_err(Error::Cuda)?;
    let required = elements
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| Error::Other(format!("argmax {name} size overflow")))?;
    if buffer.len() < required {
        return Err(Error::Other(format!(
            "argmax {name} storage has {} bytes, need {required}",
            buffer.len()
        )));
    }
    Ok(buffer)
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct RemapExecutionKey {
    device: usize,
    stream: usize,
    count: usize,
}
struct RemapExecution {
    scratch: Option<CudaBuffer>,
}
// A captured launch owns both its private prepared scratch and live bindings.
#[allow(dead_code)]
struct RemapCaptureBindings {
    logits: CudaBuffer,
    remap: CudaBuffer,
    index: CudaBuffer,
    execution: std::rc::Rc<RemapExecution>,
}
fn prepared_remap(ctx: &CudaContext, count: usize) -> Result<Option<std::rc::Rc<RemapExecution>>> {
    use crate::workspace;
    if !workspace::has_active_session() {
        return Ok(None);
    }
    let key = RemapExecutionKey {
        device: ctx.device_id(),
        stream: ctx.stream().handle() as usize,
        count,
    };
    let execution = if let Some(hit) = workspace::lookup_execution(&key) {
        hit
    } else if workspace::may_prepare_native_resources() {
        let mut bytes = 0u64;
        unsafe {
            status::check(
                elementwise_abi::apxinf_elementwise_argmax_remap_workspace_size(
                    ctx.runtime(),
                    count as u32,
                    &mut bytes,
                ),
            )?;
        }
        if bytes == 0 {
            return Ok(None);
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::Other("remapped argmax workspace overflow".into()))?;
        if bytes > 65536 {
            return Err(Error::Other(
                "remapped argmax workspace exceeds fixed budget".into(),
            ));
        }
        // Preparation only; OOM records the zero-workspace baseline choice.
        let scratch = CudaBuffer::try_alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
        let execution = std::rc::Rc::new(RemapExecution { scratch });
        workspace::store_execution(key, execution.clone());
        execution
    } else {
        return Ok(None);
    };
    workspace::use_execution(&execution)?;
    Ok(Some(execution))
}

/// Index of the largest logit, reduced on device. Input dtype is inferred from
/// `logits`; the kernel supports BF16 and FP16 storage.
pub fn argmax(ctx: &CudaContext, args: ArgmaxArgs<'_>) -> Result<()> {
    let count = args.logits.shape().numel();
    if count == 0 || count > i32::MAX as usize {
        return Err(Error::Other(
            "argmax logit count must be in 1..=i32::MAX".into(),
        ));
    }
    if args.logits.dtype() == DType::F16 {
        let logits = tensor_buffer(ctx, args.logits, DType::F16, count, "logits")?;
        let index = tensor_buffer(ctx, args.index, DType::I32, 1, "index")?;
        let remap = args
            .remap
            .map(|t| tensor_buffer(ctx, t, DType::I32, count, "remap"))
            .transpose()?;
        if let Some(workspace) = args.workspace {
            if workspace.device != ctx.device_id() {
                return Err(Error::Other("argmax workspace is on another device".into()));
            }
            if let Some(storage) = &workspace.storage {
                crate::workspace::retain_resource(storage);
                if crate::workspace::is_capturing() {
                    crate::workspace::retain_resource(&Rc::new((
                        logits.clone(),
                        index.clone(),
                        remap.clone(),
                    )));
                }
                return unsafe {
                    status::check(sampling_abi::apxinf_sampling_argmax_f16_with_workspace(
                        logits.ptr(),
                        index.ptr(),
                        count as i64,
                        remap.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
                        storage.ptr(),
                        storage.len() as u64,
                        ctx.stream().handle(),
                    ))
                };
            }
        }
        return unsafe {
            status::check(sampling_abi::apxinf_sampling_argmax_f16(
                logits.ptr(),
                index.ptr(),
                count as i64,
                remap.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
                ctx.stream().handle(),
            ))
        };
    }
    let logits = tensor_buffer(ctx, args.logits, DType::BF16, count, "logits")?;
    let index = tensor_buffer(ctx, args.index, DType::I32, 1, "index")?;
    if let Some(remap) = args.remap {
        let remap = tensor_buffer(ctx, remap, DType::I32, count, "remap")?;
        if let Some(execution) = prepared_remap(ctx, count)? {
            if crate::workspace::is_capturing() {
                crate::workspace::retain_resource(&std::rc::Rc::new(RemapCaptureBindings {
                    logits: logits.clone(),
                    remap: remap.clone(),
                    index: index.clone(),
                    execution: execution.clone(),
                }));
            }
            if let Some(scratch) = &execution.scratch {
                crate::workspace::validate_capture_target(
                    ctx.device_id(),
                    ctx.stream().handle() as usize,
                )?;
                return unsafe {
                    status::check(
                        elementwise_abi::apxinf_elementwise_argmax_remap_with_workspace_bf16(
                            ctx.runtime(),
                            logits.ptr(),
                            count as u32,
                            remap.ptr(),
                            index.ptr(),
                            scratch.ptr(),
                            scratch.len() as u64,
                            ctx.stream().handle(),
                        ),
                    )
                };
            }
        }
        unsafe {
            status::check(elementwise_abi::apxinf_elementwise_argmax_remap_bf16(
                logits.ptr(),
                count as u32,
                remap.ptr(),
                index.ptr(),
                ctx.stream().handle(),
            ))
        }
    } else {
        unsafe {
            status::check(sampling_abi::apxinf_sampling_argmax(
                logits.ptr(),
                index.ptr(),
                count as i64,
                ctx.stream().handle(),
            ))
        }
    }
}

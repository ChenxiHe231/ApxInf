//! Prepared FP32 chunk64 GDN numerics with immutable committed-state input.
use crate::ffi::abi::{gdn_chunk_scan as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{DType, Error, Result, Tensor};
use std::rc::Rc;
use std::sync::Arc;

pub(crate) const DOC_IDS: &[&str] = &["GdnChunkScan"];

pub struct PreparedGdnChunkScanArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub gate_log: &'a Tensor,
    pub beta: &'a Tensor,
    pub source: &'a Tensor,
    pub state: &'a Tensor,
    pub output: &'a Tensor,
}

struct Execution {
    raw: abi::Execution,
    stream: Arc<CudaStream>,
    _storage: Vec<CudaBuffer>,
}
impl Drop for Execution {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.stream.with_current_device(|| {
            unsafe { status::check(abi::apxinf_gdn_chunk64_destroy(self.raw)) }
                .map_err(|error| error.to_string())
        });
    }
}

/// FP32 chunk64 GDN with unit-triangular solves, K16/V32/D128.
///
/// Q/K are F32 `[tokens,16,128]`, V/output share BF16 or F16
/// `[tokens,32,128]`, gate log/beta are F32 `[tokens,32]`. The source and
/// proposed state use native F32 `[32,128,128]` value/key order. Source is
/// immutable. Query scaling, chunk-prefix sums, solves and state arithmetic
/// remain FP32; only final output rounds to the deployment dtype.
///
/// The initial admitted domain is tokens1..=129 on SM110. This contract
/// preserves original chunk64 FP32 operation boundaries, which may differ
/// from a sequential recurrence. It does not publish accepted state or
/// materialize per-token rollback checkpoints. Larger phases and full-model
/// accuracy/performance acceptance are separate requirements.
///
/// Construction validates fixed bindings, allocates private bounded workspace
/// and warms vendor call shapes on private zero storage without reading inputs.
/// Enqueue allocates, tunes and synchronizes nothing. Captures retain the
/// execution, stream, workspace and every binding after caller handles drop.
/// Independent enqueues/replays using one execution must be serialized.
pub struct PreparedGdnChunkScan {
    execution: Rc<Execution>,
}
impl PreparedGdnChunkScan {
    pub fn new(ctx: &CudaContext, args: PreparedGdnChunkScanArgs<'_>) -> Result<Self> {
        Self::with_resource_limit(ctx, args, 64 * 1024 * 1024)
    }

    /// Limit the total private device workspace, including vendor scratch.
    pub fn with_resource_limit(
        ctx: &CudaContext,
        args: PreparedGdnChunkScanArgs<'_>,
        resource_limit: usize,
    ) -> Result<Self> {
        if !crate::workspace::may_prepare_native_resources() {
            return Err(invalid(
                "GDN chunk scan must be prepared outside capture/hot traversal",
            ));
        }
        let shape = args.value.shape().dims();
        let dt = args.value.dtype();
        if shape.len() != 3
            || shape[1..] != [32, 128]
            || !(1..=129).contains(&shape[0])
            || !matches!(dt, DType::BF16 | DType::F16)
        {
            return Err(invalid("unsupported GDN chunk scan value shape/dtype"));
        }
        let rows = shape[0];
        let get = |tensor, dt, shape: &[usize]| tensor_storage(ctx, tensor, dt, shape);
        let query = get(args.query, DType::F32, &[rows, 16, 128])?;
        let key = get(args.key, DType::F32, &[rows, 16, 128])?;
        let value = get(args.value, dt, shape)?;
        let gate_log = get(args.gate_log, DType::F32, &[rows, 32])?;
        let beta = get(args.beta, DType::F32, &[rows, 32])?;
        let source = get(args.source, DType::F32, &[32, 128, 128])?;
        let state = get(args.state, DType::F32, &[32, 128, 128])?;
        let output = get(args.output, dt, shape)?;
        let reads = [
            (&query, args.query),
            (&key, args.key),
            (&value, args.value),
            (&gate_log, args.gate_log),
            (&beta, args.beta),
            (&source, args.source),
        ];
        let writes = [(&state, args.state), (&output, args.output)];
        let range = |buffer: &CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
            let start = buffer.ptr() as usize;
            if start % 16 != 0 {
                return Err(invalid("GDN chunk bindings require16-byte alignment"));
            }
            Ok((
                start,
                start
                    .checked_add(tensor.size_in_bytes())
                    .ok_or_else(|| invalid("GDN chunk binding range overflow"))?,
            ))
        };
        for pair in reads.iter().chain(writes.iter()) {
            range(pair.0, pair.1)?;
        }
        for (i, (buffer, tensor)) in writes.iter().enumerate() {
            let (a, b) = range(buffer, tensor)?;
            for (other, tensor) in reads.iter().chain(writes[..i].iter()) {
                let (c, d) = range(other, tensor)?;
                if a < d && c < b {
                    return Err(invalid("GDN chunk destination overlaps another operand"));
                }
            }
        }
        let spec = abi::Spec {
            version: abi::VERSION,
            dtype: dtype(dt)?,
            tokens: rows as i64,
        };
        let mut bytes = 0;
        unsafe {
            status::check(abi::apxinf_gdn_chunk64_workspace_bytes(
                &spec, &mut bytes,
            ))?;
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| invalid("GDN chunk workspace exceeds address space"))?;
        if bytes > resource_limit {
            return Err(invalid("GDN chunk workspace exceeds resource limit"));
        }
        let workspace = CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
        let bindings = abi::Bindings {
            query: query.ptr().cast(),
            key: key.ptr().cast(),
            value: value.ptr(),
            gate_log: gate_log.ptr().cast(),
            beta: beta.ptr().cast(),
            source: source.ptr().cast(),
            state: state.ptr().cast(),
            output: output.ptr(),
            workspace: workspace.ptr(),
            workspace_bytes: bytes as u64,
            stream: ctx.stream().handle(),
        };
        let mut raw = std::ptr::null_mut();
        ctx.stream().set_current_device().map_err(Error::Cuda)?;
        unsafe {
            status::check(abi::apxinf_gdn_chunk64_prepare(
                ctx.runtime(),
                &spec,
                &bindings,
                &mut raw,
            ))?;
        }
        if raw.is_null() {
            return Err(invalid("GDN chunk prepare returned no execution"));
        }
        let mut storage = Vec::with_capacity(9);
        storage.extend(
            [query, key, value, gate_log, beta, source, state, output]
                .iter()
                .map(CudaBuffer::retained_for_execution),
        );
        storage.push(workspace);
        Ok(Self {
            execution: Rc::new(Execution {
                raw,
                stream: ctx.shared_stream(),
                _storage: storage,
            }),
        })
    }

    pub fn enqueue(&self) -> Result<()> {
        let execution = &self.execution;
        crate::workspace::validate_capture_target(
            execution.stream.device(),
            execution.stream.handle() as usize,
        )?;
        crate::workspace::use_execution(execution)?;
        execution.stream.set_current_device().map_err(Error::Cuda)?;
        unsafe { status::check(abi::apxinf_gdn_chunk64_enqueue(execution.raw)) }
    }
}

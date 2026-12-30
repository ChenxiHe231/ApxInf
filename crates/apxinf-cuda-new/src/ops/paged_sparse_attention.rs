//! Prepared paged sparse GQA with bounded, graph-retained module resources.
use crate::ffi::abi::{paged_sparse_attention as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::{CudaBuffer, CudaContext, CudaStream};
use apxinf_core::{DType, Error, Result, Tensor};
use std::rc::Rc;
use std::sync::Arc;

pub(crate) const DOC_IDS: &[&str] = &["PagedSparseAttention"];

pub struct PagedSparseAttentionArgs<'a> {
    pub query: &'a Tensor,
    pub pool: &'a Tensor,
    pub pages: &'a Tensor,
    pub indices: &'a Tensor,
    pub position: &'a Tensor,
    pub output: &'a Tensor,
    pub error_flags: &'a Tensor,
    pub capacity: usize,
    pub row_offset: usize,
    pub scale: f32,
}

struct Execution {
    raw: abi::Execution,
    stream: Arc<CudaStream>,
    _storage: Vec<CudaBuffer>,
}
impl Drop for Execution {
    fn drop(&mut self) {
        // Destruction is an explicit resource boundary, outside hot enqueue.
        // Captured graphs retain this entire resource until their own drop.
        let _ = self.stream.synchronize();
        let _ = self.stream.with_current_device(|| {
            unsafe { status::check(abi::apxinf_paged_sparse_attention_destroy(self.raw)) }
                .map_err(|error| error.to_string())
        });
    }
}

/// Fixed bindings and all AOT/scratch ownership for one query tile.
///
/// Q/O are BF16/F16 `[rows,16,256]`, pool `[flat_pages,128,2,pool_width]`;
/// page table I32 `[2,ceil(capacity/128)]` contains independent K/V planes.
/// Indices are I32 `[rows,2051]`. Every enqueue validates ascending packed
/// causal IDs and selected page pairs on GPU, copies the unchanged valid list
/// to private scratch and invalidates malformed rows. Position errors set
/// sticky bit1, index/page errors bit3. All-invalid rows return exact zero.
/// A phase owns position publication and checks flags at request completion.
///
/// Construction loads AOT modules and allocates scratch outside capture.
/// Enqueue performs no allocation, module loading, JIT, tuning or host transfer.
/// The graph's resource-retention mechanism keeps these bindings and modules
/// alive if the original prepared object or execution session is dropped.
pub struct PreparedPagedSparseAttention {
    execution: Rc<Execution>,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Implementation {
    Aot = 0,
    Staged = 1,
    SourceOrderPrefill = 2,
    SourceExact = 3,
    SourceScalar = 4,
}

impl PreparedPagedSparseAttention {
    pub fn new(ctx: &CudaContext, args: PagedSparseAttentionArgs<'_>) -> Result<Self> {
        Self::prepare(ctx, args, Implementation::Aot)
    }

    /// Explicit score / softmax / value stages. QK scores and probabilities
    /// round to the operand dtype before the following stage.
    pub fn new_staged(ctx: &CudaContext, args: PagedSparseAttentionArgs<'_>) -> Result<Self> {
        Self::prepare(ctx, args, Implementation::Staged)
    }

    /// Source-order softmax for one full 128-row BF16 or FP16 prefill chunk.
    pub fn new_source_order_prefill(
        ctx: &CudaContext,
        args: PagedSparseAttentionArgs<'_>,
    ) -> Result<Self> {
        Self::prepare(ctx, args, Implementation::SourceOrderPrefill)
    }

    /// Source-oriented arithmetic for a complete1..128-row query phase.
    /// The scalar/verifier variant below follows each row's scalar context.
    pub fn new_source_order(ctx: &CudaContext, args: PagedSparseAttentionArgs<'_>) -> Result<Self> {
        Self::prepare(ctx, args, Implementation::SourceExact)
    }

    pub fn new_source_order_verifier(ctx: &CudaContext, args: PagedSparseAttentionArgs<'_>) -> Result<Self> {
        Self::prepare(ctx, args, Implementation::SourceScalar)
    }

    fn prepare(
        ctx: &CudaContext,
        args: PagedSparseAttentionArgs<'_>,
        implementation: Implementation,
    ) -> Result<Self> {
        if !crate::workspace::may_prepare_native_resources() {
            return Err(invalid(
                "paged sparse attention must be prepared outside capture/hot traversal",
            ));
        }
        let q = args.query.shape().dims();
        let p = args.pool.shape().dims();
        if q.len() != 3
            || q[1..] != [16, 256]
            || !(1..=128).contains(&q[0])
            || !matches!(args.query.dtype(), DType::BF16 | DType::F16)
            || args.capacity < q[0]
            || args.capacity > 1048576
            || args.row_offset > args.capacity - q[0]
            || p.len() != 4
            || p[1..3] != [128, 2]
            || p[0] == 0
            || p[0] % 2 != 0
            || p[0] > 32768
            || p[0] < 2 * args.capacity.div_ceil(128)
            || !(256..=4096).contains(&p[3])
            || p[3] % 8 != 0
            || !args.scale.is_finite()
            || args.scale <= 0.
        {
            return Err(invalid(
                "unsupported paged sparse attention shape/dtype/scale",
            ));
        }
        let rows = q[0];
        let dt = args.query.dtype();
        if implementation == Implementation::SourceOrderPrefill
            && (rows != 128 || args.row_offset != 0 || args.capacity > 33792)
        {
            return Err(invalid("unsupported source-order prefill geometry"));
        }
        if matches!(implementation, Implementation::SourceExact | Implementation::SourceScalar)
            && (args.row_offset != 0 || args.capacity > 33792
                || (implementation == Implementation::SourceScalar && rows > 8)) {
            return Err(invalid("unsupported source-order query/verifier geometry"));
        }
        let query = tensor_storage(ctx, args.query, dt, &[rows, 16, 256])?;
        let pool = tensor_storage(ctx, args.pool, dt, p)?;
        let pages = tensor_storage(
            ctx,
            args.pages,
            DType::I32,
            &[2, args.capacity.div_ceil(128)],
        )?;
        let indices = tensor_storage(ctx, args.indices, DType::I32, &[rows, 2051])?;
        let position = tensor_storage(ctx, args.position, DType::I32, &[1])?;
        let output = tensor_storage(ctx, args.output, dt, &[rows, 16, 256])?;
        let flags = tensor_storage(ctx, args.error_flags, DType::I32, &[1])?;
        if [&query, &pool, &pages, &output]
            .iter()
            .any(|buffer| buffer.ptr() as usize % 16 != 0)
        {
            return Err(invalid(
                "paged sparse attention AOT bindings require 16-byte alignment",
            ));
        }
        let reads = [
            (&query, args.query),
            (&pool, args.pool),
            (&pages, args.pages),
            (&indices, args.indices),
            (&position, args.position),
        ];
        let writes = [(&output, args.output), (&flags, args.error_flags)];
        let range = |buffer: &CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
            let start = buffer.ptr() as usize;
            Ok((
                start,
                start
                    .checked_add(tensor.size_in_bytes())
                    .ok_or_else(|| invalid("sparse attention address overflow"))?,
            ))
        };
        for (i, (out, tensor)) in writes.iter().enumerate() {
            let (a, b) = range(out, tensor)?;
            for (input, tensor) in reads.iter().chain(writes[..i].iter()) {
                let (c, d) = range(input, tensor)?;
                if a < d && c < b {
                    return Err(invalid(
                        "paged sparse attention output overlaps another operand",
                    ));
                }
            }
        }
        // These are private persistent allocations, not session-arena leases
        // that could be reused between separate enqueues of this execution.
        let allocate = |bytes| CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda);
        let checked_indices = allocate(rows * 2051 * 4)?;
        let lengths = allocate(8 * 4)?;
        let partial_output = allocate(match implementation {
            Implementation::Aot => 16 * 16 * 256 * 4,
            Implementation::Staged => rows * 16 * 2051 * 4,
            Implementation::SourceOrderPrefill => {
                rows * 16 * 2051 * 4 + rows * (1025 + 2051) * 2
            }
            Implementation::SourceExact | Implementation::SourceScalar => {
                let vectors = if dt == DType::BF16 { 4 } else { 8 };
                let classes = if implementation == Implementation::SourceScalar { vectors }
                    else { (1..=vectors).find(|n| n * rows % vectors == 0).unwrap() };
                rows * 16 * 2051 * 4 + rows * classes * (1025 + 2051) * 2
            }
        })?;
        let partial_stats = allocate(16 * 2 * 16 * 4)?;
        let counters = allocate(2 * 4)?;
        let spec = abi::Spec {
            version: abi::VERSION,
            dtype: dtype(dt)?,
            rows: rows as i64,
            capacity: args.capacity as i64,
            flat_pages: p[0] as i64,
            pool_width: p[3] as i64,
            row_offset: args.row_offset as i64,
            scale: args.scale,
            reserved: implementation as u32,
        };
        let bindings = abi::Bindings {
            query: query.ptr(),
            pool: pool.ptr(),
            pages: pages.ptr().cast(),
            indices: indices.ptr().cast(),
            position: position.ptr().cast(),
            output: output.ptr(),
            checked_indices: checked_indices.ptr().cast(),
            lengths: lengths.ptr().cast(),
            partial_output: partial_output.ptr().cast(),
            partial_stats: partial_stats.ptr().cast(),
            counters: counters.ptr().cast(),
            error_flags: flags.ptr().cast(),
            stream: ctx.stream().handle(),
        };
        let mut raw = std::ptr::null_mut();
        ctx.stream().set_current_device().map_err(Error::Cuda)?;
        unsafe {
            status::check(abi::apxinf_paged_sparse_attention_prepare(
                ctx.runtime(),
                &spec,
                &bindings,
                &mut raw,
            ))?;
        }
        if raw.is_null() {
            return Err(invalid(
                "paged sparse attention returned no prepared execution",
            ));
        }
        let mut storage = Vec::with_capacity(12);
        storage.extend(
            [query, pool, pages, indices, position, output, flags]
                .iter()
                .map(CudaBuffer::retained_for_execution),
        );
        storage.extend([
            checked_indices,
            lengths,
            partial_output,
            partial_stats,
            counters,
        ]);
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
        unsafe { status::check(abi::apxinf_paged_sparse_attention_enqueue(execution.raw)) }
    }
}

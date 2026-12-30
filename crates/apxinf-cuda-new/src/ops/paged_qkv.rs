//! Per-head gated projection preparation and profile-preserving paged KV append.
use crate::ffi::abi::{paged_qkv as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::CudaContext;
use apxinf_core::{DType, Result, Tensor};

pub(crate) const DOC_IDS: &[&str] = &["PagedGatedQkvPrepare"];

pub struct PagedGatedQkvArgs<'a> {
    pub query_gate: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub q_gamma: &'a Tensor,
    pub k_gamma: &'a Tensor,
    pub cos_sin: &'a Tensor,
    pub position: &'a Tensor,
    pub pages: &'a Tensor,
    pub query: &'a Tensor,
    pub gate: &'a Tensor,
    pub pool: &'a Tensor,
    pub error_flags: &'a Tensor,
}

/// Q16/KV2/D256 with per-head `[Q256,gate256]` layout, partial neox RoPE64.
///
/// BF16/F16 query-gate `[tokens,16,512]`, K/V `[tokens,2,256]`, raw zero-centered
/// norm weights `[256]`; FP32 cos32/sin32 table `[capacity,64]`. Device prefix
/// position is not advanced. Query/gate outputs `[tokens,16,256]` preserve the
/// source profile; gate and V copy exactly. Mean-square normalization uses
/// FP32, then T rounding. Query and key statistics use four accumulators per
/// lane over two contiguous four-value fragments 128 columns apart, preserving
/// the source's FP32 reduction order. RoPE separately rounds its T cos/sin,
/// products and sum.
///
/// Pool `[2*physical_pages,128,2,width]` has width>=256, a multiple of8. Its
/// unused columns and non-appended rows are untouched. I32 pages
/// `[2,ceil(capacity/128)]` use independent K/V planes; V page IDs already
/// include the physical-plane offset. Invalid dynamic position zeroes query
/// and gate, writes no KV, and sets sticky bit1. An invalid page pair writes
/// neither plane for that token and sets bit3. Flags are cleared only at the
/// public request boundary. All mutable operands must be disjoint from each
/// other and read-only inputs. The phase owns state acceptance and rollback.
pub fn paged_gated_qkv_prepare(ctx: &CudaContext, args: PagedGatedQkvArgs<'_>) -> Result<()> {
    let input = args.query_gate.shape().dims();
    let pool_shape = args.pool.shape().dims();
    let table_shape = args.cos_sin.shape().dims();
    if input.len() != 3
        || input[1..] != [16, 512]
        || !(1..=32768).contains(&input[0])
        || !matches!(args.query_gate.dtype(), DType::BF16 | DType::F16)
        || table_shape.len() != 2
        || table_shape[1] != 64
        || table_shape[0] < input[0]
        || table_shape[0] > 1048576
        || pool_shape.len() != 4
        || pool_shape[1..3] != [128, 2]
        || pool_shape[0] == 0
        || pool_shape[0] % 2 != 0
        || pool_shape[0] > 32768
        || pool_shape[0] < 2 * table_shape[0].div_ceil(128)
        || !(256..=4096).contains(&pool_shape[3])
        || pool_shape[3] % 8 != 0
    {
        return Err(invalid("unsupported paged gated QKV shape/dtype"));
    }
    let (tokens, capacity, dt) = (input[0], table_shape[0], args.query_gate.dtype());
    let query_gate = tensor_storage(ctx, args.query_gate, dt, &[tokens, 16, 512])?;
    let key = tensor_storage(ctx, args.key, dt, &[tokens, 2, 256])?;
    let value = tensor_storage(ctx, args.value, dt, &[tokens, 2, 256])?;
    let q_gamma = tensor_storage(ctx, args.q_gamma, dt, &[256])?;
    let k_gamma = tensor_storage(ctx, args.k_gamma, dt, &[256])?;
    let cos_sin = tensor_storage(ctx, args.cos_sin, DType::F32, &[capacity, 64])?;
    let position = tensor_storage(ctx, args.position, DType::I32, &[1])?;
    let pages = tensor_storage(ctx, args.pages, DType::I32, &[2, capacity.div_ceil(128)])?;
    let query = tensor_storage(ctx, args.query, dt, &[tokens, 16, 256])?;
    let gate = tensor_storage(ctx, args.gate, dt, &[tokens, 16, 256])?;
    let pool = tensor_storage(ctx, args.pool, dt, pool_shape)?;
    let flags = tensor_storage(ctx, args.error_flags, DType::I32, &[1])?;
    let read_only = [
        (&query_gate, args.query_gate),
        (&key, args.key),
        (&value, args.value),
        (&q_gamma, args.q_gamma),
        (&k_gamma, args.k_gamma),
        (&cos_sin, args.cos_sin),
        (&position, args.position),
        (&pages, args.pages),
    ];
    let writes = [
        (&query, args.query),
        (&gate, args.gate),
        (&pool, args.pool),
        (&flags, args.error_flags),
    ];
    let range = |buffer: &crate::CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
        let start = buffer.ptr() as usize;
        Ok((
            start,
            start
                .checked_add(tensor.size_in_bytes())
                .ok_or_else(|| invalid("paged QKV address overflow"))?,
        ))
    };
    for (i, (output, tensor)) in writes.iter().enumerate() {
        let (a, b) = range(output, tensor)?;
        for (input, tensor) in read_only.iter().chain(writes[..i].iter()) {
            let (c, d) = range(input, tensor)?;
            if a < d && c < b {
                return Err(invalid(
                    "paged gated QKV mutable operand overlaps another operand",
                ));
            }
        }
    }
    let spec = abi::Spec {
        version: abi::VERSION,
        dtype: dtype(dt)?,
        tokens: tokens as i64,
        capacity: capacity as i64,
        flat_pages: pool_shape[0] as i64,
        pool_width: pool_shape[3] as i64,
    };
    let bindings = abi::Bindings {
        query_gate: query_gate.ptr(),
        key: key.ptr(),
        value: value.ptr(),
        q_gamma: q_gamma.ptr(),
        k_gamma: k_gamma.ptr(),
        cos_sin: cos_sin.ptr().cast(),
        position: position.ptr().cast(),
        pages: pages.ptr().cast(),
        query: query.ptr(),
        gate: gate.ptr(),
        pool: pool.ptr(),
        error_flags: flags.ptr().cast(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_paged_gated_qkv_prepare(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

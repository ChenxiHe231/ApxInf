//! Mean-compressed attention-index preparation, with explicit profile rounding.
use crate::ffi::abi::{block_indexer as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::ops::quantization::cast;
use crate::transfers::{matrix_rows, zero_cuda};
use crate::CudaContext;
use apxinf_core::{DType, Error, Result, Tensor};

pub(crate) const DOC_IDS: &[&str] = &["BlockIndexerPrepare", "BlockIndexerSelect"];

pub struct BlockIndexerPrepareArgs<'a> {
    pub projection: &'a Tensor,
    pub q_gamma: &'a Tensor,
    pub k_gamma: &'a Tensor,
    pub cos_sin: &'a Tensor,
    pub position: &'a Tensor,
    pub query: &'a Tensor,
    pub raw_cache: &'a Tensor,
    pub compressed_cache: &'a Tensor,
    pub error_flags: &'a Tensor,
}

/// Q4/K1 D128, four-token mean compression and partial neox RoPE64.
///
/// Projection `[tokens,640]` and raw gamma `[128]` share BF16/F16 dtype.
/// FP32 `[capacity,64]` stores cos32/sin32; cos/sin round to the profile dtype.
/// Device I32 position is the committed prefix length; this op does not advance
/// it. Query `[tokens,4,128]`, raw cache `[capacity,128]`, and compressed cache
/// `[ceil(capacity/4),128]` are caller-owned and pairwise disjoint. Only appended
/// raw rows and completed four-token blocks are written. Invalid positions zero
/// query and OR bit1 into sticky flags, leaving both caches unchanged. Clear
/// flags once at the public request boundary and check them at completion.
/// No allocation, tuning, JIT, host transfer or synchronization at enqueue.
pub fn block_indexer_prepare(ctx: &CudaContext, args: BlockIndexerPrepareArgs<'_>) -> Result<()> {
    let shape = args.projection.shape().dims();
    let raw = args.raw_cache.shape().dims();
    if shape.len() != 2
        || shape[1] != 640
        || shape[0] == 0
        || shape[0] > 32768
        || raw.len() != 2
        || raw[1] != 128
        || raw[0] < shape[0]
        || raw[0] > 1048576
        || !matches!(args.projection.dtype(), DType::BF16 | DType::F16)
    {
        return Err(invalid("unsupported block indexer prepare shape or dtype"));
    }
    let (tokens, capacity, dt) = (shape[0], raw[0], args.projection.dtype());
    let projection = tensor_storage(ctx, args.projection, dt, &[tokens, 640])?;
    let q_gamma = tensor_storage(ctx, args.q_gamma, dt, &[128])?;
    let k_gamma = tensor_storage(ctx, args.k_gamma, dt, &[128])?;
    let cos_sin = tensor_storage(ctx, args.cos_sin, DType::F32, &[capacity, 64])?;
    let position = tensor_storage(ctx, args.position, DType::I32, &[1])?;
    let query = tensor_storage(ctx, args.query, dt, &[tokens, 4, 128])?;
    let raw_cache = tensor_storage(ctx, args.raw_cache, dt, &[capacity, 128])?;
    let compressed_cache =
        tensor_storage(ctx, args.compressed_cache, dt, &[capacity.div_ceil(4), 128])?;
    let error_flags = tensor_storage(ctx, args.error_flags, DType::I32, &[1])?;
    let read_only = [
        (&projection, args.projection),
        (&q_gamma, args.q_gamma),
        (&k_gamma, args.k_gamma),
        (&cos_sin, args.cos_sin),
        (&position, args.position),
    ];
    let writes = [
        (&query, args.query),
        (&raw_cache, args.raw_cache),
        (&compressed_cache, args.compressed_cache),
        (&error_flags, args.error_flags),
    ];
    let range = |buffer: &crate::CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
        let start = buffer.ptr() as usize;
        Ok((
            start,
            start
                .checked_add(tensor.size_in_bytes())
                .ok_or_else(|| invalid("block indexer address overflow"))?,
        ))
    };
    for (i, (output, tensor)) in writes.iter().enumerate() {
        let (a, b) = range(output, tensor)?;
        for (input, tensor) in read_only.iter().chain(writes[..i].iter()) {
            let (c, d) = range(input, tensor)?;
            if a < d && c < b {
                return Err(invalid(
                    "block indexer mutable storage overlaps another operand",
                ));
            }
        }
    }
    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        dtype: dtype(dt)?,
        tokens: tokens as i64,
        capacity: capacity as i64,
    };
    let bindings = abi::Bindings {
        projection: projection.ptr(),
        q_gamma: q_gamma.ptr(),
        k_gamma: k_gamma.ptr(),
        cos_sin: cos_sin.ptr().cast(),
        position: position.ptr().cast(),
        query: query.ptr(),
        raw_cache: raw_cache.ptr(),
        compressed_cache: compressed_cache.ptr(),
        error_flags: error_flags.ptr().cast(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_block_indexer_prepare(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

pub struct BlockIndexerSelectArgs<'a> {
    pub query: &'a Tensor,
    pub compressed_cache: &'a Tensor,
    pub position: &'a Tensor,
    pub scores: &'a Tensor,
    pub indices: &'a Tensor,
    pub error_flags: &'a Tensor,
    /// Query-tile offset within the original append, whose prefix is `position`.
    pub row_offset: usize,
    /// Token capacity, including the potentially incomplete last block.
    pub capacity: usize,
}

/// Score and select for a bounded tile of at most128 queries, Q4/D128.
///
/// FP32 scores sum four nonnegative head dots and scale by1/sqrt(128).
/// Stable highest512 block membership breaks cutoff ties by ascending block ID.
/// I32 `[rows,2051]` contains ascending selected physical token IDs, the causal
/// incomplete tail and right padding(-1). This packed representation is an
/// exact mask-preserving rewrite of a padded block list followed by its tail.
/// Invisible compressed rows are never read; their scores are -infinity.
/// Position bounds set sticky bit1 and produce invalid indices. Nonfinite
/// visible scores set bit2 and invalidate that row. No implicit state commit.
/// Scratch is caller-owned; no allocation, JIT, tuning or synchronization.
pub fn block_indexer_select(ctx: &CudaContext, args: BlockIndexerSelectArgs<'_>) -> Result<()> {
    let limit = (args.capacity as i64 + 3) / 4;
    let (spec, bindings) = select_bindings(ctx, &args, limit)?;
    unsafe {
        status::check(abi::apxinf_block_indexer_select(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

fn select_bindings(
    ctx: &CudaContext,
    args: &BlockIndexerSelectArgs<'_>,
    group_limit: i64,
) -> Result<(abi::SelectSpec, abi::SelectBindings)> {
    let shape = args.query.shape().dims();
    if shape.len() != 3
        || shape[1..] != [4, 128]
        || !(1..=128).contains(&shape[0])
        || !matches!(args.query.dtype(), DType::BF16 | DType::F16)
        || args.capacity < shape[0]
        || args.capacity > 1048576
        || args.row_offset > args.capacity - shape[0]
    {
        return Err(invalid(
            "unsupported block indexer selection shape or dtype",
        ));
    }
    let (rows, capacity, dt) = (shape[0], args.capacity, args.query.dtype());
    let blocks = capacity.div_ceil(4);
    let query = tensor_storage(ctx, args.query, dt, &[rows, 4, 128])?;
    let compressed = tensor_storage(ctx, args.compressed_cache, dt, &[blocks, 128])?;
    let position = tensor_storage(ctx, args.position, DType::I32, &[1])?;
    let scores = tensor_storage(ctx, args.scores, DType::F32, &[rows, blocks])?;
    let indices = tensor_storage(ctx, args.indices, DType::I32, &[rows, 2051])?;
    let flags = tensor_storage(ctx, args.error_flags, DType::I32, &[1])?;
    let read_only = [
        (&query, args.query),
        (&compressed, args.compressed_cache),
        (&position, args.position),
    ];
    let writes = [
        (&scores, args.scores),
        (&indices, args.indices),
        (&flags, args.error_flags),
    ];
    let range = |buffer: &crate::CudaBuffer, tensor: &Tensor| -> Result<(usize, usize)> {
        let start = buffer.ptr() as usize;
        Ok((
            start,
            start
                .checked_add(tensor.size_in_bytes())
                .ok_or_else(|| invalid("block indexer selection address overflow"))?,
        ))
    };
    for (i, (output, tensor)) in writes.iter().enumerate() {
        let (a, b) = range(output, tensor)?;
        for (input, tensor) in read_only.iter().chain(writes[..i].iter()) {
            let (c, d) = range(input, tensor)?;
            if a < d && c < b {
                return Err(invalid(
                    "block indexer selection mutable storage overlaps another operand",
                ));
            }
        }
    }
    let spec = abi::SelectSpec {
        version: abi::SPEC_VERSION,
        dtype: dtype(dt)?,
        rows: rows as i64,
        capacity: capacity as i64,
        row_offset: args.row_offset as i64,
        group_limit,
    };
    let bindings = abi::SelectBindings {
        query: query.ptr(),
        compressed_cache: compressed.ptr(),
        position: position.ptr().cast(),
        scores: scores.ptr().cast(),
        indices: indices.ptr().cast(),
        error_flags: flags.ptr().cast(),
        stream: ctx.stream().handle(),
    };
    Ok((spec, bindings))
}

/// Scratch for the eager original-order indexer, shared by serial model layers.
pub struct SourceBlockIndexerWorkspace {
    query: Tensor,
    keys: Tensor,
    dots: Tensor,
}

impl SourceBlockIndexerWorkspace {
    pub fn new(ctx: &CudaContext, capacity: usize) -> Result<Self> {
        if !(1..=33792).contains(&capacity) {
            return Err(invalid("unsupported source indexer capacity"));
        }
        let groups = capacity.div_ceil(4);
        Ok(Self {
            query: ctx.allocate_output(vec![128, 512].into(), DType::F32)?,
            keys: ctx.allocate_output(vec![groups, 128].into(), DType::F32)?,
            dots: ctx.allocate_output(vec![128 * 4 * groups, 1].into(), DType::F32)?,
        })
    }

    /// Use the original FP32 dot-product geometry when selection prunes keys.
    /// Only completed cache groups are cast. A possible incomplete group uses a
    /// zero scratch row to preserve the source GEMM's shape without reading the
    /// unwritten cache row.
    pub fn select(
        &self,
        ctx: &CudaContext,
        args: BlockIndexerSelectArgs<'_>,
        prefix: usize,
    ) -> Result<()> {
        let rows = args.query.shape().dims()[0];
        let end = prefix
            .checked_add(args.row_offset)
            .and_then(|start| start.checked_add(rows))
            .filter(|&end| end <= args.capacity)
            .ok_or_else(|| invalid("source indexer position exceeds capacity"))?;
        let complete = end / 4;
        if complete <= 512 {
            let limit = ((args.capacity as i64 + 3) / 4).min(512);
            let (spec, bindings) = select_bindings(ctx, &args, limit)?;
            return unsafe {
                status::check(abi::apxinf_block_indexer_select(
                    ctx.runtime(),
                    &spec,
                    &bindings,
                ))
            };
        }
        let (spec, bindings) = select_bindings(ctx, &args, (args.capacity as i64 + 3) / 4)?;

        let groups = end.div_ceil(4);
        let query = matrix_rows(ctx, &self.query, 0, rows)?.reshape(vec![rows, 4, 128])?;
        cast(ctx, args.query, &query)?;
        let cache = matrix_rows(ctx, args.compressed_cache, 0, complete)?;
        let keys_complete = matrix_rows(ctx, &self.keys, 0, complete)?;
        cast(ctx, &cache, &keys_complete)?;
        if complete < groups {
            zero_cuda(ctx, &matrix_rows(ctx, &self.keys, complete, 1)?)?;
        }
        let keys = matrix_rows(ctx, &self.keys, 0, groups)?;
        let dots = matrix_rows(ctx, &self.dots, 0, rows * 4 * groups)?
            .reshape(vec![rows, 4, groups])?;
        let query = tensor_storage(ctx, &query, DType::F32, &[rows, 4, 128])?;
        let keys = tensor_storage(ctx, &keys, DType::F32, &[groups, 128])?;
        let dots = tensor_storage(ctx, &dots, DType::F32, &[rows, 4, groups])?;
        ctx.cublas()
            .batched_query_key_dot(&query, &keys, &dots, rows as i32, 4, groups as i32, 128)
            .map_err(Error::Cuda)?;
        unsafe {
            status::check(abi::apxinf_block_indexer_rank_source(
                ctx.runtime(),
                &spec,
                &bindings,
                dots.ptr().cast(),
                prefix as i64,
            ))
        }
    }
}

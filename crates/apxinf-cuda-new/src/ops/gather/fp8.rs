use crate::ffi::abi::{gather_fp8 as abi, status};
use crate::ops::gemm::contracts::{dtype, invalid, tensor_storage};
use crate::CudaContext;
use apxinf_core::{DType, Result, Tensor};

pub struct Fp8EmbeddingGatherArgs<'a> {
    /// Original E4M3 bytes `[table_rows, cols]`, retained resident by the caller.
    pub table: &'a Tensor,
    /// I32 `[rows]`; invalid rows produce zeros, as in plain embedding lookup.
    pub ids: &'a Tensor,
    /// Preallocated BF16 or F16 `[rows, cols]`.
    pub output: &'a Tensor,
    /// Original finite positive F32 scalar scale. No extra quantization.
    pub scale: f32,
}

/// Look up only selected FP8 rows, multiply decoded values by the scalar scale
/// in FP32 and cast to output dtype. No full-table dequantization or staging.
pub fn fp8_embedding_gather(ctx: &CudaContext, args: Fp8EmbeddingGatherArgs<'_>) -> Result<()> {
    let td = args.table.shape().dims();
    let od = args.output.shape().dims();
    if td.len() != 2
        || od.len() != 2
        || td[1] != od[1]
        || td.contains(&0)
        || od.contains(&0)
        || !matches!(args.output.dtype(), DType::F16 | DType::BF16)
        || !(args.scale.is_finite() && args.scale > 0.0)
    {
        return Err(invalid(
            "invalid FP8 embedding shapes, output dtype or scale",
        ));
    }
    let (vocab, cols, rows) = (td[0], td[1], od[0]);
    for extent in [vocab, cols, rows] {
        i32::try_from(extent).map_err(|_| invalid("FP8 embedding extent exceeds kernel range"))?;
    }
    let table = tensor_storage(ctx, args.table, DType::F8E4M3, td)?;
    let ids = tensor_storage(ctx, args.ids, DType::I32, &[rows])?;
    let output = tensor_storage(ctx, args.output, args.output.dtype(), od)?;
    let start = output.ptr() as usize;
    let end = start
        .checked_add(args.output.size_in_bytes())
        .ok_or_else(|| invalid("FP8 output address overflow"))?;
    for (buffer, bytes) in [
        (&table, args.table.size_in_bytes()),
        (&ids, args.ids.size_in_bytes()),
    ] {
        let a = buffer.ptr() as usize;
        let z = a
            .checked_add(bytes)
            .ok_or_else(|| invalid("FP8 input address overflow"))?;
        if start < z && a < end {
            return Err(invalid("FP8 embedding output overlaps read-only storage"));
        }
    }
    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        output_dtype: dtype(args.output.dtype())?,
        rows: rows as i64,
        cols: cols as i64,
        table_rows: vocab as i64,
    };
    let bindings = abi::Bindings {
        table: table.ptr().cast(),
        ids: ids.ptr().cast(),
        output: output.ptr(),
        stream: ctx.stream().handle(),
        scale: args.scale,
    };
    unsafe {
        status::check(abi::apxinf_fp8_embedding_launch(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

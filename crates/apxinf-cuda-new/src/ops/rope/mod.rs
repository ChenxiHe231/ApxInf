pub(crate) mod contracts;
mod decode;
mod fixed;
pub(crate) mod launch;
mod multimodal;
mod partial;
mod qkv;
mod rms_precomputed;
mod rope;
pub use rms_precomputed::rms_norm_apply_precomputed;

pub use contracts::{RopeArgs, RopeSemantic};
pub use decode::{
    decode_rope, decode_rotation, DecodeRopeArgs, DecodeRotationArgs, DecodeRotationPosition,
};
pub use fixed::*;
pub use multimodal::{
    multimodal_rope, split_qkv_axial_rope, split_qkv_mrope_cache, AxialRopeArgs, AxialRopeNumerics,
    MropeCacheArgs, MultimodalRopeArgs,
};
pub use partial::{partial_rope, rotary_dim};
pub use qkv::{split_grouped_qkv, split_qkv_cache, GroupedQkvRopeArgs, QkvCacheRopeArgs};
pub use rope::{
    apply_batched as execute_batched, apply_mrope as execute_mrope, apply_vision_2d, rope,
};
pub(crate) use rope::apply_precomputed;

/// Device FP32 text rotary table with 32 cosine and 32 sine columns.
/// Intended for model loading or preparation outside graph capture.
pub fn text_rotary_table(
    ctx: &crate::CudaContext,
    inverse_frequency: &[f32; 32],
    rows: usize,
) -> apxinf_core::Result<apxinf_core::Tensor> {
    use crate::ffi::abi::{rope as abi, status};
    use apxinf_core::{DType, Error};

    if !(1..=33792).contains(&rows) || inverse_frequency.iter().any(|value| !value.is_finite()) {
        return Err(contracts::invalid("invalid text rotary table rows or frequencies"));
    }
    if !crate::workspace::may_prepare_native_resources() {
        return Err(contracts::invalid("text rotary table must be built outside capture"));
    }
    ctx.stream().set_current_device().map_err(Error::Cuda)?;
    let table = ctx.allocate_output(vec![rows, 64].into(), DType::F32)?;
    let buffer = contracts::tensor_storage(ctx, &table, DType::F32, rows * 64)?;
    unsafe {
        status::check(abi::apxinf_rope_text_table_f32(
            inverse_frequency.as_ptr(),
            buffer.ptr().cast(),
            rows as i32,
            ctx.stream().handle(),
        ))?;
    }
    Ok(table)
}

#[cfg(test)]
pub(crate) const DOC_IDS: &[&str] = &["RmsNormPrecomputedRoPE"];

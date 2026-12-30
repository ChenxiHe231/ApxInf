//! Checkpoint-fixed text RoPE constants, materialized once during loading.
//! The three text axes have identical positions, so recomposition is identity.
use apxinf_core::{Error, Result, Tensor};

#[cfg(feature = "cuda")]
use apxinf_cuda_new::CudaContext;

// Original Transformers 5.27.1 CUDA inverse-frequency F32 bits for the
// pinned Qwen4 checkpoint: theta=10^7 and rotary_dim=64.
const INVERSE_FREQUENCY: [u32; 32] = [
    0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
    0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
    0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c56, 0x34f3499d, 0x3493048e, 0x3431af44,
];

/// Generate the host F32 rotary table with cosines followed by sines.
pub fn text_rotary_table(capacity: usize) -> Result<Tensor> {
    if !(1..=33792).contains(&capacity) {
        return Err(Error::Contract("invalid Qwen4 text rotary capacity"));
    }
    let mut host_inverse_frequency = INVERSE_FREQUENCY;
    // The original host FP32 pow/reciprocal produces one greater ULP here.
    host_inverse_frequency[28] += 1;
    let mut values = vec![0.0f32; capacity * 64];
    for (position, row) in values.chunks_exact_mut(64).enumerate() {
        for (pair, bits) in host_inverse_frequency.iter().enumerate() {
            let angle = position as f32 * f32::from_bits(*bits);
            row[pair] = angle.cos();
            row[32 + pair] = angle.sin();
        }
    }
    Tensor::from_f32(vec![capacity, 64], &values)
}

/// Use CUDA sin/cos during preparation to preserve the device source rounding.
#[cfg(feature = "cuda")]
pub(super) fn text_rotary_table_cuda(ctx: &CudaContext, capacity: usize) -> Result<Tensor> {
    apxinf_cuda_new::ops::rope::text_rotary_table(ctx, &INVERSE_FREQUENCY.map(f32::from_bits), capacity)
}

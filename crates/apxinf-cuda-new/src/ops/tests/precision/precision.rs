//! Torch-golden precision tests for every public L3 operator.
//!
//! Every new L3 operator must add `<op>_all_candidates_match_torch` here,
//! extend `generate_torch_l3_fixtures.py`, and regenerate
//! `torch_l3_fixtures.rs`. Tests compare final L3 outputs only; they must not
//! depend on or prescribe a candidate's internal implementation.

use super::framework::{
    staged_bytes_tensor, staged_zeros_tensor, staged_float_tensor,
    bf16_bits_tensor, bytes_tensor, f16_tensor, f32_tensor, scales, tensor, values, zeros_tensor,
};
use super::l3_behavior::{attention_reference, kv_cache_attention_reference};
use super::*;
use crate::CudaContext;
use apxinf_core::{DType, Tensor};
use std::time::Instant;

#[path = "torch_l3_fixtures.rs"]
mod torch_fixture;

#[path = "torch_split_geglu_fixtures.rs"]
mod split_fixture;

fn u32_buffer(device: usize, values: &[u32]) -> crate::CudaBuffer {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let buffer = crate::CudaBuffer::alloc(bytes.len(), device).unwrap();
    buffer.copy_from_host(&bytes).unwrap();
    buffer
}

fn validate_all_candidates<'a>(
    ctx: &CudaContext,
    args: GemmArgs<'a>,
    semantic: super::contracts::Semantic,
    bias: Option<&'a Tensor>,
    expected: &'a [f32],
) -> apxinf_core::Result<()> {
    let normalized = super::contracts::normalize(ctx, args, semantic, bias)?;
    super::execution::validate_candidates(ctx, &normalized, expected)
}

fn configure_torch_case(args: &mut GemmArgs<'_>, alpha: f32, output_scale: f32) {
    args.alpha = alpha;
    args.output_scale = output_scale;
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
}

#[test]
fn attention_all_candidates_match_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, query_tokens, key_tokens, query_heads, kv_heads, head_dim) = (1, 3, 4, 4, 2, 8);
    let query_values: Vec<_> = (0..batch * query_tokens * query_heads * head_dim)
        .map(|index| ((index * 3 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let key_values: Vec<_> = (0..batch * key_tokens * kv_heads * head_dim)
        .map(|index| ((index * 5 % 19) as f32 - 9.0) / 16.0)
        .collect();
    let value_values: Vec<_> = (0..batch * key_tokens * kv_heads * head_dim)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
        .collect();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let query = tensor(
        0,
        vec![batch, query_tokens, query_heads, head_dim],
        &query_values,
    );
    let key = tensor(0, vec![batch, key_tokens, kv_heads, head_dim], &key_values);
    let value = tensor(
        0,
        vec![batch, key_tokens, kv_heads, head_dim],
        &value_values,
    );
    let mut out = zeros_tensor(
        0,
        vec![batch, query_tokens, query_heads, head_dim],
        DType::BF16,
    );
    let mut args = AttentionArgs::new(&query, &key, &value, &mut out).causal();
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
    let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
    let expected = attention_reference(
        &query_values,
        &key_values,
        &value_values,
        batch,
        query_tokens,
        key_tokens,
        query_heads,
        kv_heads,
        head_dim,
        scale,
        true,
    );
    super::attention_execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
}

// Structured independent reference: only Q/K channel zero is nonzero, so the
// score is a scalar product. V is affine in a key-dependent scalar, making its
// weighted sum exact without an O(Q*K*H*D) reference implementation. Positive
// V and the zero-query case expose unmasked padding in the final key tile.
#[test]
fn attention_dense_d128_real_shapes_all_candidates_match_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let heads = 16;
    for (nq, nk, dim) in [(1764, 512, 128), (1764, 1764, 128), (256, 256, 72)] {
        for zero_query in [false, true] {
            let mut q = vec![0f32; nq * heads * dim];
            let mut k = vec![0f32; nk * heads * dim];
            let mut v = vec![0f32; nk * heads * dim];
            for r in 0..nq {
                for h in 0..heads {
                    q[(r * heads + h) * dim] = if zero_query {
                        0.
                    } else {
                        ((r + h) % 5) as f32 / 2.
                    };
                }
            }
            for c in 0..nk {
                for h in 0..heads {
                    k[(c * heads + h) * dim] = -4. - (c % 17) as f32 / 2.;
                    for d in 0..dim {
                        v[(c * heads + h) * dim + d] =
                            1. + (c % 11) as f32 / 16. + ((h + d) % 5) as f32 / 16.;
                    }
                }
            }
            let scale = 0.125f32; // Deliberately non-default.
            let means: Vec<f32> = (0..5)
                .map(|group| {
                    let q = if zero_query { 0. } else { group as f64 / 2. };
                    let mut numerator = 0f64;
                    let mut denominator = 0f64;
                    for c in 0..nk {
                        let weight = (q * (-4. - (c % 17) as f64 / 2.) * scale as f64).exp();
                        numerator += weight * (c % 11) as f64 / 16.;
                        denominator += weight;
                    }
                    (numerator / denominator) as f32
                })
                .collect();
            let mut expected = vec![0.; q.len()];
            for r in 0..nq {
                for h in 0..heads {
                    for d in 0..dim {
                        expected[(r * heads + h) * dim + d] =
                            1. + means[(r + h) % 5] + ((h + d) % 5) as f32 / 16.;
                    }
                }
            }
            let query = tensor(0, vec![1, nq, heads, dim], &q);
            let key = tensor(0, vec![1, nk, heads, dim], &k);
            let value = tensor(0, vec![1, nk, heads, dim], &v);
            let mut out = zeros_tensor(0, vec![1, nq, heads, dim], DType::BF16);
            let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
            args.scale = scale;
            args.policy.allow_fallback = false;
            args.policy.graph_safe = true;
            let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
            super::attention_execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
        }
    }
}

#[test]
fn attention_dense_d384_real_shapes_all_candidates_match_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let heads = 1;
    for (batch, nq, nk, dim) in [
        (1, 784, 784, 384),
        (4, 784, 784, 384),
        (4, 129, 131, 384),
        (1, 3, 7, 384),
    ] {
        for zero_query in [false, true] {
            let mut q = vec![0f32; nq * heads * dim];
            let mut k = vec![0f32; nk * heads * dim];
            let mut v = vec![0f32; nk * heads * dim];
            for r in 0..nq {
                for h in 0..heads {
                    q[(r * heads + h) * dim] = if zero_query {
                        0.
                    } else {
                        ((r + h) % 5) as f32 / 2.
                    };
                }
            }
            for c in 0..nk {
                for h in 0..heads {
                    k[(c * heads + h) * dim] = -4. - (c % 17) as f32 / 2.;
                    for d in 0..dim {
                        v[(c * heads + h) * dim + d] =
                            1. + (c % 11) as f32 / 16. + ((h + d) % 5) as f32 / 16.;
                    }
                }
            }
            let scale = 0.125f32; // Deliberately non-default.
            let means: Vec<f32> = (0..5)
                .map(|group| {
                    let q = if zero_query { 0. } else { group as f64 / 2. };
                    let mut numerator = 0f64;
                    let mut denominator = 0f64;
                    for c in 0..nk {
                        let weight = (q * (-4. - (c % 17) as f64 / 2.) * scale as f64).exp();
                        numerator += weight * (c % 11) as f64 / 16.;
                        denominator += weight;
                    }
                    (numerator / denominator) as f32
                })
                .collect();
            let mut expected = vec![0.; q.len()];
            for r in 0..nq {
                for h in 0..heads {
                    for d in 0..dim {
                        expected[(r * heads + h) * dim + d] =
                            1. + means[(r + h) % 5] + ((h + d) % 5) as f32 / 16.;
                    }
                }
            }
            // Distinct V offsets expose incorrect per-batch strides or mixing.
            let q: Vec<_> = q.iter().copied().cycle().take(batch * q.len()).collect();
            let k: Vec<_> = k.iter().copied().cycle().take(batch * k.len()).collect();
            let v: Vec<_> = (0..batch)
                .flat_map(|b| v.iter().map(move |&x| x + b as f32 / 4.))
                .collect();
            let expected: Vec<_> = (0..batch)
                .flat_map(|b| expected.iter().map(move |&x| x + b as f32 / 4.))
                .collect();
            let query = tensor(0, vec![batch, nq, heads, dim], &q);
            let key = tensor(0, vec![batch, nk, heads, dim], &k);
            let value = tensor(0, vec![batch, nk, heads, dim], &v);
            let mut out = zeros_tensor(0, vec![batch, nq, heads, dim], DType::BF16);
            let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
            args.scale = scale;
            args.policy.allow_fallback = false;
            args.policy.graph_safe = true;
            let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
            super::attention_execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
        }
    }
}

#[test]
fn kv_cache_attention_all_candidates_match_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, query_tokens, valid_key_tokens, key_capacity, heads, head_dim) = (2, 2, 4, 6, 2, 8);
    let query_values: Vec<_> = (0..batch * query_tokens * heads * head_dim)
        .map(|index| ((index * 3 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let key_values: Vec<_> = (0..batch * key_capacity * heads * head_dim)
        .map(|index| ((index * 5 % 19) as f32 - 9.0) / 16.0)
        .collect();
    let value_values: Vec<_> = (0..batch * key_capacity * heads * head_dim)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
        .collect();
    let query = tensor(0, vec![batch, query_tokens, heads, head_dim], &query_values);
    let key = tensor(0, vec![batch, key_capacity, heads, head_dim], &key_values);
    let value = tensor(0, vec![batch, key_capacity, heads, head_dim], &value_values);
    let mut out = zeros_tensor(0, vec![batch, query_tokens, heads, head_dim], DType::BF16);
    let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out);
    args.valid_key_tokens = valid_key_tokens;
    args.query_start = 1;
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
    let normalized = super::normalize_kv_cache_attention(&ctx, args).unwrap();
    let expected = kv_cache_attention_reference(
        &query_values,
        &key_values,
        &value_values,
        batch,
        query_tokens,
        valid_key_tokens,
        key_capacity,
        heads,
        heads,
        head_dim,
        1,
        1.0 / (head_dim as f32).sqrt(),
        true,
    );
    super::attention_execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
}

#[test]
fn kv_cache_cold_fa2_fallback_matches_reference_without_autotune() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (queries, keys, heads, dim) = (3, 17, 2, 128);
    let q: Vec<_> = (0..queries * heads * dim)
        .map(|i| ((i * 3 % 17) as f32 - 8.0) / 16.0).collect();
    let k: Vec<_> = (0..keys * heads * dim)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) / 16.0).collect();
    let v: Vec<_> = (0..keys * heads * dim)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 16.0).collect();
    let query = tensor(0, vec![1, queries, heads, dim], &q);
    let key = tensor(0, vec![1, keys, heads, dim], &k);
    let value = tensor(0, vec![1, keys, heads, dim], &v);
    let mut out = zeros_tensor(0, vec![1, queries, heads, dim], DType::BF16);
    let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out);
    args.valid_key_tokens = keys;
    args.query_start = keys - queries;
    args.policy.online_tune = false;
    args.policy.cache_dir = Some(String::new());
    let execution = super::attention_execution::prepare(
        &ctx, super::normalize_kv_cache_attention(&ctx, args).unwrap(),
    ).unwrap();
    assert!(execution.summary().starts_with("flash-attention-2-kv-cache "));
    assert!(execution.summary().contains("source=fallback"));
    execution.enqueue_for_test().unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue_for_test()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    let expected = kv_cache_attention_reference(
        &q, &k, &v, 1, queries, keys, keys, heads, heads, dim,
        keys - queries, 1.0 / (dim as f32).sqrt(), true,
    );
    for (actual, expected) in values(&out).iter().zip(&expected) {
        assert!((actual - expected).abs() < 0.01,
                "FA2 fallback mismatch: {actual} vs {expected}");
    }
}

#[test]
fn fp8_cold_fallback_keeps_weights_packed_and_matches_reference() {
    let ctx = CudaContext::new_with_autotune(0, false).unwrap();
    let (m, k, n) = (3, 256, 512);
    let a = bytes_tensor(0, vec![m, k], DType::F8E4M3, &vec![0x38; m * k]);
    let b = bytes_tensor(0, vec![k, n], DType::F8E4M3, &vec![0x38; k * n]);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    args.alpha = 0.375;
    args.policy.cache_dir = Some(String::new());
    args.policy.online_tune = false;
    let execution = super::execution::prepare(
        &ctx, super::contracts::normalize(&ctx, args, super::contracts::Semantic::Gemm, None).unwrap(),
    ).unwrap();
    assert!(execution.summary().starts_with("cutlass-fp8-baseline config=0 workspace=0 "));
    execution.enqueue().unwrap();
    let graph = crate::capture(&ctx, || execution.enqueue()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(values(&out).iter().all(|&v| v == 96.0));
}

#[test]
fn segmented_attention_all_candidates_match_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let (tokens, heads, head_dim) = (4, 2, 8);
    let query_values: Vec<_> = (0..tokens * heads * head_dim)
        .map(|index| ((index * 3 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let key_values: Vec<_> = (0..tokens * heads * head_dim)
        .map(|index| ((index * 5 % 19) as f32 - 9.0) / 16.0)
        .collect();
    let value_values: Vec<_> = (0..tokens * heads * head_dim)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 16.0)
        .collect();
    let query = tensor(0, vec![tokens, heads, head_dim], &query_values);
    let key = tensor(0, vec![tokens, heads, head_dim], &key_values);
    let value = tensor(0, vec![tokens, heads, head_dim], &value_values);
    let mut out = zeros_tensor(0, vec![tokens, heads, head_dim], DType::BF16);
    let host_offsets = [0, 2, 2, 4];
    let offsets = u32_buffer(0, &host_offsets);
    let mut args =
        SegmentedAttentionArgs::new(&query, &key, &value, &mut out, &offsets, &host_offsets);
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
    let normalized = super::normalize_segmented_attention(&ctx, args).unwrap();
    let elements_per_segment = 2 * heads * head_dim;
    let mut expected = attention_reference(
        &query_values[..elements_per_segment],
        &key_values[..elements_per_segment],
        &value_values[..elements_per_segment],
        1,
        2,
        2,
        heads,
        heads,
        head_dim,
        1.0 / (head_dim as f32).sqrt(),
        false,
    );
    expected.extend(attention_reference(
        &query_values[elements_per_segment..],
        &key_values[elements_per_segment..],
        &value_values[elements_per_segment..],
        1,
        2,
        2,
        heads,
        heads,
        head_dim,
        1.0 / (head_dim as f32).sqrt(),
        false,
    ));
    super::attention_execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
}

#[test]
fn attention_sm100_fmha_candidate_matches_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, tokens, heads, head_dim) = (1, 256, 16, 72);
    let elements = batch * tokens * heads * head_dim;
    let query = tensor(
        0,
        vec![batch, tokens, heads, head_dim],
        &vec![0.0; elements],
    );
    let key = tensor(
        0,
        vec![batch, tokens, heads, head_dim],
        &vec![0.0; elements],
    );
    let value = tensor(
        0,
        vec![batch, tokens, heads, head_dim],
        &vec![1.0; elements],
    );
    let mut out = zeros_tensor(0, vec![batch, tokens, heads, head_dim], DType::BF16);
    let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
    let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
    super::attention_execution::validate_candidates(&ctx, &normalized, &vec![1.0; elements])
        .unwrap();
}

#[test]
fn attention_f16_vision_recipe_miss_uses_fa2_and_matches_reference() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, tokens, heads, head_dim) = (1, 256, 16, 72);
    let elements = batch * tokens * heads * head_dim;
    let shape = vec![batch, tokens, heads, head_dim];
    let query = f16_tensor(0, shape.clone(), &vec![0.0; elements]);
    let key = f16_tensor(0, shape.clone(), &vec![0.0; elements]);
    let value = f16_tensor(0, shape.clone(), &vec![1.0; elements]);
    let mut out = zeros_tensor(0, shape, DType::F16);
    let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
    args.policy.online_tune = false;
    args.policy.cache_dir = Some(String::new());
    args.policy.graph_safe = true;
    let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
    super::attention_execution::validate_candidates(&ctx, &normalized, &vec![1.0; elements])
        .unwrap();
    let execution = super::attention_execution::prepare(&ctx, normalized).unwrap();
    assert!(
        execution.summary().starts_with("flash-attention-2 "),
        "unexpected F16 vision provider: {}",
        execution.summary()
    );
}

#[test]
fn attention_f16_language_mqa_uses_fa2() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, tokens, query_heads, kv_heads, head_dim) = (1, 522, 8, 1, 256);
    let query_shape = vec![batch, tokens, query_heads, head_dim];
    let kv_shape = vec![batch, tokens, kv_heads, head_dim];
    let query = zeros_tensor(0, query_shape.clone(), DType::F16);
    let key = zeros_tensor(0, kv_shape.clone(), DType::F16);
    let value = zeros_tensor(0, kv_shape, DType::F16);
    let mut out = zeros_tensor(0, query_shape, DType::F16);
    let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
    args.policy.allow_fallback = false;
    let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
    let execution = super::attention_execution::prepare(&ctx, normalized).unwrap();
    assert!(
        execution.summary().starts_with("flash-attention-2 "),
        "unexpected F16 language MQA provider: {}",
        execution.summary()
    );
}

#[test]
fn attention_f16_action_cache_uses_fa2() {
    let ctx = CudaContext::new(0).unwrap();
    let (batch, query_tokens, key_tokens, key_capacity, query_heads, kv_heads, head_dim) =
        (1, 10, 532, 640, 8, 1, 256);
    let query_shape = vec![batch, query_tokens, query_heads, head_dim];
    let cache_shape = vec![batch, key_capacity, kv_heads, head_dim];
    let query = zeros_tensor(0, query_shape.clone(), DType::F16);
    let key = zeros_tensor(0, cache_shape.clone(), DType::F16);
    let value = f16_tensor(
        0,
        cache_shape.clone(),
        &vec![1.0; batch * key_capacity * kv_heads * head_dim],
    );
    let mut out = zeros_tensor(0, query_shape.clone(), DType::F16);
    let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out).non_causal();
    args.valid_key_tokens = key_tokens;
    args.policy.allow_fallback = false;
    let normalized = super::normalize_kv_cache_attention(&ctx, args).unwrap();
    super::attention_execution::validate_candidates(
        &ctx,
        &normalized,
        &vec![1.0; batch * query_tokens * query_heads * head_dim],
    )
    .unwrap();
    let execution = super::attention_execution::prepare(&ctx, normalized).unwrap();
    assert!(
        execution
            .summary()
            .starts_with("flash-attention-2-split-kv ")
            || execution
                .summary()
                .starts_with("flash-attention-2-kv-cache "),
        "unexpected F16 action KV-cache provider: {}",
        execution.summary()
    );
}

#[test]
fn attention_bf16_qwen35_causal_cache_uses_fa2() {
    let ctx = CudaContext::new(0).unwrap();
    for (query_tokens, key_tokens) in [(128, 128), (1, 129)] {
        let query_shape = vec![1, query_tokens, 16, 256];
        let cache_shape = vec![1, key_tokens, 2, 256];
        let query = zeros_tensor(0, query_shape.clone(), DType::BF16);
        let key = zeros_tensor(0, cache_shape.clone(), DType::BF16);
        let value = zeros_tensor(0, cache_shape, DType::BF16);
        let mut out = zeros_tensor(0, query_shape, DType::BF16);
        let mut args = KvCacheAttentionArgs::new(&query, &key, &value, &mut out);
        args.policy.allow_fallback = false;
        let normalized = super::normalize_kv_cache_attention(&ctx, args).unwrap();
        let execution = super::attention_execution::prepare(&ctx, normalized).unwrap();
        assert!(
            execution.summary().starts_with("flash-attention-2"),
            "unexpected Qwen3.5 BF16 KV-cache provider: {}",
            execution.summary()
        );
    }
}

#[test]
#[ignore = "Thor-only performance characterization"]
fn profile_pi05_f16_attention_shapes() {
    fn measure(
        ctx: &CudaContext,
        execution: &super::attention_execution::Execution,
        iterations: usize,
    ) -> f64 {
        for _ in 0..20 {
            execution.enqueue_for_test().unwrap();
        }
        ctx.synchronize().unwrap();
        let start = Instant::now();
        for _ in 0..iterations {
            execution.enqueue_for_test().unwrap();
        }
        ctx.synchronize().unwrap();
        start.elapsed().as_secs_f64() * 1_000.0 / iterations as f64
    }

    let ctx = CudaContext::new(0).unwrap();

    let vision_shape = vec![2, 256, 16, 72];
    let vision_q = zeros_tensor(0, vision_shape.clone(), DType::F16);
    let vision_k = zeros_tensor(0, vision_shape.clone(), DType::F16);
    let vision_v = zeros_tensor(0, vision_shape.clone(), DType::F16);
    let mut vision_out = zeros_tensor(0, vision_shape, DType::F16);
    let vision = super::attention_execution::prepare(
        &ctx,
        super::attention_contracts::normalize(
            &ctx,
            AttentionArgs::new(&vision_q, &vision_k, &vision_v, &mut vision_out),
        )
        .unwrap(),
    )
    .unwrap();

    let language_q_shape = vec![1, 522, 8, 256];
    let language_kv_shape = vec![1, 522, 1, 256];
    let language_q = zeros_tensor(0, language_q_shape.clone(), DType::F16);
    let language_k = zeros_tensor(0, language_kv_shape.clone(), DType::F16);
    let language_v = zeros_tensor(0, language_kv_shape, DType::F16);
    let mut language_out = zeros_tensor(0, language_q_shape, DType::F8E4M3);
    let mut language_args =
        AttentionArgs::new(&language_q, &language_k, &language_v, &mut language_out);
    language_args.output_scale = 1.0 / 16.0;
    let language = super::attention_execution::prepare(
        &ctx,
        super::attention_contracts::normalize(&ctx, language_args).unwrap(),
    )
    .unwrap();

    let action_q_shape = vec![1, 10, 8, 256];
    let action_kv_shape = vec![1, 532, 1, 256];
    let action_q = zeros_tensor(0, action_q_shape.clone(), DType::F16);
    let action_k = zeros_tensor(0, action_kv_shape.clone(), DType::F16);
    let action_v = zeros_tensor(0, action_kv_shape, DType::F16);
    let mut action_out = zeros_tensor(0, action_q_shape, DType::F16);
    let action_args =
        KvCacheAttentionArgs::new(&action_q, &action_k, &action_v, &mut action_out).non_causal();
    let action = super::attention_execution::prepare(
        &ctx,
        super::normalize_kv_cache_attention(&ctx, action_args).unwrap(),
    )
    .unwrap();

    let vision_ms = measure(&ctx, &vision, 200);
    let language_ms = measure(&ctx, &language, 200);
    let action_ms = measure(&ctx, &action, 500);
    let weighted_ms = 27.0 * vision_ms + 17.0 * language_ms + 180.0 * action_ms;
    eprintln!(
        "PI0.5 Attention profile: vision={vision_ms:.6}ms ({}) language={language_ms:.6}ms ({}) action={action_ms:.6}ms ({}) weighted={weighted_ms:.3}ms",
        vision.summary(),
        language.summary(),
        action.summary()
    );
}

#[test]
fn attention_f16_mqa_522_uses_direct_e4m3_fa2() {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm < 100 {
        return;
    }
    let (batch, tokens, query_heads, kv_heads, head_dim) = (1, 522, 8, 1, 256);
    let query_shape = vec![batch, tokens, query_heads, head_dim];
    let kv_shape = vec![batch, tokens, kv_heads, head_dim];
    let query = f16_tensor(
        0,
        query_shape.clone(),
        &vec![0.0; batch * tokens * query_heads * head_dim],
    );
    let key = f16_tensor(
        0,
        kv_shape.clone(),
        &vec![0.0; batch * tokens * kv_heads * head_dim],
    );
    let value = f16_tensor(
        0,
        kv_shape,
        &vec![1.0; batch * tokens * kv_heads * head_dim],
    );
    let mut out = zeros_tensor(0, query_shape, DType::F8E4M3);
    let output_scale = 1.0 / 16.0;
    let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
    args.output_scale = output_scale;
    args.policy.allow_fallback = false;
    args.policy.graph_safe = true;
    let normalized = super::attention_contracts::normalize(&ctx, args).unwrap();
    let expected = vec![1.0; batch * tokens * query_heads * head_dim];
    super::attention_execution::validate_candidates(&ctx, &normalized, &expected).unwrap();
    let execution = super::attention_execution::prepare(&ctx, normalized).unwrap();
    assert!(
        execution
            .summary()
            .starts_with("flash-attention-2-f16-e4m3-522 "),
        "unexpected direct-E4M3 provider: {}",
        execution.summary()
    );
    drop(execution);
    let mut args = AttentionArgs::new(&query, &key, &value, &mut out);
    args.output_scale = output_scale;
    args.policy.allow_fallback = false;
    super::attention(&ctx, args).unwrap();

    let output = crate::CudaBuffer::from_tensor(&out).unwrap();
    let mut bytes = vec![0; output.len()];
    output.copy_to_host(&mut bytes).unwrap();
    // E4M3 encodes 1.0 / output_scale = 16.0 as 0x58.
    assert!(bytes.iter().all(|&value| value == 0x58));
}

#[test]
fn torch_validation_requires_the_l3_output_shape() {
    let ctx = CudaContext::new(0).unwrap();
    let a = tensor(0, vec![2, 3], &[1.0; 6]);
    let b = tensor(0, vec![3, 4], &[1.0; 12]);
    let mut out = tensor(0, vec![2, 4], &[0.0; 8]);
    let args = GemmArgs::new(&a, &b, &mut out);
    let error = validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::Gemm,
        None,
        &[1.0; 7],
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("Torch validation output does not match"));
}

#[test]
fn gemm_all_candidates_match_torch() {
    use torch_fixture as f;

    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_bits_tensor(0, vec![f::M, f::K], f::BF16_A);
    let b = bf16_bits_tensor(0, vec![f::K, f::N], f::BF16_B);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    configure_torch_case(&mut args, f::BF16_ALPHA, f::BF16_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::Gemm,
        None,
        f::BF16_GEMM,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::F8E4M3, f::FP8_A);
    let b = bytes_tensor(0, vec![f::K, f::N], DType::F8E4M3, f::FP8_B);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F16);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    configure_torch_case(&mut args, f::FP8_UNIT_ALPHA, f::FP8_UNIT_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::Gemm,
        None,
        f::FP8_UNIT_GEMM,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::F8E4M3, f::FP8_A);
    let b = bytes_tensor(0, vec![f::K, f::N], DType::F8E4M3, f::FP8_B);
    let row_scales = scales(0, f::ROW_SCALES);
    let channel_scales = scales(0, f::CHANNEL_SCALES);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out);
    configure_torch_case(&mut args, f::FP8_SCALED_ALPHA, f::FP8_SCALED_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::Gemm,
        None,
        f::FP8_SCALED_GEMM,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::I8, f::W8A8_A);
    let b = bytes_tensor(0, vec![f::K, f::N], DType::I8, f::W8A8_B);
    let row_scales = scales(0, f::ROW_SCALES);
    let channel_scales = scales(0, f::CHANNEL_SCALES);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::BF16);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out);
    configure_torch_case(&mut args, f::W8A8_ALPHA, f::W8A8_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::Gemm,
        None,
        f::W8A8_GEMM,
    )
    .unwrap();
}

#[test]
fn gemm_bias_all_candidates_match_torch() {
    use torch_fixture as f;

    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_bits_tensor(0, vec![f::M, f::K], f::BF16_A);
    let b = bf16_bits_tensor(0, vec![f::K, f::N], f::BF16_B);
    let bias = bf16_bits_tensor(0, vec![f::N], f::BF16_BIAS);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    configure_torch_case(&mut args, f::BF16_ALPHA, f::BF16_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmBias,
        Some(&bias),
        f::BF16_GEMM_BIAS,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::F8E4M3, f::FP8_A);
    let b = bytes_tensor(0, vec![f::K, f::N], DType::F8E4M3, f::FP8_B);
    let bias = f32_tensor(0, vec![f::N], f::FP8_BIAS);
    let row_scales = scales(0, f::ROW_SCALES);
    let channel_scales = scales(0, f::CHANNEL_SCALES);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out);
    configure_torch_case(&mut args, f::FP8_SCALED_ALPHA, f::FP8_SCALED_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmBias,
        Some(&bias),
        f::FP8_SCALED_GEMM_BIAS,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::I8, f::W8A8_A);
    let b = bytes_tensor(0, vec![f::K, f::N], DType::I8, f::W8A8_B);
    let bias = bf16_bits_tensor(0, vec![f::N], f::BF16_BIAS);
    let row_scales = scales(0, f::ROW_SCALES);
    let channel_scales = scales(0, f::CHANNEL_SCALES);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::BF16);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out);
    configure_torch_case(&mut args, f::W8A8_ALPHA, f::W8A8_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmBias,
        Some(&bias),
        f::W8A8_GEMM_BIAS,
    )
    .unwrap();
}

#[test]
fn gemm_bias_gelu_all_candidates_match_torch() {
    use torch_fixture as f;

    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_bits_tensor(0, vec![f::M, f::K], f::BF16_A);
    let b = bf16_bits_tensor(0, vec![f::K, f::N], f::BF16_B);
    let bias = bf16_bits_tensor(0, vec![f::N], f::BF16_BIAS);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    configure_torch_case(&mut args, f::BF16_ALPHA, f::BF16_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmBiasGelu,
        Some(&bias),
        f::BF16_GEMM_BIAS_GELU,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::F8E4M3, f::FP8_A);
    let b = bytes_tensor(0, vec![f::K, f::N], DType::F8E4M3, f::FP8_B);
    let bias = f32_tensor(0, vec![f::N], f::FP8_BIAS);
    let row_scales = scales(0, f::ROW_SCALES);
    let channel_scales = scales(0, f::CHANNEL_SCALES);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::row_channel_quantized(&a, &row_scales, &b, &channel_scales, &mut out);
    configure_torch_case(&mut args, f::FP8_SCALED_ALPHA, f::FP8_SCALED_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmBiasGelu,
        Some(&bias),
        f::FP8_SCALED_GEMM_BIAS_GELU,
    )
    .unwrap();
}

#[test]
fn gemm_geglu_all_candidates_match_torch() {
    use torch_fixture as f;

    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_bits_tensor(0, vec![f::M, f::K], f::BF16_A);
    let b = bf16_bits_tensor(0, vec![f::K, 2 * f::N], f::BF16_GEGLU_B);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    configure_torch_case(&mut args, f::BF16_ALPHA, f::BF16_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmGeglu,
        None,
        f::BF16_GEMM_GEGLU,
    )
    .unwrap();

    let ctx = CudaContext::new(0).unwrap();
    let a = bytes_tensor(0, vec![f::M, f::K], DType::F8E4M3, f::FP8_A);
    let b = bytes_tensor(0, vec![f::K, 2 * f::N], DType::F8E4M3, f::FP8_GEGLU_B);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::F32);
    let mut args = GemmArgs::new(&a, &b, &mut out);
    args.quantization = GemmQuantization::Fp8UnitScale;
    configure_torch_case(&mut args, f::FP8_UNIT_ALPHA, f::FP8_UNIT_OUTPUT_SCALE);
    validate_all_candidates(
        &ctx,
        args,
        super::contracts::Semantic::GemmGeglu,
        None,
        f::FP8_UNIT_GEMM_GEGLU,
    )
    .unwrap();
}

#[test]
fn gemm_geglu_three_view_all_candidates_match_torch() {
    use split_fixture as fixture;

    let ctx = CudaContext::new(0).unwrap();
    // T10 (768 patches + 10) and T21 (768 patches + 21) three-view rows.
    for rows in [778usize, 789] {
        let (inner, width) = (2048, 16384);
        let mut activation = vec![0u8; rows * inner];
        let mut weight = vec![0u8; inner * width * 2];
        for row in 0..rows {
            activation[row * inner + row % 8] = 0x38;
        }
        for channel in 0..8 {
            for column in 0..width {
                weight[channel * width * 2 + column] = fixture::SPLIT_GEGLU_VALUES[channel];
                weight[channel * width * 2 + width + column] =
                    fixture::SPLIT_GEGLU_VALUES[column % 8];
            }
        }
        let activation = bytes_tensor(0, vec![rows, inner], DType::F8E4M3, &activation);
        let weight = bytes_tensor(0, vec![inner, width * 2], DType::F8E4M3, &weight);
        let mut output = zeros_tensor(0, vec![rows, width], DType::F8E4M3);
        for (alpha, scale, golden) in [
            (1.0, 1.0, fixture::SPLIT_GEGLU_UNIT),
            (0.75, 1.25, fixture::SPLIT_GEGLU_SCALED),
        ] {
            let expected: Vec<_> = (0..rows * width)
                .map(|index| golden[(index / width % 8) * 8 + index % 8])
                .collect();
            let mut args = GemmArgs::new(&activation, &weight, &mut output)
                .with_immutable_weight(WeightVersion::new(1));
            args.quantization = GemmQuantization::Fp8UnitScale;
            configure_torch_case(&mut args, alpha, scale);
            args.policy.workspace_limit = 1024 * 1024 * 1024;
            validate_all_candidates(
                &ctx,
                args,
                super::contracts::Semantic::GemmGeglu,
                None,
                &expected,
            )
            .unwrap();
        }
    }
}

#[path = "torch_video_fixtures.rs"]
mod video_fixture;

#[test]
fn channel_l2_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    let input = bf16_bits_tensor(0, vec![2, 96], video_fixture::L2_INPUT);
    let weight = bf16_bits_tensor(0, vec![96], video_fixture::L2_WEIGHT);
    let mut output = zeros_tensor(0, vec![2, 96], DType::BF16);
    crate::channel_l2_norm(
        &ctx,
        crate::ChannelL2NormArgs {
            input: &input,
            weight: &weight,
            out: &mut output,
            eps: 1e-12,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    let expected: Vec<_> = video_fixture::L2_OUTPUT
        .iter()
        .map(|&v| half::bf16::from_bits(v).to_f32())
        .collect();
    assert_eq!(values(&output), expected);
}
#[test]
fn multiply_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_bits_tensor(0, vec![1, 4], video_fixture::MULTIPLY_A);
    let b = bf16_bits_tensor(0, vec![1, 4], video_fixture::MULTIPLY_B);
    let mut out = zeros_tensor(0, vec![1, 4], DType::BF16);
    let mut args = crate::PointwiseArgs::new(crate::PointwiseSemantic::Multiply, &a, &mut out);
    args.secondary = Some(&b);
    crate::pointwise(&ctx, args).unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        values(&out),
        video_fixture::MULTIPLY_OUTPUT
            .iter()
            .map(|&v| half::bf16::from_bits(v).to_f32())
            .collect::<Vec<_>>()
    );
}
#[test]
fn staged_rgb_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    let bytes: Vec<_> = (0..768).map(|i| (i % 256) as u8).collect();
    let images = crate::CudaBuffer::alloc(768, 0).unwrap();
    images.copy_from_host(&bytes).unwrap();
    let mut out = zeros_tensor(0, vec![256, 3], DType::BF16);
    let mut args = crate::GatherArgs::rgb_to_patches(
        &images,
        &mut out,
        crate::GatherPatchGeometry {
            views: 1,
            image_size: 16,
            patch_size: 1,
            nhwc: true,
        },
    );
    args.semantic = crate::GatherSemantic::RgbToPatchesStaged;
    crate::gather(&ctx, args).unwrap();
    ctx.synchronize().unwrap();
    let expected: Vec<_> = (0..768)
        .map(|i| half::bf16::from_bits(video_fixture::RGB_STAGED[i % 256]).to_f32())
        .collect();
    assert_eq!(values(&out), expected);
}
#[test]
fn f64_recurrence_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    let initial = f32_tensor(0, vec![1, 4], video_fixture::RECURRENCE_INITIAL);
    let value = f32_tensor(0, vec![1, 4], video_fixture::RECURRENCE_VALUE);
    let out = f32_tensor(0, vec![1, 4], &[0.; 4]);
    let state = crate::F64RecurrenceState::new(&ctx, 4).unwrap();
    state
        .prepare_reset(&ctx, &initial, &out)
        .unwrap()
        .enqueue()
        .unwrap();
    let update = state
        .prepare_update(
            &ctx,
            &value,
            &out,
            crate::RecurrenceCoefficients {
                a: 1.,
                b: 1.,
                c: 0.25,
                d: 1.,
            },
        )
        .unwrap();
    for _ in 0..9 {
        update.enqueue().unwrap();
    }
    ctx.synchronize().unwrap();
    assert_eq!(video_f32_values(&out), video_fixture::RECURRENCE_OUTPUT);
}
#[test]
fn indexed_mean_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    let input = f32_tensor(
        0,
        vec![1, 33],
        &(0..33).map(|i| i as f32 - 15.).collect::<Vec<_>>(),
    );
    let out = f32_tensor(0, vec![1, 3], &[0.; 3]);
    crate::PreparedIndexedMean::new(
        &ctx,
        &input,
        &out,
        &[32, 0, 10, 31, 2, 15, 30, 4, 20, 29, 6, 25],
    )
    .unwrap()
    .enqueue()
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(video_f32_values(&out), video_fixture::INDEXED_MEAN);
}
#[test]
fn unfold3d_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    let input = bf16_bits_tensor(0, vec![2, 2, 3, 2], video_fixture::UNFOLD_INPUT);
    let history = bf16_bits_tensor(0, vec![1, 2, 3, 2], video_fixture::UNFOLD_HISTORY);
    let mut out = zeros_tensor(0, vec![6, 24], DType::BF16);
    crate::ops::volume::PreparedUnfold3d::new(
        &ctx,
        crate::ops::volume::Unfold3dArgs {
            input: &input,
            history: Some(&history),
            row_start: 0,
            out: &mut out,
            geometry: crate::Unfold3dGeometry {
                kernel: [3, 2, 2],
                stride: [1; 3],
                padding_before: [0, 1, 0],
                padding_after: [0, 0, 1],
            },
        },
    )
    .unwrap()
    .enqueue()
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        values(&out),
        video_fixture::UNFOLD_OUTPUT
            .iter()
            .map(|&v| half::bf16::from_bits(v).to_f32())
            .collect::<Vec<_>>()
    );
}

fn video_f32_values(tensor: &Tensor) -> Vec<f32> {
    let mut bytes = vec![0; tensor.size_in_bytes()];
    crate::CudaBuffer::from_tensor(tensor)
        .unwrap()
        .copy_to_host(&mut bytes)
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn gemm_gelu_exact_all_candidates_match_torch() {
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    let a = bf16_bits_tensor(0, vec![f::M, f::K], f::BF16_A);
    let b = bf16_bits_tensor(0, vec![f::K, f::N], f::BF16_B);
    let mut out = zeros_tensor(0, vec![f::M, f::N], DType::BF16);
    validate_all_candidates(
        &ctx,
        GemmArgs::new(&a, &b, &mut out),
        super::contracts::Semantic::GemmGeluExact,
        None,
        f::BF16_GELU_EXACT,
    )
    .unwrap();
    // Two nonzero K positions, including the final column, give an independent
    // exact dyadic matmul reference at the specialized production geometry.
    let (m, n, k) = (1764, 8192, 2048);
    let mut av = vec![0.0; m * k];
    let mut bv = vec![0.0; k * n];
    for i in 0..m {
        av[i * k] = (i % 5) as f32 - 2.0;
        av[i * k + k - 1] = av[i * k] * 0.5;
    }
    for j in 0..n {
        bv[j] = ((j % 5) as f32 - 2.0) / 4.0;
        bv[(k - 1) * n + j] = bv[j];
    }
    let a = tensor(0, vec![m, k], &av);
    let b = tensor(0, vec![k, n], &bv);
    let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
    let expected: Vec<_> = (0..m * n)
        .map(|i| f::BF16_GELU_EXACT_GRID[(i / n % 5) * 5 + i % n % 5])
        .collect();
    validate_all_candidates(
        &ctx,
        GemmArgs::new(&a, &b, &mut out),
        super::contracts::Semantic::GemmGeluExact,
        None,
        &expected,
    )
    .unwrap();
}

#[test]
fn bf16_plain_gemm_custom_options_all_candidates_match_reference() {
    // Sixteen independent products repeat along K, allowing an exact CPU sum
    // for real projection sizes without a second GPU GEMM as the oracle.
    for (m, k, n) in [(17, 96, 64), (1764, 2048, 2048), (1764, 8192, 2048)] {
        let av = |row: usize, inner: usize| ((row * 3 + inner * 5) % 16) as f32 / 16.0 - 0.5;
        let bv = |inner: usize, col: usize| ((inner * 7 + col * 3) % 16) as f32 / 16.0 - 0.5;
        let a_values: Vec<_> = (0..m * k).map(|i| av(i / k, i % k)).collect();
        let b_values: Vec<_> = (0..k * n).map(|i| bv(i / n, i % n)).collect();
        let expected: Vec<_> = (0..m * n)
            .map(|i| {
                let one_period: f32 = (0..16).map(|j| av(i / n, j) * bv(j, i % n)).sum();
                half::bf16::from_f32(one_period * (k / 16) as f32).to_f32()
            })
            .collect();
        let ctx = CudaContext::new(0).unwrap();
        let a = tensor(0, vec![m, k], &a_values);
        let b = tensor(0, vec![k, n], &b_values);
        let mut out = zeros_tensor(0, vec![m, n], DType::BF16);
        let mut args = GemmArgs::new(&a, &b, &mut out);
        args.policy.graph_safe = true;
        args.policy.allow_fallback = false;
        validate_all_candidates(
            &ctx,
            args,
            super::contracts::Semantic::Gemm,
            None,
            &expected,
        )
        .unwrap();
    }
}

// Same immutable metrics as native/adapters/gemm/reference.cpp. Norm has a
// deterministic dispatcher, so visit its packed and fallback domains directly.
fn channel_update_accuracy(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let (mut error, mut signal, mut actual_energy, mut dot, mut max_scaled) =
        (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&a, &e) in actual.iter().zip(expected) {
        assert!(a.is_finite() && e.is_finite());
        let (a, e) = (a as f64, e as f64);
        error += (a - e).powi(2);
        signal += e * e;
        actual_energy += a * a;
        dot += a * e;
        max_scaled = max_scaled.max((a - e).abs() / e.abs().max(1.));
    }
    let relative_l2 = (error / signal.max(1e-20)).sqrt();
    let cosine = if signal <= 1e-20 && actual_energy <= 1e-20 {
        1.
    } else if signal <= 1e-20 || actual_energy <= 1e-20 {
        0.
    } else {
        dot / (signal * actual_energy).sqrt()
    };
    assert!(
        max_scaled <= 0.08 && relative_l2 <= 0.05 && cosine >= 0.9999,
        "max_scaled={max_scaled},relative_l2={relative_l2},cosine={cosine}"
    );
}

#[test]
fn fused_add_channel_l2_norm_silu_all_candidates_match_torch() {
    use torch_fixture::*;
    let ctx = CudaContext::new(0).unwrap();
    let cases = [
        (
            3usize,
            CHANNEL_UPDATE_3_INPUT,
            CHANNEL_UPDATE_3_RESIDUAL,
            CHANNEL_UPDATE_3_BIAS,
            CHANNEL_UPDATE_3_WEIGHT,
            [
                (
                    CHANNEL_UPDATE_3_HIDDEN_0,
                    [CHANNEL_UPDATE_3_OUTPUT_0_0, CHANNEL_UPDATE_3_OUTPUT_0_1],
                ),
                (
                    CHANNEL_UPDATE_3_HIDDEN_1,
                    [CHANNEL_UPDATE_3_OUTPUT_1_0, CHANNEL_UPDATE_3_OUTPUT_1_1],
                ),
                (
                    CHANNEL_UPDATE_3_HIDDEN_2,
                    [CHANNEL_UPDATE_3_OUTPUT_2_0, CHANNEL_UPDATE_3_OUTPUT_2_1],
                ),
                (
                    CHANNEL_UPDATE_3_HIDDEN_3,
                    [CHANNEL_UPDATE_3_OUTPUT_3_0, CHANNEL_UPDATE_3_OUTPUT_3_1],
                ),
            ],
        ),
        (
            96usize,
            CHANNEL_UPDATE_96_INPUT,
            CHANNEL_UPDATE_96_RESIDUAL,
            CHANNEL_UPDATE_96_BIAS,
            CHANNEL_UPDATE_96_WEIGHT,
            [
                (
                    CHANNEL_UPDATE_96_HIDDEN_0,
                    [CHANNEL_UPDATE_96_OUTPUT_0_0, CHANNEL_UPDATE_96_OUTPUT_0_1],
                ),
                (
                    CHANNEL_UPDATE_96_HIDDEN_1,
                    [CHANNEL_UPDATE_96_OUTPUT_1_0, CHANNEL_UPDATE_96_OUTPUT_1_1],
                ),
                (
                    CHANNEL_UPDATE_96_HIDDEN_2,
                    [CHANNEL_UPDATE_96_OUTPUT_2_0, CHANNEL_UPDATE_96_OUTPUT_2_1],
                ),
                (
                    CHANNEL_UPDATE_96_HIDDEN_3,
                    [CHANNEL_UPDATE_96_OUTPUT_3_0, CHANNEL_UPDATE_96_OUTPUT_3_1],
                ),
            ],
        ),
        (
            192usize,
            CHANNEL_UPDATE_192_INPUT,
            CHANNEL_UPDATE_192_RESIDUAL,
            CHANNEL_UPDATE_192_BIAS,
            CHANNEL_UPDATE_192_WEIGHT,
            [
                (
                    CHANNEL_UPDATE_192_HIDDEN_0,
                    [CHANNEL_UPDATE_192_OUTPUT_0_0, CHANNEL_UPDATE_192_OUTPUT_0_1],
                ),
                (
                    CHANNEL_UPDATE_192_HIDDEN_1,
                    [CHANNEL_UPDATE_192_OUTPUT_1_0, CHANNEL_UPDATE_192_OUTPUT_1_1],
                ),
                (
                    CHANNEL_UPDATE_192_HIDDEN_2,
                    [CHANNEL_UPDATE_192_OUTPUT_2_0, CHANNEL_UPDATE_192_OUTPUT_2_1],
                ),
                (
                    CHANNEL_UPDATE_192_HIDDEN_3,
                    [CHANNEL_UPDATE_192_OUTPUT_3_0, CHANNEL_UPDATE_192_OUTPUT_3_1],
                ),
            ],
        ),
        (
            384usize,
            CHANNEL_UPDATE_384_INPUT,
            CHANNEL_UPDATE_384_RESIDUAL,
            CHANNEL_UPDATE_384_BIAS,
            CHANNEL_UPDATE_384_WEIGHT,
            [
                (
                    CHANNEL_UPDATE_384_HIDDEN_0,
                    [CHANNEL_UPDATE_384_OUTPUT_0_0, CHANNEL_UPDATE_384_OUTPUT_0_1],
                ),
                (
                    CHANNEL_UPDATE_384_HIDDEN_1,
                    [CHANNEL_UPDATE_384_OUTPUT_1_0, CHANNEL_UPDATE_384_OUTPUT_1_1],
                ),
                (
                    CHANNEL_UPDATE_384_HIDDEN_2,
                    [CHANNEL_UPDATE_384_OUTPUT_2_0, CHANNEL_UPDATE_384_OUTPUT_2_1],
                ),
                (
                    CHANNEL_UPDATE_384_HIDDEN_3,
                    [CHANNEL_UPDATE_384_OUTPUT_3_0, CHANNEL_UPDATE_384_OUTPUT_3_1],
                ),
            ],
        ),
    ];
    let mut visited = std::collections::BTreeSet::new();
    let mut count = 0;
    for (cols, x, r, b, w, modes) in cases {
        for rows in [1, 1023, 1024, 1025] {
            for offset in [0, 2] {
                let upload = |shape: Vec<usize>, words: &[u16]| {
                    let buffer = crate::CudaBuffer::alloc(words.len() * 2 + offset, 0)
                        .unwrap()
                        .view(offset, words.len() * 2)
                        .unwrap();
                    let bytes: Vec<_> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    buffer.copy_from_host(&bytes).unwrap();
                    buffer
                        .as_tensor(apxinf_core::Shape::new(shape), DType::BF16)
                        .unwrap()
                };
                let repeat = |words: &[u16]| -> Vec<u16> {
                    (0..rows * cols).map(|i| words[i % words.len()]).collect()
                };
                let input = upload(vec![rows, cols], &repeat(x));
                let residual = upload(vec![rows, cols], &repeat(r));
                let bias = upload(vec![cols], b);
                let weight = upload(vec![cols], w);
                let hidden = upload(vec![rows, cols], &vec![0; rows * cols]);
                let mut normalized = upload(vec![rows, cols], &vec![0; rows * cols]);
                for (mode, (expected_hidden, expected_outputs)) in modes.iter().enumerate() {
                    for (eps_index, eps) in [1e-12, 0.5].into_iter().enumerate() {
                        crate::fused_add_channel_l2_norm_silu(
                            &ctx,
                            crate::FusedAddChannelL2NormArgs {
                                input: &input,
                                bias: (mode & 1 != 0).then_some(&bias),
                                residual: (mode & 2 != 0).then_some(&residual),
                                hidden: &hidden,
                                weight: &weight,
                                normalized: &mut normalized,
                                eps,
                            },
                        )
                        .unwrap();
                        ctx.synchronize().unwrap();
                        let expected_y: Vec<_> = (0..rows * cols)
                            .map(|i| {
                                expected_outputs[eps_index][i % expected_outputs[eps_index].len()]
                            })
                            .collect();
                        let expected_h: Vec<_> = (0..rows * cols)
                            .map(|i| expected_hidden[i % expected_hidden.len()])
                            .collect();
                        channel_update_accuracy(&values(&normalized), &expected_y);
                        assert_eq!(values(&hidden), expected_h);
                        // Both operation codes cover each deterministic launch domain.
                        let domain = if offset == 0 && rows >= 1024 && (cols == 96 || cols == 192) {
                            cols
                        } else if offset == 0 && cols % 8 == 0 {
                            8
                        } else {
                            1
                        };
                        visited.insert((domain, mode & 2 != 0));
                        count += 1;
                    }
                }
            }
        }
    }
    assert_eq!(count, 256);
    assert_eq!(
        visited,
        [1, 8, 96, 192]
            .into_iter()
            .flat_map(|domain| [(domain, false), (domain, true)])
            .collect()
    );
}

#[test]
fn plain_rms_all_candidates_match_torch() {
    fn read_typed(tensor: &Tensor) -> Vec<f32> {
        let buffer = crate::CudaBuffer::from_tensor(tensor).unwrap();
        let mut bytes = vec![0; tensor.size_in_bytes()];
        buffer.copy_to_host(&mut bytes).unwrap();
        bytes.chunks_exact(2).map(|value| {
            let bits = u16::from_ne_bytes([value[0], value[1]]);
            match tensor.dtype() {
                DType::F16 => half::f16::from_bits(bits).to_f32(),
                DType::BF16 => half::bf16::from_bits(bits).to_f32(),
                other => panic!("unsupported RMS fixture dtype: {other:?}"),
            }
        }).collect()
    }

    use torch_fixture::*;
    let ctx = CudaContext::new(0).unwrap();
    let mut visited = std::collections::BTreeSet::new();
    for (dtype, x, w, expected) in [
        (DType::F16, PLAIN_RMS_F16_INPUT, PLAIN_RMS_F16_WEIGHT,
         [PLAIN_RMS_F16_OUTPUT_0, PLAIN_RMS_F16_OUTPUT_1]),
        (DType::BF16, PLAIN_RMS_BF16_INPUT, PLAIN_RMS_BF16_WEIGHT,
         [PLAIN_RMS_BF16_OUTPUT_0, PLAIN_RMS_BF16_OUTPUT_1]),
    ] {
        for rows in [1, 7, 8, 9, 15, 16, 17, 63, 64, 65] {
            // Independently misalign each operand, covering all dispatch guards.
            for offsets in [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]] {
                let upload = |shape: Vec<usize>, words: &[u16], offset| {
                    let buffer = crate::CudaBuffer::alloc(words.len() * 2 + offset, 0)
                        .unwrap().view(offset, words.len() * 2).unwrap();
                    let bytes: Vec<_> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    buffer.copy_from_host_on(&bytes, ctx.stream()).unwrap();
                    buffer.as_tensor(apxinf_core::Shape::new(shape), dtype).unwrap()
                };
                // The context stream is nonblocking; order H2D copies on it explicitly.
                let typed: Vec<_> = (0..rows * 128).map(|i| x[i % x.len()]).collect();
                let input = upload(vec![rows, 128], &typed, offsets[0]);
                let weight = upload(vec![128], w, offsets[1]);
                let output = upload(vec![rows, 128], &vec![0; rows * 128], offsets[2]);
                visited.insert((format!("{dtype:?}"), offsets));
                for (eps_index, eps) in [1e-6, 0.125].into_iter().enumerate() {
                    let oracle: Vec<_> = (0..rows * 128)
                        .map(|i| expected[eps_index][i % expected[eps_index].len()]).collect();
                    crate::ops::norm::norm(&ctx, crate::ops::NormArgs::rms(
                        &input, &weight, &output, eps)).unwrap();
                    ctx.synchronize().unwrap();
                    let eager = read_typed(&output);
                    let check = |actual: &[f32], reference: &[f32], stage| {
                        if std::panic::catch_unwind(|| channel_update_accuracy(actual, reference)).is_err() {
                            panic!("RMS dtype={dtype:?} rows={rows} offsets={offsets:?} eps={eps} stage={stage}");
                        }
                    };
                    check(&eager, &oracle, "eager");
                    let graph = crate::capture(&ctx, || crate::ops::norm::norm(
                        &ctx, crate::ops::NormArgs::rms(&input, &weight, &output, eps))).unwrap();
                    graph.replay().unwrap();
                    ctx.synchronize().unwrap();
                    assert_eq!(eager, read_typed(&output));
                    // Mutate the public input between graph replays. RMS is odd.
                    let changed: Vec<_> = typed.iter().map(|v| (v ^ 0x8000).to_ne_bytes())
                        .flatten().collect();
                    crate::CudaBuffer::from_tensor(&input).unwrap().copy_from_host_on(&changed, ctx.stream()).unwrap();
                    graph.replay().unwrap();
                    ctx.synchronize().unwrap();
                    let negated: Vec<_> = oracle.iter().map(|v| -v).collect();
                    check(&read_typed(&output), &negated, "mutable graph");
                    let original: Vec<_> = typed.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    crate::CudaBuffer::from_tensor(&input).unwrap().copy_from_host_on(&original, ctx.stream()).unwrap();
                    let alias = upload(vec![rows, 128], &typed, offsets[0]);
                    let in_place = crate::capture(&ctx, || crate::ops::norm::norm(
                        &ctx, crate::ops::NormArgs::rms(&alias, &weight, &alias, eps))).unwrap();
                    in_place.replay().unwrap();
                    ctx.synchronize().unwrap();
                    assert_eq!(eager, read_typed(&alias));
                }
            }
        }
    }
    assert_eq!(visited.len(), 8, "visit both dtypes and every alignment domain");
}

#[test]
fn gdn_sigmoid_norm_all_candidates_match_torch() {
    let ctx = CudaContext::new(0).unwrap();
    // This semantic has exactly one fixed implementation, with two dtype
    // instantiations. Check final outputs, not intermediate CUDA reductions.
    for (dtype, input, gate, weight, expected, abs_limit, l2_limit) in [
        (
            DType::BF16,
            &torch_fixture::GDN_SIGMOID_BF16_INPUT[..],
            &torch_fixture::GDN_SIGMOID_BF16_GATE[..],
            &torch_fixture::GDN_SIGMOID_BF16_WEIGHT[..],
            &torch_fixture::GDN_SIGMOID_BF16_OUTPUT[..],
            0.015625,
            0.004,
        ),
        (
            DType::F16,
            &torch_fixture::GDN_SIGMOID_F16_INPUT[..],
            &torch_fixture::GDN_SIGMOID_F16_GATE[..],
            &torch_fixture::GDN_SIGMOID_F16_WEIGHT[..],
            &torch_fixture::GDN_SIGMOID_F16_OUTPUT[..],
            0.001953125,
            0.0006,
        ),
    ] {
        let upload = |dims: Vec<usize>, words: &[u16]| {
            let bytes = words
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect::<Vec<_>>();
            staged_bytes_tensor(&ctx, dims, dtype, &bytes)
        };
        let input = upload(vec![1, 2, 128], input);
        let gate = upload(vec![1, 2, 128], gate);
        let weight = upload(vec![128], weight);
        let output = staged_zeros_tensor(&ctx, vec![1, 2, 128], dtype);
        gdn_sigmoid_norm(
            &ctx,
            GdnGatedNormArgs {
                input: &input,
                gate: GdnGate::Dense(&gate),
                weight: &weight,
                output: &output,
                quantized: None,
                epsilon: 1e-6,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let buffer = crate::CudaBuffer::from_tensor(&output).unwrap();
        let mut bytes = vec![0; 512];
        buffer.copy_to_host(&mut bytes).unwrap();
        let decode = |bits| {
            if dtype == DType::F16 {
                half::f16::from_bits(bits).to_f32()
            } else {
                half::bf16::from_bits(bits).to_f32()
            }
        };
        let mut diff2 = 0f64;
        let mut ref2 = 0f64;
        let mut dot = 0f64;
        let mut got2 = 0f64;
        let mut maximum = 0f32;
        let mut row_error = [0f32; 2];
        for (i, (pair, &bits)) in bytes.chunks_exact(2).zip(expected).enumerate() {
            let got = decode(u16::from_ne_bytes([pair[0], pair[1]]));
            let reference = decode(bits);
            assert!(got.is_finite());
            let error = (got - reference).abs();
            maximum = maximum.max(error);
            row_error[i / 128] = row_error[i / 128].max(error);
            diff2 += f64::from(got - reference).powi(2);
            ref2 += f64::from(reference).powi(2);
            dot += f64::from(got) * f64::from(reference);
            got2 += f64::from(got).powi(2);
        }
        let relative_l2 = (diff2 / ref2).sqrt();
        let cosine = dot / (ref2 * got2).sqrt();
        eprintln!("GDN_SIGMOID {dtype} max_abs={maximum} relative_l2={relative_l2} cosine={cosine} rows={row_error:?}");
        assert!(maximum <= abs_limit && relative_l2 <= l2_limit && cosine >= 0.99999);
    }
}

#[test]
fn grouped_mixer_all_candidates_match_torch() {
    use crate::ops::{grouped_mixer, GroupedMixerArgs};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    for (dt, arrays) in [
        (
            DType::BF16,
            [
                &f::GROUPED_BF16_INPUT[..],
                &f::GROUPED_BF16_GAMMA[..],
                &f::GROUPED_BF16_LOGITS[..],
                &f::GROUPED_BF16_DOWN[..],
                &f::GROUPED_BF16_INJECTION_LOGITS[..],
                &f::GROUPED_BF16_NORM[..],
                &f::GROUPED_BF16_ACTIVATION[..],
                &f::GROUPED_BF16_MIXED[..],
                &f::GROUPED_BF16_INJECTION[..],
                &f::GROUPED_BF16_WRITTEN[..],
            ],
        ),
        (
            DType::F16,
            [
                &f::GROUPED_F16_INPUT[..],
                &f::GROUPED_F16_GAMMA[..],
                &f::GROUPED_F16_LOGITS[..],
                &f::GROUPED_F16_DOWN[..],
                &f::GROUPED_F16_INJECTION_LOGITS[..],
                &f::GROUPED_F16_NORM[..],
                &f::GROUPED_F16_ACTIVATION[..],
                &f::GROUPED_F16_MIXED[..],
                &f::GROUPED_F16_INJECTION[..],
                &f::GROUPED_F16_WRITTEN[..],
            ],
        ),
    ] {
        let upload = |shape: Vec<usize>, bits: &[u16]| {
            staged_bytes_tensor(
                &ctx,
                shape,
                dt,
                &bits
                    .iter()
                    .flat_map(|b| b.to_ne_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        let input = upload(vec![2, 4, 32], arrays[0]);
        let gamma = upload(vec![4, 32], arrays[1]);
        let logits = upload(vec![2, 4, 32], arrays[2]);
        let down = upload(vec![2, 16], arrays[3]);
        let injection_logits = upload(vec![2, 4], arrays[4]);
        let norm_reference = upload(vec![2, 4, 32], arrays[5]);
        let mixed_reference = upload(vec![2, 32], arrays[7]);
        let injection_reference = upload(vec![2, 4], arrays[8]);
        let norm = staged_zeros_tensor(&ctx, vec![2, 4, 32], dt);
        let activated = staged_zeros_tensor(&ctx, vec![2, 16], dt);
        let mixed = staged_zeros_tensor(&ctx, vec![2, 32], dt);
        let injection = staged_zeros_tensor(&ctx, vec![2, 4], dt);
        let written = staged_zeros_tensor(&ctx, vec![2, 4, 32], dt);
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::RmsNorm {
                input: &input,
                gamma: &gamma,
                output: &norm,
                epsilon: 1e-6,
            },
        )
        .unwrap();
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::ScaledSilu {
                input: &down,
                groups: 4,
                output: &activated,
            },
        )
        .unwrap();
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::Read {
                normalized: &norm_reference,
                logits: &logits,
                output: &mixed,
            },
        )
        .unwrap();
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::InjectionWeights {
                input: &injection_logits,
                output: &injection,
            },
        )
        .unwrap();
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::Write {
                residual: &input,
                block: &mixed_reference,
                gates: &injection_reference,
                output: &written,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        for (name, output, expected) in [
            ("norm", &norm, arrays[5]),
            ("activation", &activated, arrays[6]),
            ("read", &mixed, arrays[7]),
            ("injection", &injection, arrays[8]),
            ("write", &written, arrays[9]),
        ] {
            let buffer = crate::CudaBuffer::from_tensor(output).unwrap();
            let mut bytes = vec![0; expected.len() * 2];
            buffer.copy_to_host(&mut bytes).unwrap();
            let decode = |bits| {
                if dt == DType::F16 {
                    half::f16::from_bits(bits).to_f32()
                } else {
                    half::bf16::from_bits(bits).to_f32()
                }
            };
            let mut maximum = 0f32;
            let mut diff2 = 0f64;
            let mut ref2 = 0f64;
            for (pair, &reference) in bytes.chunks_exact(2).zip(expected) {
                let got = decode(u16::from_ne_bytes([pair[0], pair[1]]));
                let reference = decode(reference);
                assert!(got.is_finite());
                maximum = maximum.max((got - reference).abs());
                diff2 += f64::from(got - reference).powi(2);
                ref2 += f64::from(reference).powi(2);
            }
            let relative_l2 = (diff2 / ref2).sqrt();
            eprintln!("GROUPED_MIXER {dt} {name}: max_abs={maximum} relative_l2={relative_l2}");
            let (abs_limit, rel_limit) = if dt == DType::F16 {
                (0.0078125, 0.0008)
            } else {
                (0.0625, 0.005)
            };
            assert!(maximum <= abs_limit && relative_l2 <= rel_limit);
        }
    }
}

#[test]
fn ngram_hash_all_candidates_match_torch() {
    use crate::ops::{ngram_hash, NgramHashArgs, NgramHashConfig, PreparedNgramHash};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    let prepared = PreparedNgramHash::new(
        &ctx,
        NgramHashConfig {
            token_vocab_size: 128,
            eos_token_id: 5,
            heads_per_ngram: 1,
            multipliers: f::NGRAM_MULTIPLIERS.to_vec(),
            vocab_sizes: f::NGRAM_VOCABS.to_vec(),
            offsets: f::NGRAM_OFFSETS.to_vec(),
            table_rows: 256,
        },
    )
    .unwrap();
    let upload = |shape: Vec<usize>, data: &[i32]| {
        staged_bytes_tensor(
            &ctx,
            shape,
            DType::I32,
            &data
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let count = f::NGRAM_TOKENS.len();
    let tokens = upload(vec![count], f::NGRAM_TOKENS);
    let previous = upload(vec![2], f::NGRAM_PREVIOUS);
    let indices = staged_zeros_tensor(&ctx, vec![count, 2], DType::I32);
    let history = staged_zeros_tensor(&ctx, vec![count, 2], DType::I32);
    let flags = staged_zeros_tensor(&ctx, vec![1], DType::I32);
    ngram_hash(
        &ctx,
        NgramHashArgs {
            prepared: &prepared,
            tokens: &tokens,
            previous_context: &previous,
            indices: &indices,
            context_after: &history,
            error_flags: &flags,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    for (output, expected) in [
        (&indices, f::NGRAM_INDICES),
        (&history, f::NGRAM_HISTORY),
        (&flags, &[0][..]),
    ] {
        let buffer = crate::CudaBuffer::from_tensor(output).unwrap();
        let mut bytes = vec![0; expected.len() * 4];
        buffer.copy_to_host(&mut bytes).unwrap();
        let actual = bytes
            .chunks_exact(4)
            .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
}

#[test]
fn fp8_embedding_lookup_all_candidates_match_torch() {
    use crate::ops::{fp8_embedding_gather, Fp8EmbeddingGatherArgs};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    let table = staged_bytes_tensor(&ctx, vec![254, 1], DType::F8E4M3, f::FP8_EMBEDDING_TABLE);
    let ids = staged_bytes_tensor(
        &ctx,
        vec![f::FP8_EMBEDDING_IDS.len()],
        DType::I32,
        &f::FP8_EMBEDDING_IDS
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    for (dt, expected) in [
        (DType::BF16, f::FP8_EMBEDDING_BF16),
        (DType::F16, f::FP8_EMBEDDING_F16),
    ] {
        let output = staged_zeros_tensor(&ctx, vec![expected.len(), 1], dt);
        fp8_embedding_gather(
            &ctx,
            Fp8EmbeddingGatherArgs {
                table: &table,
                ids: &ids,
                output: &output,
                scale: 0.000173498,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let buffer = crate::CudaBuffer::from_tensor(&output).unwrap();
        let mut bytes = vec![0; expected.len() * 2];
        buffer.copy_to_host(&mut bytes).unwrap();
        assert_eq!(
            bytes,
            expected
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn dilated_gate_all_candidates_match_torch() {
    use crate::{dilated_causal_conv4, grouped_mixer, DilatedCausalConv4Args, GroupedMixerArgs};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    for (dt, data) in [
        (
            DType::BF16,
            [
                f::DILATED_GATE_BF16_KEY,
                f::DILATED_GATE_BF16_QUERY,
                f::DILATED_GATE_BF16_VALUE,
                f::DILATED_GATE_BF16_GATED,
                f::DILATED_GATE_BF16_INPUT,
                f::DILATED_GATE_BF16_HISTORY,
                f::DILATED_GATE_BF16_WEIGHT,
                f::DILATED_GATE_BF16_CONV,
            ],
        ),
        (
            DType::F16,
            [
                f::DILATED_GATE_F16_KEY,
                f::DILATED_GATE_F16_QUERY,
                f::DILATED_GATE_F16_VALUE,
                f::DILATED_GATE_F16_GATED,
                f::DILATED_GATE_F16_INPUT,
                f::DILATED_GATE_F16_HISTORY,
                f::DILATED_GATE_F16_WEIGHT,
                f::DILATED_GATE_F16_CONV,
            ],
        ),
    ] {
        let upload = |shape: Vec<usize>, words: &[u16]| {
            staged_bytes_tensor(
                &ctx,
                shape,
                dt,
                &words
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        let key = upload(vec![5, 2, 4], data[0]);
        let query = upload(vec![5, 2, 4], data[1]);
        let value = upload(vec![5, 4], data[2]);
        let gate = staged_zeros_tensor(&ctx, vec![5, 2, 4], dt);
        let input = upload(vec![5, 7], data[4]);
        let history = upload(vec![9, 7], data[5]);
        let weight = upload(vec![7, 4], data[6]);
        let conv = staged_zeros_tensor(&ctx, vec![5, 7], dt);
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::SignedSqrtDotGate {
                key: &key,
                query: &query,
                value: &value,
                output: &gate,
            },
        )
        .unwrap();
        dilated_causal_conv4(
            &ctx,
            DilatedCausalConv4Args {
                input: &input,
                history: &history,
                weight: &weight,
                output: &conv,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let decode = |bits| {
            if dt == DType::F16 {
                half::f16::from_bits(bits).to_f32()
            } else {
                half::bf16::from_bits(bits).to_f32()
            }
        };
        for (name, output, reference) in [("gate", &gate, data[3]), ("conv", &conv, data[7])] {
            let buffer = crate::CudaBuffer::from_tensor(output).unwrap();
            let mut bytes = vec![0; reference.len() * 2];
            buffer.copy_to_host(&mut bytes).unwrap();
            let mut delta2 = 0f64;
            let mut ref2 = 0f64;
            let mut maximum = 0f32;
            for (pair, &r) in bytes.chunks_exact(2).zip(reference) {
                let a = decode(u16::from_le_bytes([pair[0], pair[1]]));
                let b = decode(r);
                let delta = (a - b).abs();
                let (atol, rtol) = if dt == DType::F16 {
                    (0.00002, 0.002)
                } else {
                    (0.0001, 0.01)
                };
                assert!(
                    a.is_finite() && delta <= atol + rtol * b.abs(),
                    "{dt} {name}: {a} vs {b}"
                );
                delta2 += f64::from(a - b).powi(2);
                ref2 += f64::from(b).powi(2);
                maximum = maximum.max(delta);
            }
            let relative = (delta2 / ref2.max(1e-30)).sqrt();
            assert!(relative <= if dt == DType::F16 { 0.0005 } else { 0.002 });
            eprintln!("DILATED_GATE {dt} {name}: max_abs={maximum} relative_l2={relative}");
        }
    }
}

#[test]
fn block_indexer_prepare_all_candidates_match_torch() {
    use crate::{block_indexer_prepare, BlockIndexerPrepareArgs};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    let full = (0..6 * 640)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect::<Vec<_>>();
    let qg = (0..128)
        .map(|i| ((i % 7) as f32 - 3.0) / 16.0)
        .collect::<Vec<_>>();
    let kg = (0..128)
        .map(|i| ((i % 5) as f32 - 2.0) / 8.0)
        .collect::<Vec<_>>();
    for (dt, qr, kr) in [
        (
            DType::BF16,
            f::BLOCK_INDEXER_BF16_QUERY,
            f::BLOCK_INDEXER_BF16_COMPRESSED,
        ),
        (
            DType::F16,
            f::BLOCK_INDEXER_F16_QUERY,
            f::BLOCK_INDEXER_F16_COMPRESSED,
        ),
    ] {
        let projection = staged_float_tensor(&ctx, vec![3, 640], dt, &full[3 * 640..]);
        let qgamma = staged_float_tensor(&ctx, vec![128], dt, &qg);
        let kgamma = staged_float_tensor(&ctx, vec![128], dt, &kg);
        let rope = staged_bytes_tensor(
            &ctx,
            vec![8, 64],
            DType::F32,
            &f::BLOCK_INDEXER_ROPE
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        );
        let mut raw_before = vec![0.0; 8 * 128];
        for row in 0..3 {
            raw_before[row * 128..(row + 1) * 128]
                .copy_from_slice(&full[row * 640 + 512..(row + 1) * 640]);
        }
        let raw = staged_float_tensor(&ctx, vec![8, 128], dt, &raw_before);
        let compressed = staged_zeros_tensor(&ctx, vec![2, 128], dt);
        let query = staged_zeros_tensor(&ctx, vec![3, 4, 128], dt);
        let position = staged_bytes_tensor(&ctx, vec![1], DType::I32, &3i32.to_ne_bytes());
        let flags = staged_zeros_tensor(&ctx, vec![1], DType::I32);
        block_indexer_prepare(
            &ctx,
            BlockIndexerPrepareArgs {
                projection: &projection,
                q_gamma: &qgamma,
                k_gamma: &kgamma,
                cos_sin: &rope,
                position: &position,
                query: &query,
                raw_cache: &raw,
                compressed_cache: &compressed,
                error_flags: &flags,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let decode = |v| {
            if dt == DType::F16 {
                half::f16::from_bits(v).to_f32()
            } else {
                half::bf16::from_bits(v).to_f32()
            }
        };
        for (name, output, reference) in [("query", &query, qr), ("compressed", &compressed, kr)] {
            let buffer = crate::CudaBuffer::from_tensor(output).unwrap();
            let mut got = vec![0; buffer.len()];
            buffer.copy_to_host(&mut got).unwrap();
            let mut maximum = 0f32;
            let mut d2 = 0f64;
            let mut r2 = 0f64;
            for (pair, &r) in got.chunks_exact(2).zip(reference) {
                let a = decode(u16::from_ne_bytes([pair[0], pair[1]]));
                let b = decode(r);
                assert!(a.is_finite());
                maximum = maximum.max((a - b).abs());
                d2 += f64::from(a - b).powi(2);
                r2 += f64::from(b).powi(2);
            }
            let relative = (d2 / r2.max(1e-30)).sqrt();
            let (abs, rel) = if dt == DType::F16 {
                (0.00390625, 0.0005)
            } else {
                (0.03125, 0.002)
            };
            assert!(
                maximum <= abs && relative <= rel,
                "{dt} {name}: {maximum} {relative}"
            );
            if name == "compressed" {
                assert_eq!(&got[128 * 2..], vec![0; 128 * 2]);
            }
            eprintln!("BLOCK_INDEXER {dt} {name}: max_abs={maximum} relative_l2={relative}");
        }
        let mut expected = vec![0f32; 8 * 128];
        for row in 0..6 {
            expected[row * 128..(row + 1) * 128]
                .copy_from_slice(&full[row * 640 + 512..(row + 1) * 640]);
        }
        let expected = expected
            .iter()
            .flat_map(|&v| {
                if dt == DType::F16 {
                    half::f16::from_f32(v).to_ne_bytes()
                } else {
                    half::bf16::from_f32(v).to_ne_bytes()
                }
            })
            .collect::<Vec<_>>();
        let mut got = vec![0; expected.len()];
        crate::CudaBuffer::from_tensor(&raw)
            .unwrap()
            .copy_to_host(&mut got)
            .unwrap();
        assert_eq!(got, expected);
        let mut got = [0u8; 4];
        crate::CudaBuffer::from_tensor(&flags)
            .unwrap()
            .copy_to_host(&mut got)
            .unwrap();
        assert_eq!(got, 0i32.to_ne_bytes());
    }
}


#[test]
fn block_indexer_select_all_candidates_match_torch() {
    use crate::{block_indexer_select, BlockIndexerSelectArgs};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    let values = |count: usize, salt: u32| {
        (0..count)
            .map(|i| {
                let bits = (i as u32).wrapping_mul(1664525).wrapping_add(salt);
                (((bits >> 17) % 7) as f32 - 3.0) / 16.0
            })
            .collect::<Vec<_>>()
    };
    let (rows, capacity, blocks, past, offset) = (4usize, 2072usize, 518usize, 2051i32, 1usize);
    for dt in [DType::BF16, DType::F16] {
        let query = staged_float_tensor(
            &ctx,
            vec![rows, 4, 128],
            dt,
            &values(rows * 512, 1013904223),
        );
        let keys = staged_float_tensor(&ctx, vec![blocks, 128], dt, &values(blocks * 128, 69069));
        let position = staged_bytes_tensor(&ctx, vec![1], DType::I32, &past.to_ne_bytes());
        let scores = staged_zeros_tensor(&ctx, vec![rows, blocks], DType::F32);
        let indices = staged_zeros_tensor(&ctx, vec![rows, 2051], DType::I32);
        let flags = staged_zeros_tensor(&ctx, vec![1], DType::I32);
        block_indexer_select(
            &ctx,
            BlockIndexerSelectArgs {
                query: &query,
                compressed_cache: &keys,
                position: &position,
                scores: &scores,
                indices: &indices,
                error_flags: &flags,
                row_offset: offset,
                capacity,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let mut bytes = vec![0u8; scores.size_in_bytes()];
        crate::CudaBuffer::from_tensor(&scores)
            .unwrap()
            .copy_to_host(&mut bytes)
            .unwrap();
        for (word, &expected) in bytes.chunks_exact(4).zip(f::BLOCK_SELECT_SCORES) {
            let actual = f32::from_ne_bytes(word.try_into().unwrap());
            if expected.is_infinite() {
                assert_eq!(actual, expected);
            } else {
                assert!(
                    (actual - expected).abs() <= 1e-6 + expected.abs() * 2e-6,
                    "{actual} vs {expected}"
                );
            }
        }
        let mut expected = Vec::<i32>::new();
        for row in 0..rows {
            let context = past as usize + offset + row + 1;
            let mut ids = f::BLOCK_SELECT_GROUPS[row * 512..(row + 1) * 512]
                .iter()
                .flat_map(|&group| (0..4).map(move |i| group * 4 + i))
                .collect::<Vec<_>>();
            ids.extend((context / 4 * 4..context).map(|i| i as i32));
            ids.resize(2051, -1);
            expected.extend(ids);
        }
        let mut got = vec![0u8; indices.size_in_bytes()];
        crate::CudaBuffer::from_tensor(&indices)
            .unwrap()
            .copy_to_host(&mut got)
            .unwrap();
        assert_eq!(
            got,
            expected
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        );
        let mut error = [0u8; 4];
        crate::CudaBuffer::from_tensor(&flags)
            .unwrap()
            .copy_to_host(&mut error)
            .unwrap();
        assert_eq!(error, [0; 4]);
    }
}


#[test]
fn paged_gated_qkv_prepare_all_candidates_match_torch() {
    use crate::{paged_gated_qkv_prepare, PagedGatedQkvArgs};
    use torch_fixture as f;
    let ctx = CudaContext::new(0).unwrap();
    let (tokens, capacity, physical, width) = (3usize, 136usize, 3usize, 384usize);
    let mut input = vec![0f32; tokens * 16 * 512];
    for row in 0..tokens {
        for head in 0..16 {
            for d in 0..256 {
                input[(row * 16 + head) * 512 + d] = ((d % 17) as f32 - 8.) / 8.;
                input[(row * 16 + head) * 512 + 256 + d] =
                    (((head + d * 3 + row) % 11) as f32 - 5.) / 4.;
            }
        }
    }
    let keys = (0..tokens * 2 * 256)
        .map(|i| ((i * 5 % 19) as f32 - 9.) / 8.)
        .collect::<Vec<_>>();
    let value = (0..tokens * 2 * 256)
        .map(|i| ((i % 13) as f32 - 6.) / 4.)
        .collect::<Vec<_>>();
    let qg = (0..256)
        .map(|i| ((i % 7) as f32 - 3.) / 16.)
        .collect::<Vec<_>>();
    let kg = (0..256)
        .map(|i| ((i % 5) as f32 - 2.) / 8.)
        .collect::<Vec<_>>();
    let mut table = vec![0f32; capacity * 64];
    for row in 0..capacity {
        for d in 0..32 {
            table[row * 64 + d] = 1.;
        }
    }
    for (row, (c, s)) in [(1., 0.), (0.75, 0.5), (0.5, -0.25)]
        .into_iter()
        .enumerate()
    {
        for d in 0..32 {
            table[(127 + row) * 64 + d] = c;
            table[(127 + row) * 64 + 32 + d] = s;
        }
    }
    for (dt, qref, kref) in [
        (
            DType::BF16,
            f::PAGED_QKV_BF16_QUERY_HEAD,
            f::PAGED_QKV_BF16_KEY,
        ),
        (
            DType::F16,
            f::PAGED_QKV_F16_QUERY_HEAD,
            f::PAGED_QKV_F16_KEY,
        ),
    ] {
        let query_gate = staged_float_tensor(&ctx, vec![tokens, 16, 512], dt, &input);
        let key = staged_float_tensor(&ctx, vec![tokens, 2, 256], dt, &keys);
        let v = staged_float_tensor(&ctx, vec![tokens, 2, 256], dt, &value);
        let q_gamma = staged_float_tensor(&ctx, vec![256], dt, &qg);
        let k_gamma = staged_float_tensor(&ctx, vec![256], dt, &kg);
        let cos_sin = staged_float_tensor(&ctx, vec![capacity, 64], DType::F32, &table);
        let position = staged_bytes_tensor(&ctx, vec![1], DType::I32, &127i32.to_ne_bytes());
        let ids = [1i32, 0, 4, 5];
        let pages = staged_bytes_tensor(
            &ctx,
            vec![2, 2],
            DType::I32,
            &ids.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
        );
        let query = staged_zeros_tensor(&ctx, vec![tokens, 16, 256], dt);
        let gate = staged_zeros_tensor(&ctx, vec![tokens, 16, 256], dt);
        let pool_shape = vec![2 * physical, 128, 2, width];
        let pool = staged_bytes_tensor(
            &ctx,
            pool_shape.clone(),
            dt,
            &vec![0xa5; pool_shape.iter().product::<usize>() * 2],
        );
        let flags = staged_zeros_tensor(&ctx, vec![1], DType::I32);
        paged_gated_qkv_prepare(
            &ctx,
            PagedGatedQkvArgs {
                query_gate: &query_gate,
                key: &key,
                value: &v,
                q_gamma: &q_gamma,
                k_gamma: &k_gamma,
                cos_sin: &cos_sin,
                position: &position,
                pages: &pages,
                query: &query,
                gate: &gate,
                pool: &pool,
                error_flags: &flags,
            },
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let read = |t: &Tensor| {
            let b = crate::CudaBuffer::from_tensor(t).unwrap();
            let mut bytes = vec![0; b.len()];
            b.copy_to_host(&mut bytes).unwrap();
            bytes
                .chunks_exact(2)
                .map(|v| u16::from_ne_bytes([v[0], v[1]]))
                .collect::<Vec<_>>()
        };
        let decode = |u| {
            if dt == DType::F16 {
                half::f16::from_bits(u).to_f32()
            } else {
                half::bf16::from_bits(u).to_f32()
            }
        };
        let encode = |x| {
            if dt == DType::F16 {
                half::f16::from_f32(x).to_bits()
            } else {
                half::bf16::from_f32(x).to_bits()
            }
        };
        let q = read(&query);
        let g = read(&gate);
        let pool_actual = read(&pool);
        let mut expected_pool = vec![0xa5a5; pool_actual.len()];
        let mut actual_k = vec![0u16; tokens * 2 * 256];
        for row in 0..tokens {
            for head in 0..16 {
                for d in 0..256 {
                    let i = (row * 16 + head) * 256 + d;
                    assert!(
                        (decode(q[i]) - decode(qref[row * 256 + d])).abs()
                            <= if dt == DType::F16 {
                                0.00390625
                            } else {
                                0.03125
                            }
                    );
                    assert_eq!(g[i], encode(input[(row * 16 + head) * 512 + 256 + d]));
                }
            }
        }
        for row in 0..tokens {
            let absolute = 127 + row;
            let page = absolute / 128;
            let offset = absolute % 128;
            for head in 0..2 {
                for d in 0..256 {
                    let src = (row * 2 + head) * 256 + d;
                    let ki = ((ids[page] as usize * 128 + offset) * 2 + head) * width + d;
                    let vi = ((ids[2 + page] as usize * 128 + offset) * 2 + head) * width + d;
                    actual_k[src] = pool_actual[ki];
                    expected_pool[ki] = pool_actual[ki];
                    expected_pool[vi] = encode(value[src]);
                }
            }
        }
        for (&actual, &reference) in actual_k.iter().zip(kref) {
            assert!(
                (decode(actual) - decode(reference)).abs()
                    <= if dt == DType::F16 {
                        0.00390625
                    } else {
                        0.03125
                    }
            );
        }
        assert_eq!(pool_actual, expected_pool);
        let mut error = [0u8; 4];
        crate::CudaBuffer::from_tensor(&flags)
            .unwrap()
            .copy_to_host(&mut error)
            .unwrap();
        assert_eq!(error, [0; 4]);
    }
}

#[path = "../../../../tests/dense_routed_moe.rs"]
mod dense_routed_moe_candidate;

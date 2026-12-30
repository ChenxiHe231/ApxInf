//! SM110 TensorRT-Edge-LLM NVFP4 MoE synthetic parity and timing.

use std::time::Instant;

use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{
    encode_cache_element, fused_routed_moe, fused_routed_moe_available,
    fused_routed_moe_workspace_size, prepare_expert_scales, transfers, CudaBuffer, CudaContext,
    EdgeNvfp4MoeArgs, EdgeNvfp4MoeWeights, PreparedRoutedMoe, PreparedRoutedMoeArgs,
    RoutedMoeConfig,
};
use half::{bf16, f16};

const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 512;
const BLOCK: usize = 16;

fn upload(ctx: &CudaContext, tensor: &Tensor) -> Tensor {
    transfers::to_cuda(tensor, ctx.device_id()).unwrap()
}

fn repeated_expert_tensor(
    ctx: &CudaContext,
    one_expert: &[u8],
    shape: Vec<usize>,
    dtype: DType,
) -> Tensor {
    let buffer = CudaBuffer::alloc(EXPERTS * one_expert.len(), ctx.device_id()).unwrap();
    for expert in 0..EXPERTS {
        buffer
            .view(expert * one_expert.len(), one_expert.len())
            .unwrap()
            .copy_from_host(one_expert)
            .unwrap();
    }
    buffer.as_tensor(Shape::new(shape), dtype).unwrap()
}

fn decode_cache_element(code: u8) -> f32 {
    let code = code & 0x7f;
    let exponent = (code >> 3) & 0x0f;
    let fraction = (code & 7) as f32;
    if exponent == 0 {
        fraction * 0.001953125
    } else {
        (1.0 + fraction * 0.125) * 2.0f32.powi(exponent as i32 - 7)
    }
}

fn nearest_e2m1(value: f32) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = value.signum();
    let magnitude = value.abs();
    sign * VALUES
        .into_iter()
        .min_by(|left, right| {
            (magnitude - left)
                .abs()
                .total_cmp(&(magnitude - right).abs())
        })
        .unwrap()
}

fn quant_dequant_block(value: f32, global_scale: f32) -> f32 {
    let sf = decode_cache_element(encode_cache_element(value.abs() / (6.0 * global_scale)));
    if sf == 0.0 {
        0.0
    } else {
        nearest_e2m1(value / (sf * global_scale)) * sf * global_scale
    }
}

#[test]
fn qwen35_edge_nvfp4_synthetic_matches_quantized_constant_reference() {
    synthetic_matches_quantized_constant_reference(DType::BF16, false);
}

#[cfg(apxinf_edge_nvfp4_fp16_aot)]
#[test]
fn qwen4_edge_nvfp4_fp16_matches_quantized_constant_reference() {
    synthetic_matches_quantized_constant_reference(DType::F16, false);
}

#[cfg(apxinf_edge_nvfp4_source_activation_aot)]
#[test]
fn qwen4_source_profile_bf16_preserves_expert_ordered_rounding() {
    synthetic_matches_quantized_constant_reference(DType::BF16, true);
}

#[cfg(all(apxinf_edge_nvfp4_source_activation_aot, apxinf_edge_nvfp4_fp16_aot))]
#[test]
fn qwen4_source_profile_fp16_preserves_expert_ordered_rounding() {
    synthetic_matches_quantized_constant_reference(DType::F16, true);
}

fn synthetic_matches_quantized_constant_reference(profile: DType, source_profile: bool) {
    let ctx = CudaContext::new(0).unwrap();
    if matches!(ctx.caps().sm, 101 | 110) {
        assert!(
            fused_routed_moe_available(),
            "Thor must expose the validated fused NVFP4 provider"
        );
    } else if !fused_routed_moe_available() {
        eprintln!("skipping Thor-only Edge NVFP4 MoE test");
        return;
    }
    let tokens = std::env::var("APXINF_EDGE_MOE_TOKENS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1);
    let config = RoutedMoeConfig::new(EXPERTS, TOP_K);

    let input_host = if profile == DType::F16 {
        Tensor::from_f16(
            vec![tokens, HIDDEN],
            &vec![f16::from_f32(1.0); tokens * HIDDEN],
        )
        .unwrap()
    } else {
        Tensor::from_bf16(
            vec![tokens, HIDDEN],
            &vec![bf16::from_f32(1.0); tokens * HIDDEN],
        )
        .unwrap()
    };
    let input = upload(&ctx, &input_host);
    let slots: [i32; 8] = if source_profile {
        [0, 1, 7, 2, 4, 6, 5, 3]
    } else {
        [0, 1, 2, 3, 4, 5, 6, 7]
    };
    let expert_ids = (0..tokens).flat_map(|_| slots).collect::<Vec<_>>();
    let route_weights = if source_profile {
        [1., 3., 7., 11., 19., 37., 67., 111.].map(|x| x / 256.)
    } else {
        [1. / TOP_K as f32; 8]
    };
    let expert_ids = upload(
        &ctx,
        &Tensor::from_i32(vec![tokens, TOP_K], &expert_ids).unwrap(),
    );
    let expert_weights = upload(
        &ctx,
        &Tensor::from_f32(
            vec![tokens, TOP_K],
            &(0..tokens).flat_map(|_| route_weights).collect::<Vec<_>>(),
        )
        .unwrap(),
    );

    // Both E2M1 nibbles are 0.5. The small E4M3 block scale keeps the
    // constant-reference accumulation away from saturation.
    let weight_scale = 1.0 / 256.0;
    let scale_code = encode_cache_element(weight_scale);
    let fc1_weight = repeated_expert_tensor(
        &ctx,
        &vec![0x11; 2 * INTERMEDIATE * HIDDEN / 2],
        vec![EXPERTS, 2 * INTERMEDIATE, HIDDEN / 2],
        DType::E2M1Pair,
    );
    let (fc1_scale_one, _) = prepare_expert_scales(
        &vec![scale_code; 2 * INTERMEDIATE * HIDDEN / BLOCK],
        2 * INTERMEDIATE,
        HIDDEN / BLOCK,
    )
    .unwrap();
    let fc1_scales = repeated_expert_tensor(
        &ctx,
        &fc1_scale_one,
        vec![
            EXPERTS,
            (2 * INTERMEDIATE).div_ceil(128),
            (HIDDEN / BLOCK).div_ceil(4),
            32,
            4,
            4,
        ],
        DType::F8E4M3,
    );
    let fc2_weight = repeated_expert_tensor(
        &ctx,
        &vec![0x11; HIDDEN * INTERMEDIATE / 2],
        vec![EXPERTS, HIDDEN, INTERMEDIATE / 2],
        DType::E2M1Pair,
    );
    let (fc2_scale_one, _) = prepare_expert_scales(
        &vec![scale_code; HIDDEN * INTERMEDIATE / BLOCK],
        HIDDEN,
        INTERMEDIATE / BLOCK,
    )
    .unwrap();
    let fc2_scales = repeated_expert_tensor(
        &ctx,
        &fc2_scale_one,
        vec![
            EXPERTS,
            HIDDEN.div_ceil(128),
            (INTERMEDIATE / BLOCK).div_ceil(4),
            32,
            4,
            4,
        ],
        DType::F8E4M3,
    );
    let unit = upload(
        &ctx,
        &Tensor::from_f32(vec![EXPERTS], &vec![1.0; EXPERTS]).unwrap(),
    );
    let workspace = CudaBuffer::alloc(
        fused_routed_moe_workspace_size(config, tokens, HIDDEN, INTERMEDIATE).unwrap(),
        ctx.device_id(),
    )
    .unwrap();
    let mut output =
        CudaBuffer::alloc_zeros(tokens * HIDDEN * profile.size_in_bytes(), ctx.device_id())
            .unwrap()
            .as_tensor(Shape::new(vec![tokens, HIDDEN]), profile)
            .unwrap();

    let prepare = |full: bool, output: &Tensor| {
        let args = PreparedRoutedMoeArgs {
            config,
            intermediate: INTERMEDIATE,
            input: &input,
            expert_ids: &expert_ids,
            expert_weights: &expert_weights,
            weights: EdgeNvfp4MoeWeights {
                fc1_weight: &fc1_weight,
                fc1_scales: &fc1_scales,
                fc1_alpha: &unit,
                input_global_scale: &unit,
                fc2_weight: &fc2_weight,
                fc2_scales: &fc2_scales,
                fc2_alpha: &unit,
                down_input_scale: &unit,
            },
            output,
        };
        if full {
            PreparedRoutedMoe::new_source_profile(&ctx, args)
        } else {
            PreparedRoutedMoe::new(&ctx, args)
        }
        .unwrap()
    };
    let source_prepared = source_profile.then(|| prepare(true, &output));
    let mut run = || {
        if let Some(prepared) = &source_prepared {
            prepared.enqueue(&ctx).unwrap();
        } else {
            fused_routed_moe(
                &ctx,
                EdgeNvfp4MoeArgs {
                    config,
                    intermediate: INTERMEDIATE,
                    input: &input,
                    expert_ids: &expert_ids,
                    expert_weights: &expert_weights,
                    weights: EdgeNvfp4MoeWeights {
                        fc1_weight: &fc1_weight,
                        fc1_scales: &fc1_scales,
                        fc1_alpha: &unit,
                        input_global_scale: &unit,
                        fc2_weight: &fc2_weight,
                        fc2_scales: &fc2_scales,
                        fc2_alpha: &unit,
                        down_input_scale: &unit,
                    },
                    workspace: &workspace,
                    output: &mut output,
                },
            )
            .unwrap();
        }
    };
    run();
    ctx.synchronize().unwrap();
    let iterations = std::env::var("APXINF_EDGE_MOE_BENCH_ITERS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1);
    let started = Instant::now();
    for _ in 0..iterations {
        run();
    }
    ctx.synchronize().unwrap();
    let measured = started.elapsed();
    drop(run);
    let eager = transfers::to_cpu(&output)
        .unwrap()
        .storage()
        .as_cpu()
        .unwrap()
        .to_vec();
    let prepared = source_prepared.unwrap_or_else(|| prepare(false, &output));
    let graph = apxinf_cuda_new::capture(&ctx, || prepared.enqueue(&ctx)).unwrap();
    drop(prepared);
    drop(input);
    drop(expert_ids);
    drop(expert_weights);
    drop(fc1_weight);
    drop(fc1_scales);
    drop(fc2_weight);
    drop(fc2_scales);
    drop(unit);
    drop(workspace);
    for _ in 0..3 {
        graph.replay().unwrap();
    }
    ctx.synchronize().unwrap();
    assert_eq!(
        transfers::to_cpu(&output)
            .unwrap()
            .storage()
            .as_cpu()
            .unwrap(),
        eager
    );
    println!(
        "Edge SM110 NVFP4 MoE tokens={tokens}: {:?}/iteration",
        measured / iterations
    );

    if source_profile {
        // Original W4A4 QDQ on this constant fixture gives an unweighted
        // expert output of exactly16.5. The original expert-ID loop with
        // these binary-exact normalized weights gives the fixed values below.
        // Both a slot-ordered profile sum and one final rounding give16.5,
        // so neither wrong reduction can satisfy this strict check.
        let expected: f32 = if profile == DType::BF16 {
            16.625
        } else {
            16.515625
        };
        for (index, value) in transfers::to_cpu(&output)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "source-profile output[{index}]"
            );
        }
        return;
    }

    let effective_input = quant_dequant_block(1.0, 1.0);
    let projection_weight = 0.5 * decode_cache_element(scale_code);
    let rounded = |value| {
        if profile == DType::F16 {
            f16::from_f32(value).to_f32()
        } else {
            bf16::from_f32(value).to_f32()
        }
    };
    let gate = rounded(HIDDEN as f32 * effective_input * projection_weight);
    let activated = (gate / (1.0 + (-gate).exp())) * gate;
    let effective_intermediate = quant_dequant_block(activated, 1.0);
    let expected = if profile == DType::F16 {
        rounded(
            rounded(
                INTERMEDIATE as f32 * effective_intermediate * projection_weight / TOP_K as f32,
            ) * TOP_K as f32,
        )
    } else {
        rounded(INTERMEDIATE as f32 * effective_intermediate * projection_weight)
    };
    let actual = transfers::to_cpu(&output).unwrap().to_f32_vec().unwrap();
    let tolerance = if profile == DType::F16 {
        (expected.abs() * 0.01).max(0.005)
    } else {
        expected.abs().max(1.0) * 0.08
    };
    for (index, value) in actual.into_iter().enumerate() {
        assert!(value.is_finite(), "output[{index}] is not finite");
        assert!(
            (value - expected).abs() <= tolerance,
            "output[{index}]={value}, expected {expected} within {tolerance}"
        );
    }
}

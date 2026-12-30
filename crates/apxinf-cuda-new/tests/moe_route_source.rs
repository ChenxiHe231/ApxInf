use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::ops::{
    routed_moe_route_topk_source_order, RoutedMoeConfig, RoutedMoeRouteTopkArgs,
};
use apxinf_cuda_new::transfers::{to_cpu, to_cuda_on_stream};
use apxinf_cuda_new::{capture, CudaBuffer, CudaContext};
fn raw(t: &Tensor) -> Vec<u8> {
    to_cpu(t).unwrap().storage().as_cpu().unwrap().to_vec()
}
#[test]
fn source_router_reference_graph_and_contracts() {
    let ctx = CudaContext::new(0).unwrap();
    for (name, dt, weights) in [
        (
            "fp16",
            DType::F16,
            include_bytes!("fixtures/moe_route_source/fp16.bin").as_slice(),
        ),
        (
            "bf16",
            DType::BF16,
            include_bytes!("fixtures/moe_route_source/bf16.bin").as_slice(),
        ),
        (
            "fp32",
            DType::F32,
            include_bytes!("fixtures/moe_route_source/fp32.bin").as_slice(),
        ),
    ] {
        let total = 1024usize;
        let item_bytes = if dt == DType::F32 { 4 } else { 2 };
        let mut inputs = Vec::new();
        let mut ids = Vec::new();
        for row in 0..total {
            let mut values: Vec<f32> = (0..256)
                .map(|column| ((row * 1009 + column * 9176) % 65521) as f32 / 32768.0 - 8.0)
                .collect();
            for slot in 0..8 {
                values[(row * 13 + slot * 29) % 256] = slot as f32
                    * (0.0625 + ((row * 29) % 23) as f32 / 32.0)
                    + ((row * 37) % 127) as f32 / 64.0
                    + ((row * (slot * 17 + 11)) % 17) as f32 / 1024.0;
            }
            for value in values {
                match dt {
                    DType::F16 => inputs
                        .extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes()),
                    DType::BF16 => inputs
                        .extend_from_slice(&half::bf16::from_f32(value).to_bits().to_le_bytes()),
                    DType::F32 => inputs.extend_from_slice(&value.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            for slot in (0..8).rev() {
                ids.extend_from_slice(&(((row * 13 + slot * 29) % 256) as i32).to_le_bytes());
            }
        }
        assert_eq!(weights.len(), total * 8 * 4);
        for rows in [1, 3, 29, 128, 129, 1024] {
            let x = to_cuda_on_stream(
                &ctx,
                Tensor::from_raw(
                    vec![rows, 256].into(),
                    dt,
                    Device::Cpu,
                    inputs[..rows * 256 * item_bytes].to_vec(),
                )
                .unwrap(),
            )
            .unwrap();
            let is = CudaBuffer::alloc(rows * 8 * 4 + 256, 0).unwrap();
            let ws = CudaBuffer::alloc(rows * 8 * 4 + 256, 0).unwrap();
            is.copy_from_host(&vec![0xa5; rows * 8 * 4 + 256]).unwrap();
            ws.copy_from_host(&vec![0xa5; rows * 8 * 4 + 256]).unwrap();
            let mut y = is
                .view(128, rows * 8 * 4)
                .unwrap()
                .as_tensor(vec![rows, 8].into(), DType::I32)
                .unwrap();
            let mut w = ws
                .view(128, rows * 8 * 4)
                .unwrap()
                .as_tensor(vec![rows, 8].into(), DType::F32)
                .unwrap();
            let mut forward = || {
                routed_moe_route_topk_source_order(
                    &ctx,
                    RoutedMoeRouteTopkArgs {
                        config: RoutedMoeConfig::new(256, 8),
                        logits: &x,
                        expert_ids: &mut y,
                        expert_weights: &mut w,
                    },
                )
            };
            forward().unwrap();
            drop(forward);
            ctx.synchronize().unwrap();
            assert_eq!(
                raw(&y),
                ids[..rows * 8 * 4],
                "{name}/{rows} IDs ascending tie policy"
            );
            assert_eq!(
                raw(&w),
                weights[..rows * 8 * 4],
                "{name}/{rows} FP32 source per-expert weights"
            );
            let graph = capture(&ctx, || {
                routed_moe_route_topk_source_order(
                    &ctx,
                    RoutedMoeRouteTopkArgs {
                        config: RoutedMoeConfig::new(256, 8),
                        logits: &x,
                        expert_ids: &mut y,
                        expert_weights: &mut w,
                    },
                )
            })
            .unwrap();
            for _ in 0..2 {
                graph.replay().unwrap();
                ctx.synchronize().unwrap();
                assert_eq!(raw(&w), weights[..rows * 8 * 4]);
                assert_eq!(raw(&y), ids[..rows * 8 * 4]);
            }
            assert_eq!(raw(&x), inputs[..rows * 256 * item_bytes]);
            // Mutate the same allocation: a uniform row has the declared deterministic
            // tie policy and exact normalized weights, including after graph capture.
            let zeros = to_cuda_on_stream(
                &ctx,
                Tensor::from_raw(
                    vec![rows, 256].into(),
                    dt,
                    Device::Cpu,
                    vec![0; rows * 256 * item_bytes],
                )
                .unwrap(),
            )
            .unwrap();
            apxinf_cuda_new::transfers::copy_cuda_to_cuda(&ctx, &zeros, &x).unwrap();
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            let want_ids: Vec<_> = (0..rows)
                .flat_map(|_| (0i32..8).flat_map(i32::to_le_bytes))
                .collect();
            let want_w: Vec<_> = (0..rows * 8).flat_map(|_| 0.125f32.to_le_bytes()).collect();
            assert_eq!(raw(&y), want_ids);
            assert_eq!(raw(&w), want_w);
            for storage in [&is, &ws] {
                let mut guard = vec![0; rows * 8 * 4 + 256];
                storage.copy_to_host(&mut guard).unwrap();
                assert!(guard[..128]
                    .iter()
                    .chain(&guard[128 + rows * 8 * 4..])
                    .all(|&b| b == 0xa5));
            }
            for config in [
                RoutedMoeConfig::new(128, 8),
                RoutedMoeConfig::new(256, 4),
                RoutedMoeConfig {
                    renormalize: false,
                    ..RoutedMoeConfig::new(256, 8)
                },
            ] {
                assert!(routed_moe_route_topk_source_order(
                    &ctx,
                    RoutedMoeRouteTopkArgs {
                        config,
                        logits: &x,
                        expert_ids: &mut y,
                        expert_weights: &mut w
                    }
                )
                .is_err());
            }
            println!("{name}/{rows}: source FP32 weights and declared IDs exact, eager/Graph/read-only/guards/changed-input/rejections");
        }
    }
}

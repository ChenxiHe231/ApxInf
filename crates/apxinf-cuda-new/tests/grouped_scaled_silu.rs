//! Independent GPU SiLU goldens for every finite 16-bit input, divided by four.
use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::ops::{grouped_mixer, GroupedMixerArgs};
use apxinf_cuda_new::transfers::{to_cpu, to_cuda_on_stream};
use apxinf_cuda_new::{capture, CudaBuffer, CudaContext};

fn raw(t: &Tensor) -> Vec<u8> {
    to_cpu(t).unwrap().storage().as_cpu().unwrap().to_vec()
}

#[test]
fn scaled_silu_matches_original_gpu_all_finite_f16_bf16() {
    let ctx = CudaContext::new(0).unwrap();
    for (dtype, exponent_mask, expected) in [
        (
            DType::F16,
            0x7c00u16,
            include_bytes!("fixtures/grouped_scaled_silu/fp16.bin").as_slice(),
        ),
        (
            DType::BF16,
            0x7f80u16,
            include_bytes!("fixtures/grouped_scaled_silu/bf16.bin").as_slice(),
        ),
    ] {
        // Enumerate IEEE encodings; the reference is independently generated
        // by the original Torch GPU operation, rather than the native formula.
        let input: Vec<u8> = (0..=u16::MAX)
            .filter(|bits| bits & exponent_mask != exponent_mask)
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(input.len(), expected.len());
        let shape = vec![input.len() / 2 / 256, 256];
        let x = to_cuda_on_stream(
            &ctx,
            Tensor::from_raw(shape.clone().into(), dtype, Device::Cpu, input.clone()).unwrap(),
        )
        .unwrap();
        let storage = CudaBuffer::alloc(expected.len() + 256, 0).unwrap();
        storage
            .copy_from_host(&vec![0xa5; expected.len() + 256])
            .unwrap();
        let y = storage
            .view(128, expected.len())
            .unwrap()
            .as_tensor(shape.into(), dtype)
            .unwrap();
        let forward = || {
            grouped_mixer(
                &ctx,
                GroupedMixerArgs::ScaledSilu {
                    input: &x,
                    groups: 4,
                    output: &y,
                },
            )
        };
        forward().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(raw(&y), expected, "{dtype:?} eager source bytes");
        let graph = capture(&ctx, forward).unwrap();
        for _ in 0..2 {
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(raw(&y), expected, "{dtype:?} captured source bytes");
        }
        assert_eq!(raw(&x), input, "{dtype:?} read-only input");
        let mut guarded = vec![0; expected.len() + 256];
        storage.copy_to_host(&mut guarded).unwrap();
        assert!(guarded[..128]
            .iter()
            .chain(&guarded[128 + expected.len()..])
            .all(|&v| v == 0xa5));
        println!(
            "{dtype:?}: {} finite inputs source-exact, eager/Graph/read-only/guards",
            expected.len() / 2
        );
    }
}

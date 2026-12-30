use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::ops::{gdn_sigmoid_norm, GdnGate, GdnGatedNormArgs};
use apxinf_cuda_new::transfers::{to_cpu, to_cuda_on_stream};
use apxinf_cuda_new::{capture, CudaBuffer, CudaContext};

fn bytes(t: &Tensor) -> Vec<u8> {
    to_cpu(t).unwrap().storage().as_cpu().unwrap().to_vec()
}

fn upload(ctx: &CudaContext, shape: Vec<usize>, dtype: DType, raw: Vec<u8>) -> Tensor {
    to_cuda_on_stream(
        ctx,
        Tensor::from_raw(shape.into(), dtype, Device::Cpu, raw).unwrap(),
    )
    .unwrap()
}

#[test]
fn source_sigmoid_norm_fixtures_match_both_profiles_and_gate_layouts() {
    let ctx = CudaContext::new(0).unwrap();
    let fixtures: [(DType, &[u8], &[u8], &[u8], &[u8]); 2] = [
        (
            DType::BF16,
            include_bytes!("fixtures/gdn_sigmoid128/bf16/input.bin"),
            include_bytes!("fixtures/gdn_sigmoid128/bf16/gate.bin"),
            include_bytes!("fixtures/gdn_sigmoid128/bf16/gamma.bin"),
            include_bytes!("fixtures/gdn_sigmoid128/bf16/expected.bin"),
        ),
        (
            DType::F16,
            include_bytes!("fixtures/gdn_sigmoid128/fp16/input.bin"),
            include_bytes!("fixtures/gdn_sigmoid128/fp16/gate.bin"),
            include_bytes!("fixtures/gdn_sigmoid128/fp16/gamma.bin"),
            include_bytes!("fixtures/gdn_sigmoid128/fp16/expected.bin"),
        ),
    ];
    for (dtype, row, gate_row, gamma, expected_row) in fixtures {
        // Three rows also cover the final CTA's inactive fourth warp.
        for strided in [false, true] {
            let shape = if strided {
                vec![3, 128]
            } else {
                vec![1, 3, 128]
            };
            let input_bytes = row.repeat(3);
            let input = upload(&ctx, shape.clone(), dtype, input_bytes.clone());
            let gate_bytes = if strided {
                let mut value = vec![0xa5; 32];
                value.extend(gate_row.repeat(3));
                value.extend([0xa5; 32]);
                value
            } else {
                gate_row.repeat(3)
            };
            let gate_shape = if strided { vec![1, 416] } else { shape.clone() };
            let gate = upload(&ctx, gate_shape, dtype, gate_bytes.clone());
            let weight = upload(&ctx, vec![128], dtype, gamma.to_vec());
            let length = input_bytes.len();
            let guarded = CudaBuffer::alloc(length + 256, 0).unwrap();
            guarded.copy_from_host(&vec![0xa5; length + 256]).unwrap();
            let output = guarded
                .view(128, length)
                .unwrap()
                .as_tensor(shape.into(), dtype)
                .unwrap();
            let enqueue = || {
                gdn_sigmoid_norm(
                    &ctx,
                    GdnGatedNormArgs {
                        input: &input,
                        gate: if strided {
                            GdnGate::Strided {
                                tensor: &gate,
                                column_offset: 16,
                                heads: 3,
                            }
                        } else {
                            GdnGate::Dense(&gate)
                        },
                        weight: &weight,
                        output: &output,
                        quantized: None,
                        epsilon: 1e-6,
                    },
                )
            };
            enqueue().unwrap();
            ctx.synchronize().unwrap();
            let expected = expected_row.repeat(3);
            assert_eq!(bytes(&output), expected);
            let graph = capture(&ctx, enqueue).unwrap();
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(bytes(&output), expected);
            let buffer = CudaBuffer::from_tensor(&input).unwrap();
            buffer.copy_from_host(&vec![0; length]).unwrap();
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            assert!(to_cpu(&output)
                .unwrap()
                .to_f32_vec()
                .unwrap()
                .iter()
                .all(|&x| x == 0.0));
            buffer.copy_from_host(&input_bytes).unwrap();
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(bytes(&output), expected);
            assert_eq!(bytes(&input), input_bytes);
            assert_eq!(bytes(&gate), gate_bytes);
            assert_eq!(bytes(&weight), gamma);
            let mut all = vec![0; length + 256];
            guarded.copy_to_host(&mut all).unwrap();
            assert!(all[..128]
                .iter()
                .chain(&all[128 + length..])
                .all(|&x| x == 0xa5));
        }
    }
}

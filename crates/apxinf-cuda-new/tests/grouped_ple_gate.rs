use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::ops::{grouped_mixer, GroupedMixerArgs};
use apxinf_cuda_new::transfers::{to_cpu, to_cuda_on_stream};
use apxinf_cuda_new::{capture, CudaBuffer, CudaContext};

const WIDTH: usize = 2048;

fn upload(ctx: &CudaContext, shape: Vec<usize>, values: &[u16]) -> Tensor {
    let data = values.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    let host = Tensor::from_raw(shape.into(), DType::F16, Device::Cpu, data).unwrap();
    to_cuda_on_stream(ctx, host).unwrap()
}

fn raw(tensor: &Tensor) -> Vec<u8> {
    to_cpu(tensor).unwrap().storage().as_cpu().unwrap().to_vec()
}

#[test]
fn ple_gate_matches_fp16_source_at_scalar_division_midpoint() {
    let ctx = CudaContext::new(0).unwrap();
    let mut keys = vec![0; WIDTH];
    // -594.5: the rounded dot from the real Qwen4 FP16 PLE witness.
    keys[0] = 0xe0a5;
    let shape = vec![1, 1, WIDTH];
    let key = upload(&ctx, shape.clone(), &keys);
    let query = upload(&ctx, shape.clone(), &vec![0x3c00; WIDTH]);
    let value = upload(&ctx, vec![1, WIDTH], &vec![0x3c00; WIDTH]);
    let output = ctx.allocate_output(shape.into(), DType::F16).unwrap();
    let forward = || {
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::SignedSqrtDotGate {
                key: &key,
                query: &query,
                value: &value,
                output: &output,
            },
        )
    };
    // The original source scalar divisor gives the FP16 sigmoid 0.0260009765625.
    let expected = 0x26a8u16.to_le_bytes().repeat(WIDTH);
    forward().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw(&output), expected);
    let graph = capture(&ctx, forward).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw(&output), expected);
    CudaBuffer::from_tensor(&value)
        .unwrap()
        .copy_from_host(&vec![0; WIDTH * 2])
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw(&output), vec![0; WIDTH * 2]);
    assert_eq!(
        raw(&key),
        keys.iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect::<Vec<_>>()
    );
}

#[test]
fn ordered_ple_gate_matches_fp16_source_at_a_reduction_midpoint() {
    let ctx = CudaContext::new(0).unwrap();
    let (tokens, groups) = (4, 4);
    let shape = vec![tokens, groups, WIDTH];
    let mut keys = vec![0; tokens * groups * WIDTH];
    // The FP32 reduction order makes the FP16 sum -2628 or -2630.
    keys[659] = 0xe922; // -2628
    keys[1161] = 0xbc00; // -1
    keys[381] = 0x8800; // -2^-13
    keys[1785] = 0x8001; // -2^-24
    let key = upload(&ctx, shape.clone(), &keys);
    let query = upload(&ctx, shape.clone(), &vec![0x3c00; keys.len()]);
    let value = upload(&ctx, vec![tokens, WIDTH], &vec![0x3c00; tokens * WIDTH]);
    let output = ctx.allocate_output(shape.into(), DType::F16).unwrap();

    grouped_mixer(
        &ctx,
        GroupedMixerArgs::SignedSqrtDotGate {
            key: &key,
            query: &query,
            value: &value,
            output: &output,
        },
    )
    .unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(
        &raw(&output)[..WIDTH * 2],
        0x0ffeu16.to_le_bytes().repeat(WIDTH)
    );

    let ordered = || {
        grouped_mixer(
            &ctx,
            GroupedMixerArgs::SignedSqrtDotGateOrdered {
                key: &key,
                query: &query,
                value: &value,
                output: &output,
                lanes: 32,
            },
        )
    };
    let mut expected = 0x1003u16.to_le_bytes().repeat(WIDTH);
    expected.extend_from_slice(
        &0x3800u16
            .to_le_bytes()
            .repeat((tokens * groups - 1) * WIDTH),
    );
    ordered().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw(&output), expected);
    let graph = capture(&ctx, ordered).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(raw(&output), expected);
}

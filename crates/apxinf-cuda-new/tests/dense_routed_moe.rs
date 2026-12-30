//! Public prepared dense-expert math, capture lifetime and invalid-route tests.
use apxinf_core::{DType, Tensor};
use apxinf_cuda_new::{
    capture,
    ops::{PreparedDenseRoutedMoe, PreparedDenseRoutedMoeArgs, RoutedMoeConfig},
    transfers::zero_cuda,
    CudaBuffer, CudaContext,
};
use half::{bf16, f16};
#[path = "../src/ops/tests/precision/torch_l3_fixtures.rs"]
#[allow(dead_code)]
mod golden;
fn tensor(ctx: &CudaContext, shape: Vec<usize>, dt: DType, bytes: &[u8]) -> Tensor {
    let b = CudaBuffer::alloc(bytes.len(), ctx.device_id()).unwrap();
    b.copy_from_host_on(bytes, ctx.stream()).unwrap();
    b.as_tensor(shape.into(), dt).unwrap()
}
fn empty(ctx: &CudaContext, shape: Vec<usize>, dt: DType) -> Tensor {
    let t = ctx.allocate_output(shape.into(), dt).unwrap();
    zero_cuda(ctx, &t).unwrap();
    t
}
fn read(t: &Tensor) -> Vec<u8> {
    let b = CudaBuffer::from_tensor(t).unwrap();
    let mut data = vec![0; t.size_in_bytes()];
    b.copy_to_host(&mut data).unwrap();
    data
}
fn profile_word(source: u16, dt: DType) -> u16 {
    if dt == DType::BF16 {
        source
    } else {
        f16::from_f32(bf16::from_bits(source).to_f32()).to_bits()
    }
}
fn exercise(dt: DType) {
    let ctx = CudaContext::new(0).unwrap();
    if ctx.caps().sm != 110 {
        return;
    }
    assert!(PreparedDenseRoutedMoe::available());
    let g = empty(&ctx, vec![256, 1024, 2048], dt);
    let d = empty(&ctx, vec![256, 2048, 512], dt);
    // Keep sparse fixture writes ordered after the async zero fills.
    let gb = CudaBuffer::from_tensor(&g).unwrap();
    let db = CudaBuffer::from_tensor(&d).unwrap();
    for expert in 0..8 {
        for row in 0..4 {
            let target = if row < 2 { row } else { 512 + row - 2 };
            let words: Vec<u8> = golden::DENSE_GATE_UP_SOURCE
                [expert * 8 + row * 2..expert * 8 + row * 2 + 2]
                .iter()
                .flat_map(|&v| profile_word(v, dt).to_ne_bytes())
                .collect();
            gb.view((expert * 1024 + target) * 2048 * 2, 4)
                .unwrap()
                .copy_from_host_on(&words, ctx.stream())
                .unwrap();
            let words: Vec<u8> = golden::DENSE_DOWN_SOURCE
                [expert * 8 + row * 2..expert * 8 + row * 2 + 2]
                .iter()
                .flat_map(|&v| profile_word(v, dt).to_ne_bytes())
                .collect();
            db.view((expert * 2048 + row) * 512 * 2, 4)
                .unwrap()
                .copy_from_host_on(&words, ctx.stream())
                .unwrap();
        }
    }
    let (input, weights, expected) = if dt == DType::BF16 {
        (
            golden::DENSE_BF16_INPUT,
            golden::DENSE_BF16_WEIGHTS,
            golden::DENSE_BF16_OUTPUT,
        )
    } else {
        (
            golden::DENSE_FP16_INPUT,
            golden::DENSE_FP16_WEIGHTS,
            golden::DENSE_FP16_OUTPUT,
        )
    };
    let mut expanded = vec![0u16; 4 * 2048];
    for i in 0..4 {
        expanded[i * 2048..i * 2048 + 2].copy_from_slice(&input[i * 2..i * 2 + 2]);
    }
    let input = tensor(
        &ctx,
        vec![4, 2048],
        dt,
        &expanded
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let ids = tensor(
        &ctx,
        vec![4, 8],
        DType::I32,
        &golden::DENSE_IDS
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let weights = tensor(
        &ctx,
        vec![4, 8],
        DType::F32,
        &weights
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let out = empty(&ctx, vec![4, 2048], dt);
    let flags = empty(&ctx, vec![1], DType::I32);
    let args = || PreparedDenseRoutedMoeArgs {
        config: RoutedMoeConfig::new(256, 8),
        input: &input,
        expert_ids: &ids,
        expert_weights: &weights,
        gate_up_weight: &g,
        down_weight: &d,
        output: &out,
        error_flags: &flags,
    };
    let prepared = PreparedDenseRoutedMoe::new(&ctx, args()).unwrap();
    prepared.enqueue(&ctx).unwrap();
    ctx.synchronize().unwrap();
    let eager = read(&out);
    let output_words: Vec<_> = eager
        .chunks_exact(2)
        .map(|v| u16::from_ne_bytes([v[0], v[1]]))
        .collect();
    for row in 0..4 {
        assert_eq!(
            &output_words[row * 2048..row * 2048 + 4],
            &expected[row * 4..row * 4 + 4]
        );
        assert!(output_words[row * 2048 + 4..(row + 1) * 2048]
            .iter()
            .all(|&v| v & 0x7fff == 0));
    }
    assert_eq!(read(&flags), [0; 4]);
    let peer = PreparedDenseRoutedMoe::new(&ctx, args()).unwrap();
    drop(peer);
    let graph = capture(&ctx, || prepared.enqueue(&ctx)).unwrap();
    let input_binding = CudaBuffer::from_tensor(&input).unwrap();
    let ids_binding = CudaBuffer::from_tensor(&ids).unwrap();
    let flags_binding = CudaBuffer::from_tensor(&flags).unwrap();
    // Graph retains all input weights, native module and workspace after owners die.
    drop(prepared);
    drop(input);
    drop(ids);
    drop(weights);
    drop(g);
    drop(d);
    drop(gb);
    drop(db);
    for _ in 0..3 {
        graph.replay().unwrap();
    }
    ctx.synchronize().unwrap();
    assert_eq!(read(&out), eager);
    input_binding
        .copy_from_host_on(&vec![0; 4 * 2048 * 2], ctx.stream())
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(read(&out).iter().all(|&v| v == 0));
    let mut poisoned = golden::DENSE_IDS
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect::<Vec<_>>();
    poisoned[..4].copy_from_slice(&(-1i32).to_ne_bytes());
    ids_binding.copy_from_host_on(&poisoned, ctx.stream()).unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(read(&flags), [1, 0, 0, 0]);
    assert!(read(&out).iter().all(|&v| v == 0));
    flags_binding.copy_from_host_on(&[0; 4], ctx.stream()).unwrap();
    drop(graph);
}
#[test]
fn bf16_dense_experts_match_torch_and_retain_graph_storage() {
    exercise(DType::BF16);
}
#[test]
fn fp16_dense_experts_match_torch_and_retain_graph_storage() {
    exercise(DType::F16);
}

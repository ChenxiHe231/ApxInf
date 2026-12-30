//! Separate FP32-QK verifier: public capture lifetime and transactional state.
use apxinf_core::{DType, Shape, Tensor};
use apxinf_cuda_new::{
    capture,
    ops::{
        gdn_recurrent_scan_separate, gdn_recurrent_verify_separate, GdnRecurrentScanArgs,
        GdnRecurrentVerifyArgs,
    },
    CudaBuffer, CudaContext,
};
use half::{bf16, f16};

fn tensor(shape: Vec<usize>, dt: DType, values: &[f32]) -> Tensor {
    let data: Vec<u8> = values
        .iter()
        .flat_map(|&v| match dt {
            DType::F32 => v.to_ne_bytes().to_vec(),
            DType::BF16 => bf16::from_f32(v).to_bits().to_ne_bytes().to_vec(),
            DType::F16 => f16::from_f32(v).to_bits().to_ne_bytes().to_vec(),
            _ => unreachable!(),
        })
        .collect();
    let buffer = CudaBuffer::alloc(data.len(), 0).unwrap();
    buffer.copy_from_host(&data).unwrap();
    buffer.as_tensor(Shape::new(shape), dt).unwrap()
}
fn bytes(tensor: &Tensor) -> Vec<u8> {
    let buffer = CudaBuffer::from_tensor(tensor).unwrap();
    let mut data = vec![0; tensor.size_in_bytes()];
    buffer.copy_to_host(&mut data).unwrap();
    data
}
fn execute(
    ctx: &CudaContext,
    args: GdnRecurrentVerifyArgs<'_>,
    source_order: bool,
    checkpoints: bool,
) -> apxinf_core::Result<()> {
    if source_order {
        gdn_recurrent_scan_separate(
            ctx,
            GdnRecurrentScanArgs {
                source: args.source,
                query: args.query,
                key: args.key,
                value: args.value,
                gate_log: args.gate_log,
                beta: args.beta,
                state: args.state,
                output: args.output,
                checkpoints: checkpoints.then_some(args.checkpoints),
            },
        )
    } else {
        gdn_recurrent_verify_separate(ctx, args)
    }
}
fn exercise(dt: DType, source_order: bool, tokens: usize, with_checkpoints: bool) {
    let ctx = CudaContext::new(0).unwrap();
    let mut keys = vec![0.; tokens * 16 * 128];
    for h in 0..tokens * 16 {
        keys[h * 128] = 1.;
    }
    let q = tensor(vec![tokens, 16, 128], DType::F32, &keys);
    let k = tensor(vec![tokens, 16, 128], DType::F32, &keys);
    let v = tensor(vec![tokens, 32, 128], dt, &vec![1.; tokens * 4096]);
    let g = tensor(vec![tokens, 32], DType::F32, &vec![0.; tokens * 32]);
    let beta = tensor(vec![tokens, 32], DType::F32, &vec![0.5; tokens * 32]);
    let source = tensor(vec![32, 128, 128], DType::F32, &vec![0.25; 32 * 128 * 128]);
    let state = tensor(vec![32, 128, 128], DType::F32, &vec![-9.; 32 * 128 * 128]);
    let out = tensor(vec![tokens, 32, 128], dt, &vec![-9.; tokens * 4096]);
    let checkpoints = tensor(
        vec![tokens, 32, 128, 128],
        DType::F32,
        &vec![-9.; tokens * 32 * 128 * 128],
    );
    let args = || GdnRecurrentVerifyArgs {
        source: &source,
        query: &q,
        key: &k,
        value: &v,
        gate_log: &g,
        beta: &beta,
        state: &state,
        output: &out,
        checkpoints: &checkpoints,
    };
    let initial = bytes(&source);
    execute(&ctx, args(), source_order, with_checkpoints).unwrap();
    ctx.synchronize().unwrap();
    let expected = bytes(&out);
    let expected_state = bytes(&state);
    let expected_cp = bytes(&checkpoints);
    let mut current = 0.25f32;
    for (t, row) in expected.chunks_exact(4096 * 2).enumerate() {
        current += (1. - current) * 0.5;
        let result = current * 0.08838834764831844f32;
        let word = if dt == DType::BF16 {
            bf16::from_f32(result).to_bits()
        } else {
            f16::from_f32(result).to_bits()
        };
        assert!(
            row.chunks_exact(2)
                .all(|b| u16::from_ne_bytes([b[0], b[1]]) == word),
            "token {t}"
        );
    }
    if with_checkpoints {
        let words: Vec<f32> = expected_cp
            .chunks_exact(4)
            .map(|x| f32::from_ne_bytes(x.try_into().unwrap()))
            .collect();
        let mut current = 0.25f32;
        for token in 0..tokens - 1 {
            current += (1.0 - current) * 0.5;
            for row in words[token * 32 * 128 * 128..(token + 1) * 32 * 128 * 128].chunks_exact(128)
            {
                assert_eq!(row[0], current);
                assert!(row[1..].iter().all(|&x| x == 0.25));
            }
        }
    }
    assert_eq!(bytes(&source), initial);
    let untouched = (-9f32).to_ne_bytes();
    assert!(expected_cp[(tokens - 1) * 32 * 128 * 128 * 4..]
        .chunks_exact(4)
        .all(|b| b == untouched));
    let mut alias = args();
    alias.state = &source;
    assert!(execute(&ctx, alias, source_order, with_checkpoints).is_err());
    let graph = capture(&ctx, || {
        execute(&ctx, args(), source_order, with_checkpoints)
    })
    .unwrap();
    let value_binding = CudaBuffer::from_tensor(&v).unwrap();
    drop(q);
    drop(k);
    drop(v);
    drop(g);
    drop(beta);
    drop(source);
    for _ in 0..3 {
        graph.replay().unwrap();
    }
    ctx.synchronize().unwrap();
    assert_eq!(bytes(&out), expected);
    assert_eq!(bytes(&state), expected_state);
    assert_eq!(bytes(&checkpoints), expected_cp);
    value_binding
        .copy_from_host(&vec![0; tokens * 4096 * 2])
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_ne!(bytes(&out), expected);
    drop(graph);
}
#[test]
fn bf16_verify_graph_retains_readonly_inputs_and_prefix_states() {
    exercise(DType::BF16, false, 4, true);
}
#[test]
fn fp16_verify_graph_retains_readonly_inputs_and_prefix_states() {
    exercise(DType::F16, false, 4, true);
}

#[test]
fn source_order_scan_bf16_retains_graph_and_exact_prefix_states() {
    for tokens in [1, 3, 4, 5, 8] {
        exercise(DType::BF16, true, tokens, true);
    }
}
#[test]
fn source_order_scan_fp16_retains_graph_and_exact_prefix_states() {
    for tokens in [1, 3, 4, 5, 8] {
        exercise(DType::F16, true, tokens, true);
    }
}
#[test]
fn source_order_scan_long_bf16_graph_has_no_checkpoint_writes() {
    exercise(DType::BF16, true, 129, false);
}
#[test]
fn source_order_scan_long_fp16_graph_has_no_checkpoint_writes() {
    exercise(DType::F16, true, 128, false);
}

#[test]
fn source_order_prepare_retains_graph_inputs_and_fp32_normalization() {
    use apxinf_cuda_new::ops::{gdn_staged_prepare_source_order, GdnStagedPrepareArgs};
    let ctx = CudaContext::new(0).unwrap();
    for dt in [DType::BF16, DType::F16] {
        let tokens = 3;
        let qkv = tensor(vec![tokens, 8192], dt, &vec![1.; tokens * 8192]);
        let mut taps = vec![0.; 8192 * 4];
        for c in 0..8192 {
            taps[c * 4 + 3] = 1.;
        }
        let weight = tensor(vec![8192, 4], dt, &taps);
        let history = tensor(vec![4, 8192], dt, &vec![3.; 4 * 8192]);
        let a = tensor(vec![tokens, 32], dt, &vec![0.; tokens * 32]);
        let b = tensor(vec![tokens, 32], dt, &vec![0.; tokens * 32]);
        let al = tensor(vec![32], dt, &vec![0.; 32]);
        let bias = tensor(vec![32], dt, &vec![0.; 32]);
        let query = tensor(vec![tokens, 16, 128], DType::F32, &vec![0.; tokens * 2048]);
        let key = tensor(vec![tokens, 16, 128], DType::F32, &vec![0.; tokens * 2048]);
        let value = tensor(vec![tokens, 32, 128], dt, &vec![0.; tokens * 4096]);
        let g = tensor(vec![tokens, 32], DType::F32, &vec![0.; tokens * 32]);
        let beta = tensor(vec![tokens, 32], DType::F32, &vec![0.; tokens * 32]);
        let proposal = tensor(vec![4, 8192], dt, &vec![0.; 4 * 8192]);
        let args = || GdnStagedPrepareArgs {
            qkv: &qkv,
            conv_weight: &weight,
            history: &history,
            a: &a,
            b: &b,
            a_log: &al,
            dt_bias: &bias,
            query: &query,
            key: &key,
            value: &value,
            gate_log: &g,
            beta: &beta,
            proposed_history: &proposal,
        };
        gdn_staged_prepare_source_order(&ctx, args()).unwrap();
        ctx.synchronize().unwrap();
        let qbytes = bytes(&query);
        let q: Vec<f32> = qbytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
            .collect();
        let silu = 1.0f32 / (1.0 + (-1.0f32).exp());
        let rounded = if dt == DType::BF16 {
            bf16::from_f32(silu).to_f32()
        } else {
            f16::from_f32(silu).to_f32()
        };
        let reference = rounded / (128.0 * rounded * rounded + 1e-6).sqrt();
        assert!(q.iter().all(|&x| (x - reference).abs() < 1e-7));
        assert!(q.iter().all(|&x| x != bf16::from_f32(x).to_f32()));
        assert_eq!(bytes(&key), qbytes);
        let expected_v = bytes(&value);
        let expected_history = bytes(&history);
        let expected_proposal = bytes(&proposal);
        let mut bad = args();
        bad.proposed_history = &history;
        assert!(gdn_staged_prepare_source_order(&ctx, bad).is_err());
        let mut bad = args();
        bad.query = &key;
        assert!(gdn_staged_prepare_source_order(&ctx, bad).is_err());
        let graph = capture(&ctx, || gdn_staged_prepare_source_order(&ctx, args())).unwrap();
        let qkv_binding = CudaBuffer::from_tensor(&qkv).unwrap();
        drop(qkv);
        drop(weight);
        drop(history);
        drop(a);
        drop(b);
        drop(al);
        drop(bias);
        for _ in 0..3 {
            graph.replay().unwrap();
        }
        ctx.synchronize().unwrap();
        assert_eq!(bytes(&query), qbytes);
        assert_eq!(bytes(&value), expected_v);
        assert_eq!(bytes(&proposal), expected_proposal);
        let word = if dt == DType::BF16 {
            bf16::from_f32(2.).to_bits()
        } else {
            f16::from_f32(2.).to_bits()
        };
        qkv_binding
            .copy_from_host(&word.to_ne_bytes().repeat(tokens * 8192))
            .unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_ne!(bytes(&value), expected_v);
        assert_ne!(bytes(&proposal), expected_proposal);
        assert_eq!(
            &bytes(&proposal)[..8192 * 2],
            &expected_history[tokens * 8192 * 2..]
        );
    }
}

//! Public API regression against retained original-source chunk64 goldens.
use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::transfers::{to_cpu, to_cuda_on_stream};
use apxinf_cuda_new::{
    capture, CudaBuffer, CudaContext, PreparedGdnChunkScan, PreparedGdnChunkScanArgs,
};
use std::path::Path;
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
fn guarded(shape: Vec<usize>, dtype: DType, n: usize) -> (CudaBuffer, Tensor) {
    let allocation = CudaBuffer::alloc(n + 256, 0).unwrap();
    allocation.copy_from_host(&vec![0xa5; n + 256]).unwrap();
    let tensor = allocation
        .view(128, n)
        .unwrap()
        .as_tensor(shape.into(), dtype)
        .unwrap();
    (allocation, tensor)
}
fn guards(buffer: &CudaBuffer, n: usize) {
    let mut raw = vec![0; n + 256];
    buffer.copy_to_host(&mut raw).unwrap();
    assert!(raw[..128].iter().chain(&raw[128 + n..]).all(|&x| x == 0xa5));
}
struct Case {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    source: Tensor,
    state: Tensor,
    output: Tensor,
}
impl Case {
    fn args(&self) -> PreparedGdnChunkScanArgs<'_> {
        PreparedGdnChunkScanArgs {
            query: &self.q,
            key: &self.k,
            value: &self.v,
            gate_log: &self.g,
            beta: &self.beta,
            source: &self.source,
            state: &self.state,
            output: &self.output,
        }
    }
}
// Fixed source core/state bytes additionally detect accidental arithmetic changes.
#[allow(clippy::too_many_arguments)]
fn exercise(
    label: &str,
    dtype: DType,
    t: usize,
    q: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
    g: Vec<u8>,
    beta: Vec<u8>,
    initial: Vec<u8>,
    expected: Vec<u8>,
    expected_state: Vec<u8>,
) {
    let ctx = CudaContext::new(0).unwrap();
    let (og, output) = guarded(vec![t, 32, 128], dtype, expected.len());
    let (sg, state) = guarded(vec![32, 128, 128], DType::F32, expected_state.len());
    let case = Case {
        q: upload(&ctx, vec![t, 16, 128], DType::F32, q.clone()),
        k: upload(&ctx, vec![t, 16, 128], DType::F32, k.clone()),
        v: upload(&ctx, vec![t, 32, 128], dtype, v.clone()),
        g: upload(&ctx, vec![t, 32], DType::F32, g.clone()),
        beta: upload(&ctx, vec![t, 32], DType::F32, beta.clone()),
        source: upload(&ctx, vec![32, 128, 128], DType::F32, initial.clone()),
        state,
        output,
    };
    assert!(PreparedGdnChunkScan::with_resource_limit(&ctx, case.args(), 1).is_err());
    let prepared = PreparedGdnChunkScan::new(&ctx, case.args()).unwrap();
    assert!(bytes(&case.output).iter().all(|&x| x == 0xa5));
    assert!(bytes(&case.state).iter().all(|&x| x == 0xa5));
    assert_eq!(bytes(&case.source), initial);
    let mut alias = case.args();
    alias.state = &case.source;
    assert!(PreparedGdnChunkScan::new(&ctx, alias).is_err());
    let mut wrong = case.args();
    wrong.value = &case.q;
    assert!(PreparedGdnChunkScan::new(&ctx, wrong).is_err());
    let graph = capture(&ctx, || {
        assert!(PreparedGdnChunkScan::new(&ctx, case.args()).is_err());
        prepared.enqueue()
    })
    .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(bytes(&case.output), expected);
    assert_eq!(bytes(&case.state), expected_state);
    prepared.enqueue().unwrap();
    ctx.synchronize().unwrap();
    assert_eq!(bytes(&case.output), expected, "{label} {t} core");
    assert_eq!(bytes(&case.state), expected_state, "{label} {t} state");
    CudaBuffer::from_tensor(&case.q)
        .unwrap()
        .copy_from_host(&vec![0; q.len()])
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    assert!(to_cpu(&case.output)
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|&x| x == 0.));
    assert_eq!(bytes(&case.state), expected_state);
    CudaBuffer::from_tensor(&case.q)
        .unwrap()
        .copy_from_host(&q)
        .unwrap();
    graph.replay().unwrap();
    ctx.synchronize().unwrap();
    for (tensor, raw) in [
        (&case.q, &q),
        (&case.k, &k),
        (&case.v, &v),
        (&case.g, &g),
        (&case.beta, &beta),
        (&case.source, &initial),
    ] {
        assert_eq!(bytes(tensor), *raw);
    }
    let output = case.output.clone();
    let state = case.state.clone();
    drop(prepared);
    drop(case);
    drop(ctx);
    graph.replay().unwrap();
    assert_eq!(bytes(&output), expected);
    assert_eq!(bytes(&state), expected_state);
    guards(&og, expected.len());
    guards(&sg, expected_state.len());
    drop(graph);
    println!("{label} T={t}: source core/state raw exact, Graph, changed Q, readonly, guards, lifetime and rejects pass");
}

fn f32_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

#[test]
fn deterministic_original_chunk64_cold_capture_and_lifetime() {
    const T: usize = 129;
    let q = f32_bytes((0..T).flat_map(|t| {
        (0..16).flat_map(move |h| {
            (0..128).map(move |d| ((t * 13 + (h % 2) * 7 + d * 3) % 31) as f32 / 128. - 15. / 128.)
        })
    }));
    let k = f32_bytes((0..T).flat_map(|t| {
        (0..16).flat_map(move |h| {
            (0..128).map(move |d| ((t * 5 + (h % 2) * 11 + d * 7) % 29) as f32 / 128. - 14. / 128.)
        })
    }));
    let values: Vec<f32> = (0..T)
        .flat_map(|t| {
            (0..32).flat_map(move |h| {
                (0..128)
                    .map(move |d| ((t * 7 + (h % 4) * 13 + d * 5) % 61) as f32 / 32. - 30. / 32.)
            })
        })
        .collect();
    let g = f32_bytes(
        (0..T).flat_map(|t| (0..32).map(move |h| -((1 + (t * 3 + h % 4) % 11) as f32) / 256.)),
    );
    let beta = f32_bytes(
        (0..T).flat_map(|t| (0..32).map(move |h| (8 + (t + (h % 4) * 3) % 9) as f32 / 32.)),
    );
    let initial = f32_bytes((0..32).flat_map(|h| {
        (0..128).flat_map(move |value| {
            (0..128).map(move |key| {
                ((value * 3 + key * 5 + (h % 4) * 7) % 37) as f32 / 4096. - 18. / 4096.
            })
        })
    }));
    for (label, dtype, output4, state4) in [
        (
            "bf16",
            DType::BF16,
            include_bytes!("fixtures/gdn_chunk64/bf16/output.bin").as_slice(),
            include_bytes!("fixtures/gdn_chunk64/bf16/state.f32").as_slice(),
        ),
        (
            "fp16",
            DType::F16,
            include_bytes!("fixtures/gdn_chunk64/fp16/output.bin").as_slice(),
            include_bytes!("fixtures/gdn_chunk64/fp16/state.f32").as_slice(),
        ),
    ] {
        assert_eq!(output4.len(), T * 4 * 128 * 2);
        assert_eq!(state4.len(), 4 * 128 * 128 * 4);
        let v = values
            .iter()
            .flat_map(|&x| match dtype {
                DType::BF16 => half::bf16::from_f32(x).to_bits().to_le_bytes(),
                DType::F16 => half::f16::from_f32(x).to_bits().to_le_bytes(),
                _ => unreachable!(),
            })
            .collect();
        let mut expected = Vec::with_capacity(T * 32 * 128 * 2);
        for t in 0..T {
            for head in 0..32 {
                let offset = (t * 4 + head % 4) * 128 * 2;
                expected.extend_from_slice(&output4[offset..offset + 128 * 2]);
            }
        }
        let mut state = Vec::with_capacity(32 * 128 * 128 * 4);
        for head in 0..32 {
            let offset = (head % 4) * 128 * 128 * 4;
            state.extend_from_slice(&state4[offset..offset + 128 * 128 * 4]);
        }
        exercise(
            label,
            dtype,
            T,
            q.clone(),
            k.clone(),
            v,
            g.clone(),
            beta.clone(),
            initial.clone(),
            expected,
            state,
        );
    }
}

/// Optional extended acceptance against original source captures. It is ignored
/// explicitly because those checkpoint-derived captures are kept outside Git.
#[test]
#[ignore = "requires APXINF_GDN_CHUNK_GOLDENS from the original-source capture procedure"]
fn retained_original_22_boundaries() {
    let root = std::env::var("APXINF_GDN_CHUNK_GOLDENS").expect("retained source goldens required");
    for (label, dtype) in [("bf16", DType::BF16), ("fp16", DType::F16)] {
        for t in [1, 3, 4, 5, 29, 63, 64, 65, 127, 128, 129] {
            let path = Path::new(&root).join(format!("{label}-{t}"));
            let read = |name| std::fs::read(path.join(name)).unwrap();
            exercise(
                label,
                dtype,
                t,
                read("q.f32"),
                read("k.f32"),
                read("v.bin"),
                read("g.f32"),
                read("beta.f32"),
                read("initial.f32"),
                read("expected.bin"),
                read("state.f32"),
            );
        }
    }
}

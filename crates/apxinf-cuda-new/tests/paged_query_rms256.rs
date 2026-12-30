//! Original-source regression for query and key normalization at a BF16 midpoint.
//! Expected values come from the frozen source fixture, not duplicated CUDA math.
use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::{
    capture, paged_gated_qkv_prepare,
    transfers::{to_cpu, to_cuda_on_stream},
    CudaBuffer, CudaContext, PagedGatedQkvArgs,
};

fn bytes(tensor: &Tensor) -> Vec<u8> {
    to_cpu(tensor).unwrap().storage().as_cpu().unwrap().to_vec()
}

fn upload(ctx: &CudaContext, shape: Vec<usize>, dtype: DType, bytes: Vec<u8>) -> Tensor {
    to_cuda_on_stream(
        ctx,
        Tensor::from_raw(shape.into(), dtype, Device::Cpu, bytes).unwrap(),
    )
    .unwrap()
}

#[test]
fn source_qk_rms_fixture_preserves_profiles_and_graph_rebinding() {
    let ctx = CudaContext::new(0).unwrap();
    let fixtures: [(DType, &[u8], &[u8], &[u8]); 2] = [
        (
            DType::BF16,
            include_bytes!("fixtures/qsa_query_rms256/bf16/input.bin"),
            include_bytes!("fixtures/qsa_query_rms256/bf16/gamma.bin"),
            include_bytes!("fixtures/qsa_query_rms256/bf16/expected.bin"),
        ),
        (
            DType::F16,
            include_bytes!("fixtures/qsa_query_rms256/fp16/input.bin"),
            include_bytes!("fixtures/qsa_query_rms256/fp16/gamma.bin"),
            include_bytes!("fixtures/qsa_query_rms256/fp16/expected.bin"),
        ),
    ];
    for (dtype, input_row, gamma_row, expected_row) in fixtures {
        assert_eq!(
            (input_row.len(), gamma_row.len(), expected_row.len()),
            (512, 512, 512)
        );
        let mut projection = Vec::with_capacity(16 * 512 * 2);
        for _ in 0..16 {
            projection.extend_from_slice(input_row);
            projection.extend_from_slice(&[0; 512]);
        }
        let input = upload(&ctx, vec![1, 16, 512], dtype, projection.clone());
        let q_gamma = upload(&ctx, vec![256], dtype, gamma_row.to_vec());
        let k_gamma = upload(&ctx, vec![256], dtype, gamma_row.to_vec());
        let key_projection = input_row.repeat(2);
        let key = upload(&ctx, vec![1, 2, 256], dtype, key_projection.clone());
        let value = upload(&ctx, vec![1, 2, 256], dtype, vec![0; 1024]);
        let mut rotary = vec![0.0; 64];
        rotary[..32].fill(1.0);
        let table =
            to_cuda_on_stream(&ctx, Tensor::from_f32(vec![1, 64], &rotary).unwrap()).unwrap();
        let position = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[0]).unwrap()).unwrap();
        let pages =
            to_cuda_on_stream(&ctx, Tensor::from_i32(vec![2, 1], &[0, 1]).unwrap()).unwrap();
        let flags = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[0]).unwrap()).unwrap();
        let gate = ctx.allocate_output(vec![1, 16, 256].into(), dtype).unwrap();
        let pool = ctx
            .allocate_output(vec![2, 128, 2, 256].into(), dtype)
            .unwrap();
        let cached_keys = CudaBuffer::from_tensor(&pool)
            .unwrap()
            .view(0, key_projection.len())
            .unwrap()
            .as_tensor(vec![1, 2, 256].into(), dtype)
            .unwrap();
        let output_bytes = expected_row.len() * 16;
        let guarded = CudaBuffer::alloc(output_bytes + 256, 0).unwrap();
        guarded
            .copy_from_host(&vec![0xa5; output_bytes + 256])
            .unwrap();
        let query = guarded
            .view(128, output_bytes)
            .unwrap()
            .as_tensor(vec![1, 16, 256].into(), dtype)
            .unwrap();
        let enqueue = || {
            paged_gated_qkv_prepare(
                &ctx,
                PagedGatedQkvArgs {
                    query_gate: &input,
                    key: &key,
                    value: &value,
                    q_gamma: &q_gamma,
                    k_gamma: &k_gamma,
                    cos_sin: &table,
                    position: &position,
                    pages: &pages,
                    query: &query,
                    gate: &gate,
                    pool: &pool,
                    error_flags: &flags,
                },
            )
        };
        enqueue().unwrap();
        ctx.synchronize().unwrap();
        let expected = expected_row.repeat(16);
        let expected_keys = expected_row.repeat(2);
        assert_eq!(bytes(&query), expected);
        assert_eq!(bytes(&cached_keys), expected_keys);
        assert_eq!(bytes(&gate), vec![0; output_bytes]);
        let graph = capture(&ctx, enqueue).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(bytes(&query), expected);
        assert_eq!(bytes(&cached_keys), expected_keys);

        let input_buffer = CudaBuffer::from_tensor(&input).unwrap();
        let key_buffer = CudaBuffer::from_tensor(&key).unwrap();
        input_buffer
            .copy_from_host(&vec![0; projection.len()])
            .unwrap();
        let zero_keys = vec![0; key_projection.len()];
        key_buffer.copy_from_host(&zero_keys).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert!(to_cpu(&query)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .iter()
            .all(|&x| x == 0.0));
        assert_eq!(bytes(&cached_keys), zero_keys);
        input_buffer.copy_from_host(&projection).unwrap();
        key_buffer.copy_from_host(&key_projection).unwrap();
        graph.replay().unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(bytes(&query), expected);
        assert_eq!(bytes(&cached_keys), expected_keys);
        assert_eq!(bytes(&input), projection);
        assert_eq!(bytes(&key), key_projection);
        assert_eq!(bytes(&q_gamma), gamma_row);
        assert_eq!(bytes(&k_gamma), gamma_row);
        assert_eq!(bytes(&flags), vec![0; 4]);
        let mut guard_bytes = vec![0; output_bytes + 256];
        guarded.copy_to_host(&mut guard_bytes).unwrap();
        assert!(guard_bytes[..128]
            .iter()
            .chain(&guard_bytes[128 + output_bytes..])
            .all(|&x| x == 0xa5));
    }
}

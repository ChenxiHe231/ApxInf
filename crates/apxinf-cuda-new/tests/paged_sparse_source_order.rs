//! Source-oriented sparse attention bindings, independent single-V oracle,
//! sticky error flags, guards, capture stream errors, and retained ownership.
//! Arithmetic comparisons against the pinned library live in the model's
//! numerical qualification; these tests exercise the safe operator contract.
use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::ops::GraphWorkspace;
use apxinf_cuda_new::transfers::{
    copy_cpu_to_cuda_on_stream, matrix_rows, to_cpu, to_cuda_on_stream,
};
use apxinf_cuda_new::{
    capture, CudaContext, ExecutionSession, PagedSparseAttentionArgs, PreparedPagedSparseAttention,
    PreparedPhase,
};
type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
const CAP: usize = 1152;
const GUARD: usize = 8;
const CANARY: u16 = 0x4f12;
fn raw_tensor(shape: Vec<usize>, dt: DType, words: Vec<u16>) -> apxinf_core::Result<Tensor> {
    Tensor::from_raw(
        shape.into(),
        dt,
        Device::Cpu,
        words.into_iter().flat_map(u16::to_ne_bytes).collect(),
    )
}
fn zero(ctx: &CudaContext, shape: Vec<usize>, dt: DType) -> apxinf_core::Result<Tensor> {
    let n = shape.iter().product();
    to_cuda_on_stream(ctx, raw_tensor(shape, dt, vec![0; n])?)
}
fn bytes(t: &Tensor) -> AnyResult<Vec<u8>> {
    Ok(to_cpu(t)?
        .storage()
        .as_cpu()
        .ok_or("CPU bytes missing")?
        .to_vec())
}
fn integers(t: &Tensor) -> AnyResult<Vec<i32>> {
    Ok(to_cpu(t)?.as_i32()?.to_vec())
}
fn value(dt: DType, key: usize, kv: usize, pattern: usize) -> u16 {
    match (dt, (key + kv + pattern) % 2) {
        (DType::BF16, 0) => 0x4060,
        (DType::BF16, _) => 0x4090,
        (_, 0) => 0x4300,
        (_, _) => 0x4480,
    }
}
fn pool_cpu(dt: DType, pattern: usize) -> apxinf_core::Result<Tensor> {
    let one = if dt == DType::BF16 { 0x3f80 } else { 0x3c00 };
    let n = 2 * CAP * 2 * 256;
    let words = (0..n)
        .map(|i| {
            if i < CAP * 512 {
                one
            } else {
                value(dt, i / 512 % CAP, i / 256 % 2, pattern)
            }
        })
        .collect();
    raw_tensor(vec![2 * CAP / 128, 128, 2, 256], dt, words)
}
fn session() -> apxinf_core::Result<ExecutionSession> {
    Ok(ExecutionSession::new(GraphWorkspace::new(1024 * 1024, 0)?))
}
fn prepare(
    ctx: &CudaContext,
    args: PagedSparseAttentionArgs<'_>,
    scalar: bool,
) -> apxinf_core::Result<PreparedPagedSparseAttention> {
    if scalar {
        PreparedPagedSparseAttention::new_source_order_verifier(ctx, args)
    } else {
        PreparedPagedSparseAttention::new_source_order(ctx, args)
    }
}
#[test]
#[ignore = "requires exclusive CUDA; run through the board lock with one test thread"]
fn source_order_qsa_graph_retains_bindings_and_context() -> AnyResult<()> {
    let ctx = CudaContext::new_with_autotune(0, false).map_err(apxinf_core::Error::Cuda)?;
    let other = CudaContext::new_with_autotune(0, false).map_err(apxinf_core::Error::Cuda)?;
    let mut cases = 0usize;
    let mut rejects = 0usize;
    let mut retained = None;
    for dt in [DType::BF16, DType::F16] {
        for scalar in [false, true] {
            for rows in [1usize, 2, 4, 8, 38, 128] {
                if scalar && rows > 8 {
                    continue;
                }
                let q = zero(&ctx, vec![rows, 16, 256], dt)?;
                let pool = to_cuda_on_stream(&ctx, pool_cpu(dt, 0)?)?;
                let page_values = (0..(2 * CAP / 128) as i32).collect::<Vec<_>>();
                let pages =
                    to_cuda_on_stream(&ctx, Tensor::from_i32(vec![2, CAP / 128], &page_values)?)?;
                let mut selected = vec![-1; rows * 2051];
                for t in 0..rows {
                    selected[t * 2051] = t as i32;
                }
                let ids = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![rows, 2051], &selected)?)?;
                let pos = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[0])?)?;
                let flags = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[0])?)?;
                let n = rows * 4096;
                let output_base = to_cuda_on_stream(
                    &ctx,
                    raw_tensor(vec![n + GUARD * 2, 1], dt, vec![CANARY; n + GUARD * 2])?,
                )?;
                let out =
                    matrix_rows(&ctx, &output_base, GUARD, n)?.reshape(vec![rows, 16, 256])?;
                let args = || PagedSparseAttentionArgs {
                    query: &q,
                    pool: &pool,
                    pages: &pages,
                    indices: &ids,
                    position: &pos,
                    output: &out,
                    error_flags: &flags,
                    capacity: CAP,
                    row_offset: 0,
                    scale: 1. / 16.,
                };
                let initial = bytes(&output_base)?;
                let mut bad = args();
                bad.output = &q;
                if prepare(&ctx, bad, scalar).is_ok() {
                    return Err("Accepted query/output alias".into());
                }
                rejects += 1;
                let mut bad = args();
                bad.error_flags = &pos;
                if prepare(&ctx, bad, scalar).is_ok() {
                    return Err("Accepted position/flag alias".into());
                }
                rejects += 1;
                let mut bad = args();
                bad.row_offset = 1;
                if prepare(&ctx, bad, scalar).is_ok() {
                    return Err("Accepted unsupported row offset".into());
                }
                rejects += 1;
                // Bindings are device-scoped; preparing on another stream is supported.
                // Prior reads above synchronize initial data. Enqueue capture targets remain checked.
                let same_device_peer = prepare(&other, args(), scalar)?;
                drop(same_device_peer);
                if bytes(&output_base)? != initial || integers(&flags)? != [0] {
                    return Err("Rejected prepare modified outputs".into());
                }
                let operation = prepare(&ctx, args(), scalar)?;
                let peer = prepare(&ctx, args(), scalar)?;
                drop(peer);
                let eager = PreparedPhase::prepare_eager(&ctx, session()?, || operation.enqueue())?;
                let graph =
                    PreparedPhase::prepare_and_capture(&ctx, session()?, || operation.enqueue())?;
                // QSA capture callers propagate enqueue errors; the model uses this contract.
                if capture(&other, || operation.enqueue()).is_ok() {
                    return Err("Mismatched-stream capture succeeded".into());
                }
                rejects += 1;
                let positions = [
                    0,
                    1,
                    127,
                    128,
                    1062,
                    1076,
                    1077,
                    (CAP - rows) as i32,
                    -1,
                    (CAP - rows + 1) as i32,
                    (CAP - rows) as i32,
                ];
                let mut last = None;
                let mut valid_first = None;
                let mut changed = false;
                for (pattern, p) in positions.into_iter().enumerate() {
                    let valid =
                        p >= 0 && (p as usize).checked_add(rows).is_some_and(|end| end <= CAP);
                    let initial_flag = if pattern == 10 { 2 } else { 0 };
                    let mut selected = vec![-1; rows * 2051];
                    for t in 0..rows {
                        selected[t * 2051] = if valid { p + t as i32 } else { 0 };
                    }
                    copy_cpu_to_cuda_on_stream(
                        &ctx,
                        Tensor::from_i32(vec![rows, 2051], &selected)?,
                        &ids,
                    )?;
                    copy_cpu_to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[p])?, &pos)?;
                    copy_cpu_to_cuda_on_stream(
                        &ctx,
                        Tensor::from_i32(vec![1], &[initial_flag])?,
                        &flags,
                    )?;
                    copy_cpu_to_cuda_on_stream(&ctx, pool_cpu(dt, pattern)?, &pool)?;
                    let before = (
                        bytes(&q)?,
                        bytes(&pool)?,
                        bytes(&ids)?,
                        bytes(&pages)?,
                        bytes(&pos)?,
                    );
                    eager.run(|| operation.enqueue())?;
                    eager.synchronize()?;
                    let eager_bytes = bytes(&output_base)?;
                    let eager_flags = integers(&flags)?;
                    copy_cpu_to_cuda_on_stream(
                        &ctx,
                        Tensor::from_i32(vec![1], &[initial_flag])?,
                        &flags,
                    )?;
                    graph.replay()?;
                    graph.synchronize()?;
                    let mut expected = vec![CANARY; n + GUARD * 2];
                    expected[GUARD..GUARD + n].fill(0);
                    if valid {
                        for t in 0..rows {
                            for h in 0..16 {
                                let word = value(dt, p as usize + t, h / 8, pattern);
                                expected
                                    [GUARD + (t * 16 + h) * 256..GUARD + (t * 16 + h + 1) * 256]
                                    .fill(word);
                            }
                        }
                    }
                    let expected: Vec<u8> =
                        expected.into_iter().flat_map(u16::to_ne_bytes).collect();
                    let actual = bytes(&output_base)?;
                    let expected_flags = vec![initial_flag | if valid { 0 } else { 2 }];
                    if actual != eager_bytes
                        || actual != expected
                        || integers(&flags)? != eager_flags
                        || eager_flags != expected_flags
                    {
                        return Err(format!(
                            "Source QSA mismatch {dt:?} scalar{scalar} rows{rows} position{p}"
                        )
                        .into());
                    }
                    if before
                        != (
                            bytes(&q)?,
                            bytes(&pool)?,
                            bytes(&ids)?,
                            bytes(&pages)?,
                            bytes(&pos)?,
                        )
                    {
                        return Err("Readonly source bindings changed".into());
                    }
                    if valid {
                        if let Some(ref first) = valid_first {
                            changed |= first != &actual;
                        } else {
                            valid_first = Some(actual.clone());
                        }
                    }
                    cases += 1;
                    last = Some((actual, expected_flags));
                }
                if !changed {
                    return Err("Updated pool did not reach output".into());
                }
                drop(eager);
                drop(operation);
                drop(q);
                drop(pool);
                drop(pages);
                drop(ids);
                drop(pos);
                drop(out);
                let churn = to_cuda_on_stream(&ctx, pool_cpu(dt, 77)?)?;
                let expected = last.ok_or("No tested positions")?;
                graph.replay()?;
                graph.synchronize()?;
                if (bytes(&output_base)?, integers(&flags)?) != expected {
                    return Err("Dropped operands invalidated source QSA graph".into());
                }
                drop(churn);
                if dt == DType::F16 && scalar && rows == 8 {
                    retained = Some((graph, output_base, flags, expected));
                }
            }
        }
    }
    // The new verifier accepts only one through eight rows.
    for rows in [9usize, 129] {
        let dt = DType::BF16;
        let q = zero(&ctx, vec![rows, 16, 256], dt)?;
        let pool = to_cuda_on_stream(&ctx, pool_cpu(dt, 0)?)?;
        let pages = to_cuda_on_stream(
            &ctx,
            Tensor::from_i32(
                vec![2, CAP / 128],
                &(0..(CAP / 64) as i32).collect::<Vec<_>>(),
            )?,
        )?;
        let ids = to_cuda_on_stream(
            &ctx,
            Tensor::from_i32(vec![rows, 2051], &vec![-1; rows * 2051])?,
        )?;
        let pos = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[0])?)?;
        let flags = to_cuda_on_stream(&ctx, Tensor::from_i32(vec![1], &[0])?)?;
        let out = zero(&ctx, vec![rows, 16, 256], dt)?;
        let args = || PagedSparseAttentionArgs {
            query: &q,
            pool: &pool,
            pages: &pages,
            indices: &ids,
            position: &pos,
            output: &out,
            error_flags: &flags,
            capacity: CAP,
            row_offset: 0,
            scale: 1. / 16.,
        };
        if prepare(&ctx, args(), true).is_ok() {
            return Err("Accepted oversized scalar verifier".into());
        }
        rejects += 1;
        if rows == 129 {
            if prepare(&ctx, args(), false).is_ok() {
                return Err("Accepted oversized complete query".into());
            }
            rejects += 1;
        }
    }
    drop(other);
    drop(ctx);
    let (graph, output, flags, expected) = retained.ok_or("No retained source graph")?;
    graph.replay()?;
    graph.synchronize()?;
    if (bytes(&output)?, integers(&flags)?) != expected {
        return Err("Dropping original context invalidated source graph".into());
    }
    drop(graph);
    assert_eq!(cases, 220);
    assert_eq!(rejects, 83);
    Ok(())
}

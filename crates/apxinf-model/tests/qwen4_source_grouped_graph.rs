//! Real NVFP4 routed experts through the safe prepared grouped interface.
//! Ordinary eager is the precision-matched reference; checkpoint packing and
//! source QDQ mathematics have separate numerical qualifications. This test
//! checks changed IO and complete owner/context lifetime through Graph replay.
#![cfg(feature = "cuda")]

use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::ops::{GraphWorkspace, RoutedMoeConfig};
use apxinf_cuda_new::transfers::{
    copy_cpu_to_cuda_on_stream, to_cpu, to_cuda_on_stream, zero_cuda,
};
use apxinf_cuda_new::{
    CudaContext, ExecutionSession, PreparedPhase, PreparedRoutedMoe, PreparedRoutedMoeArgs,
    PreparedSourceGroupedMoeGraph, SourceExactMoeWorkspace,
};
use apxinf_model::cuda_qwen4::{
    config::Qwen4Config, loader::CheckpointReader, nvfp4_weights::Nvfp4Experts,
};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

fn input(rows: usize, dt: DType, pattern: usize) -> apxinf_core::Result<Tensor> {
    let codes = if dt == DType::F16 {
        [0x3c00u16, 0x3800, 0xbc00, 0]
    } else {
        [0x3f80u16, 0x3f00, 0xbf80, 0]
    };
    let bytes = (0..rows * 2048)
        .flat_map(|i| codes[(i + pattern) % 4].to_le_bytes())
        .collect();
    Tensor::from_raw(vec![rows, 2048].into(), dt, Device::Cpu, bytes)
}
fn routes(rows: usize, pattern: usize) -> apxinf_core::Result<Tensor> {
    let bytes = (0..rows * 8)
        .flat_map(|i| {
            let value = if pattern == 0 {
                7 - i % 8
            } else {
                (i * 19 + pattern * 23) % 256
            };
            (value as i32).to_le_bytes()
        })
        .collect();
    Tensor::from_raw(vec![rows, 8].into(), DType::I32, Device::Cpu, bytes)
}
fn observed(t: &Tensor) -> AnyResult<Vec<u32>> {
    let values = to_cpu(t)?.to_f32_vec()?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite typed Graph component output".into());
    }
    Ok(values.into_iter().map(f32::to_bits).collect())
}
fn check_flags(flags: &Tensor) -> AnyResult<()> {
    if to_cpu(flags)?.as_i32()? != [0] {
        return Err("Typed Graph component published an error flag".into());
    }
    Ok(())
}
fn session() -> apxinf_core::Result<ExecutionSession> {
    Ok(ExecutionSession::new(GraphWorkspace::new(
        4 * 1024 * 1024,
        0,
    )?))
}

#[test]
#[ignore = "requires SM110, the pinned NVFP4 checkpoint, and an exclusive GPU lease"]
fn source_grouped_real_experts_graph_retains_owners_and_context() -> AnyResult<()> {
    let checkpoint_path = std::env::var("APXINF_QWEN4_CHECKPOINT")
        .map_err(|_| "set APXINF_QWEN4_CHECKPOINT to the pinned NVFP4 snapshot")?;
    let checkpoint = Path::new(&checkpoint_path);
    if checkpoint.file_name().and_then(|p| p.to_str())
        != Some("b5e5f103d0413640b83981af5b9cb932fd0e6d53")
    {
        return Err("Unbound checkpoint revision".into());
    }
    let receipt = fs::read(checkpoint.join(".apxinf-snapshot.json"))?;
    if serde_json::from_slice::<serde_json::Value>(&receipt)?["complete"] != true
        || format!("{:x}", Sha256::digest(&receipt))
            != "d77388b432b3e4b0b30ea986abf4695368a8ba704ac23a817f6cc6edf99ef37c"
    {
        return Err("Incomplete checkpoint".into());
    }
    let config = Qwen4Config::from_json_file(&checkpoint.join("config.json"))?;
    let ctx = CudaContext::new_with_autotune(0, false).map_err(apxinf_core::Error::Cuda)?;
    let mut reader = CheckpointReader::open(&config, checkpoint)?;
    // Load one existing expert layer; PLE, target layers and draft are not loaded.
    let mut experts = Some(Nvfp4Experts::load(&ctx, &config, &mut reader, 0, false)?);
    let expert_bytes = reader.payload_bytes_copied();
    drop(reader);
    let mut cases = 0usize;
    let mut final_retained = None;
    for dt in [DType::BF16, DType::F16] {
        for rows in [1usize,2,3,4,5,16,31,32,63,64,127,128] {
            let x = to_cuda_on_stream(&ctx, input(rows, dt, 0)?)?;
            let ids = to_cuda_on_stream(&ctx, routes(rows, 0)?)?;
            let weights = to_cuda_on_stream(
                &ctx,
                Tensor::from_f32(vec![rows, 8], &vec![0.125; rows * 8])?,
            )?;
            let output = ctx.allocate_output(vec![rows, 2048].into(), dt)?;
            let flags = ctx.allocate_output(vec![1].into(), DType::I32)?;
            zero_cuda(&ctx, &flags)?;
            let workspace = SourceExactMoeWorkspace::new(&ctx)?;
            let arguments = || PreparedRoutedMoeArgs {
                config: RoutedMoeConfig::new(256, 8),
                intermediate: 512,
                input: &x,
                expert_ids: &ids,
                expert_weights: &weights,
                weights: experts.as_ref().unwrap().weights(),
                output: &output,
            };
            let ordinary = PreparedRoutedMoe::new_source_exact(&ctx, arguments(), &workspace)?;
            let graph_op = PreparedSourceGroupedMoeGraph::new(&ctx, arguments(), &workspace, &flags)?;
            let ordinary_phase =
                PreparedPhase::prepare_eager(&ctx, session()?, || ordinary.enqueue(&ctx))?;
            let captured =
                PreparedPhase::prepare_and_capture(&ctx, session()?, || graph_op.enqueue(&ctx))?;
            let mut expected = Vec::new();
            for pattern in 0..3 {
                copy_cpu_to_cuda_on_stream(&ctx, input(rows, dt, pattern)?, &x)?;
                copy_cpu_to_cuda_on_stream(&ctx, routes(rows, pattern)?, &ids)?;
                ordinary_phase.run(|| ordinary.enqueue(&ctx))?;
                ordinary_phase.synchronize()?;
                expected = observed(&output)?;
                captured.replay()?;
                captured.synchronize()?;
                check_flags(&flags)?;
                if observed(&output)? != expected {
                    return Err("Typed Graph replay changed source-exact output".into());
                }
                cases += 1;
            }
            drop(ordinary_phase);
            drop(ordinary);
            drop(graph_op);
            drop(workspace);
            drop(x);
            drop(ids);
            drop(weights);
            if dt == DType::F16 && rows == 128 {
                drop(experts.take());
                final_retained = Some((captured, output, flags, expected));
            } else {
                // Allocation churn after dropping caller-owned operation/IO
                // must not invalidate the captured execution's storage leases.
                let churn=ctx.allocate_output(vec![4096,4096].into(),DType::F32)?;
                zero_cuda(&ctx,&churn)?;
                captured.replay()?;
                captured.synchronize()?;
                if observed(&output)? != expected {
                    return Err("Dropping fixed operands invalidated replay".into());
                }
            }
        }
    }
    drop(ctx);
    let (captured, output, flags, expected) =
        final_retained.ok_or("Missing final retained Graph")?;
    // First replay without creating another context. Retained resources must
    // outlive the caller's original context object independently of churn.
    captured.replay()?;
    captured.synchronize()?;
    check_flags(&flags)?;
    if observed(&output)? != expected {
        return Err("Dropping original context or weights invalidated replay".into());
    }
    let churn_ctx = CudaContext::new_with_autotune(0, false).map_err(apxinf_core::Error::Cuda)?;
    let churn = churn_ctx.allocate_output(vec![4096, 4096].into(), DType::F32)?;
    zero_cuda(&churn_ctx, &churn)?;
    captured.replay()?;
    captured.synchronize()?;
    check_flags(&flags)?;
    if observed(&output)? != expected {
        return Err("Allocation churn invalidated retained Graph bindings".into());
    }
    drop(captured);
    assert_eq!(cases, 72, "full two-profile shape/input population must run");
    assert_eq!(expert_bytes, 452_990_976, "load the real layer0 expert payload only");
    Ok(())
}

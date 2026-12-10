//! Load-once operator recipe preparation for an explicit Qwen3.5 shape plan.
//! This is not a performance benchmark or a claim of unobserved shape coverage.
use std::{path::Path, sync::Arc};

use apxinf_core::{Backend, Device};
use apxinf_cpu::CpuBackend;
use apxinf_model::qwen35moe::{
    Qwen35ExecutionOptions, Qwen35KvCacheDType, Qwen35Moe, Qwen35MoeActivation, Qwen35MoeConfig,
};
use apxinf_model::{GenerationOptions, LlmTrait, SamplingMode};
use serde::Deserialize;
use serde_json::json;

#[path = "support/qwen35_benchmark.rs"]
mod benchmark;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    kv_capacity: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    id: String,
    prefix_tokens: usize,
    input_tokens: usize,
    output_tokens: usize,
    #[serde(default)]
    scalar: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let checkpoint = args.get(1).filter(|a| !a.starts_with("--")).ok_or(
        "usage: qwen35_recipe_prepare CHECKPOINT --plan JSON --tuning-dir ABSOLUTE_PATH [--autotune] [--allow-range]",
    )?;
    let precision = |name: &str, default: &str| -> Result<String, Box<dyn std::error::Error>> {
        args.iter()
            .position(|v| v == name)
            .map(|i| {
                args.get(i + 1)
                    .cloned()
                    .ok_or_else(|| format!("{name} needs a value").into())
            })
            .unwrap_or_else(|| Ok(default.to_owned()))
    };
    let activation_storage = precision("--qwen35-activation-storage", "bf16")?.parse()?;
    let target_kv = precision("--qwen35-kv-cache", "fp8_dynamic")?.parse()?;
    let draft_kv = precision("--qwen35-draft-kv-cache", "fp8")?.parse()?;
    let plan_path = benchmark::optional_path(&args, "--plan")?.ok_or("--plan is required")?;
    let tuning = benchmark::optional_path(&args, "--tuning-dir")?;
    let autotune = args.iter().any(|a| a == "--autotune");
    let allow_range = args.iter().any(|a| a == "--allow-range");
    if autotune && allow_range {
        return Err("--allow-range is a separate non-autotune validation pass".into());
    }
    benchmark::validate_tuning_path(&tuning, autotune)?;
    let plan: Plan = serde_json::from_slice(&std::fs::read(&plan_path)?)?;
    if plan.cases.is_empty() {
        return Err("shape plan must contain cases".into());
    }
    let mut ids = std::collections::BTreeSet::new();
    for case in &plan.cases {
        let required = case
            .prefix_tokens
            .checked_add(case.input_tokens)
            .and_then(|v| v.checked_add(case.output_tokens))
            .and_then(|v| v.checked_add(3))
            .ok_or("shape plan capacity overflow")?;
        if case.id.is_empty()
            || !ids.insert(case.id.clone())
            || case.input_tokens == 0
            || case.output_tokens == 0
            || required > plan.kv_capacity
        {
            return Err(format!("invalid or duplicate shape plan case {}", case.id).into());
        }
    }
    // Pin once before creating contexts; tuning and restore use new processes.
    std::env::set_var(
        "APXINF_REQUIRE_RECIPES",
        if autotune || allow_range { "0" } else { "1" },
    );
    std::env::set_var("APXINF_GEMM_REPORT", "1");
    std::env::set_var("APXINF_ATTENTION_REPORT", "1");
    benchmark::pin_fa2_packed_gqa()?;
    let config = Qwen35MoeConfig::from_json_file(&Path::new(checkpoint).join("config.json"))?;
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let mut model = Qwen35Moe::from_checkpoint_path_with_runtime_options(
        config,
        Path::new(checkpoint),
        Device::Cuda(0),
        backend,
        plan.kv_capacity,
        Qwen35ExecutionOptions {
            activation_storage,
            moe_activation: Qwen35MoeActivation::Nvfp4,
            kv_cache: target_kv,
            draft_kv_cache: draft_kv,
        },
        autotune,
        tuning.clone(),
        None,
    )?;
    model.set_context_reuse(false)?;
    println!(
        "{}",
        json!({"schema":"apxinf.qwen35.recipe_prepare.config.v1",
        "performance_result":false,"autotune":autotune,"allow_range":allow_range,
        "kv_capacity":plan.kv_capacity,"tuning_dir":tuning,"cases":plan.cases.len(),
        "precision":{"activation_storage":format!("{:?}",activation_storage),"moe":"nvfp4","target_kv":target_kv.as_str(),"draft_kv":draft_kv.as_str()},
        "scope":"explicit synthetic shapes; live context-reuse paths require separate replay"})
    );
    for case in plan.cases {
        let prompt = benchmark::exact_tokens(case.prefix_tokens + case.input_tokens);
        let (prefix, chunk) = prompt.split_at(case.prefix_tokens);
        let options = GenerationOptions {
            speculative_decoding: Some(!case.scalar),
            sampling_mode: Some(SamplingMode::Greedy),
            ..GenerationOptions::greedy(case.output_tokens, None)
        };
        if case.scalar {
            model.benchmark_prepare_scalar_prefix(prefix)?;
        } else {
            model.benchmark_prepare_mtp_prefix(prefix, &options)?;
        }
        let first = if case.scalar {
            model.benchmark_scalar_prefill_chunk(chunk)?
        } else {
            model.benchmark_mtp_prefill_chunk(chunk, &options)?
        };
        if model.benchmark_context_position() != prompt.len() {
            return Err(format!("case {} committed the wrong context length", case.id).into());
        }
        let output = if case.output_tokens == 1 {
            vec![first]
        } else if case.scalar {
            model.benchmark_scalar_decode(first, case.output_tokens)?
        } else {
            model.benchmark_mtp_decode(first, case.output_tokens)?
        };
        if output.len() != case.output_tokens
            || output.iter().any(|&t| t >= benchmark::VOCAB_SIZE as u32)
        {
            return Err(format!("case {} produced invalid output tokens", case.id).into());
        }
        println!(
            "{}",
            json!({"schema":"apxinf.qwen35.recipe_prepare.case.v1",
            "id":case.id,"prefix_tokens":case.prefix_tokens,"input_tokens":case.input_tokens,
            "output_tokens":case.output_tokens,"scalar":case.scalar,
            "output_digest":format!("{:016x}",benchmark::token_digest(&output)),
            "performance_result":false,"autotune":autotune})
        );
    }
    Ok(())
}

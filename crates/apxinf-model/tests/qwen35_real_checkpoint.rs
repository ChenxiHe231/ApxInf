#![cfg(feature = "qwen35-cuda")]

use std::path::{Path, PathBuf};

use apxinf_core::Device;
use apxinf_model::qwen35moe::{Qwen35KvCacheDType, Qwen35MoeActivation};
use apxinf_model::{
    AutoModel, GenerationOptions, LlmInput, LoadOptions, SamplingMode, SpeculativeGenerationStats,
};

const DEFAULT_OUTPUT_TOKENS: usize = 32;
const OUTPUT_TOKENS_ENV: &str = "APXINF_QWEN35_PARITY_TOKENS";
const PROMPT_TOKENS_ENV: &str = "APXINF_QWEN35_PARITY_PROMPT_TOKENS";
const DIAGNOSTICS_ENV: &str = "APXINF_QWEN35_PARITY_DIAGNOSTICS";
const TUNING_DIR_ENV: &str = "APXINF_QWEN35_PARITY_TUNING_DIR";
const FIXED_DEPTH_ENV: &str = "APXINF_QWEN35_MTP_FIXED_DEPTH";
const MAX_DRAFT_DEPTH: usize = 3;

fn tuning_dir() -> PathBuf {
    let path = std::env::var_os(TUNING_DIR_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {TUNING_DIR_ENV} to the absolute pre-tuned recipe directory"));
    assert!(path.is_absolute(), "{TUNING_DIR_ENV} must be absolute");
    assert!(
        std::fs::read_dir(&path)
            .unwrap_or_else(|error| panic!("read {TUNING_DIR_ENV}: {error}"))
            .filter_map(Result::ok)
            .any(|entry| {
                entry.path().is_file()
                    && entry.path().extension().is_some_and(|ext| ext == "recipe")
            }),
        "{TUNING_DIR_ENV} requires existing .recipe files; autotune separately first"
    );
    path
}

fn fixed_depth() -> usize {
    let depth = std::env::var(FIXED_DEPTH_ENV)
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("{FIXED_DEPTH_ENV} must be an integer within 1..=3"))
        })
        .unwrap_or(MAX_DRAFT_DEPTH);
    assert!(
        (1..=MAX_DRAFT_DEPTH).contains(&depth),
        "{FIXED_DEPTH_ENV} must be within 1..=3"
    );
    // Run real-checkpoint tests with --test-threads=1 to keep process-global
    // controls and the device's model allocations isolated.
    std::env::set_var(FIXED_DEPTH_ENV, depth.to_string());
    std::env::set_var("APXINF_REQUIRE_RECIPES", "1");
    depth
}

fn checkpoint() -> PathBuf {
    std::env::var_os("APXINF_QWEN35_CHECKPOINT")
        .map(PathBuf::from)
        .expect("set APXINF_QWEN35_CHECKPOINT to Qwen3.5-35B-A3B-NVFP4")
}

fn cuda_device() -> usize {
    std::env::var("APXINF_CUDA_DEVICE")
        .ok()
        .map(|value| {
            value
                .parse()
                .expect("APXINF_CUDA_DEVICE must be an integer")
        })
        .unwrap_or(0)
}

fn prompt() -> Vec<u32> {
    // Token IDs stay below the exact checkpoint vocabulary (248,320) and do
    // not depend on a tokenizer implementation. A non-trivial prompt also
    // exercises shifted MTP teacher forcing.
    let base = vec![
        151_644, 8948, 198, 9707, 16_357, 220, 19_687, 25, 198, 151_645, 198, 151_644, 77091, 198,
        35_064, 16_933,
    ];
    let Some(target) = std::env::var(PROMPT_TOKENS_ENV).ok().map(|value| {
        value
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("{PROMPT_TOKENS_ENV} must be a positive integer"))
    }) else {
        return base;
    };
    assert!(target > 0, "{PROMPT_TOKENS_ENV} must be positive");
    // Repeat the pattern to the requested length. Length selects the prefill
    // path: a multiple of the GDN scan chunk takes the chunked kernel, anything
    // else takes the exact per-token recurrence, so this is how the two are
    // compared against the same MTP protocol.
    base.into_iter().cycle().take(target).collect()
}

fn output_tokens() -> usize {
    let output_tokens = std::env::var(OUTPUT_TOKENS_ENV)
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("{OUTPUT_TOKENS_ENV} must be a positive integer"))
        })
        .unwrap_or(DEFAULT_OUTPUT_TOKENS);
    assert!(
        output_tokens >= 2,
        "{OUTPUT_TOKENS_ENV} must be at least 2 to exercise one speculative round"
    );
    output_tokens
}

fn mtp_options(output_tokens: usize) -> GenerationOptions {
    GenerationOptions::greedy(output_tokens, None)
}

fn forced_scalar_options(output_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        speculative_decoding: Some(false),
        sampling_mode: Some(SamplingMode::Greedy),
        ..GenerationOptions::greedy(output_tokens, None)
    }
}

#[test]
#[ignore = "requires CUDA checkpoint and separately prepared 9K prefix/append recipes"]
fn short_reused_suffixes_do_not_rewind_the_prompt_checkpoint() -> Result<(), Box<dyn std::error::Error>> {
    fixed_depth();
    let prompt = vec![1000; 9_000];
    let options = LoadOptions {
        text_kv_capacity: Some(prompt.len() + 16),
        qwen35_moe_activation: Some(Qwen35MoeActivation::Nvfp4),
        qwen35_kv_cache: Some(Qwen35KvCacheDType::Bf16),
        tuning_path: Some(tuning_dir()),
        autotune: false,
        ..LoadOptions::default()
    };
    let mut model = AutoModel::load_model(Device::Cuda(cuda_device()), checkpoint(), &options)?;
    let mut generation = mtp_options(8);
    generation.speculative_decoding = Some(true);
    for suffix in [1, 63, 64, 65] {
        let prefix = prompt.len() - suffix;
        model.set_context_reuse(false)?;
        model.set_context_reuse(true)?;
        let first = model.generate_streaming_with_options(
            LlmInput::text_with_reusable_prefix(&prompt, prefix), &generation, |_| {},
        )?;
        let replay = model.generate_streaming_with_options(
            LlmInput::text_with_reusable_prefix(&prompt, prefix), &generation, |_| {},
        )?;
        assert_eq!(replay.token_ids(), first.token_ids(), "suffix={suffix}");
        assert!(replay.profile.reused_input_tokens() >= prefix, "suffix={suffix}");
        assert_eq!(replay.profile.input_tokens(), prompt.len());
    }
    Ok(())
}

fn print_stats(stats: &SpeculativeGenerationStats) {
    eprintln!(
        "Qwen3.5 MTP diagnostics: {}",
        serde_json::to_string(stats).expect("serialize MTP diagnostics")
    );
}

fn write_diagnostics(
    path: &Path,
    checkpoint: &Path,
    output_tokens: usize,
    stats: &SpeculativeGenerationStats,
    mtp_token_ids: &[u32],
    scalar_token_ids: &[u32],
    options: &LoadOptions,
    fixed_depth: usize,
    prompt_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let diagnostics = serde_json::json!({
        "schema": "apxinf.qwen35.real_checkpoint_parity.v1",
        "checkpoint": checkpoint,
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "execution": {
            "target_kv_dtype": "bf16",
            "moe_activation": "nvfp4",
            "tuning_dir": options.tuning_path,
            "autotune": false,
            "strict_recipe_required": true,
            "context_reuse": false,
            "fixed_depth": fixed_depth,
            "max_draft_depth": MAX_DRAFT_DEPTH,
            "text_kv_capacity": options.text_kv_capacity,
            "draft_kv_dtype": "fp8",
            "draft_kv_scale": 1.0,
        },
        "token_ids_equal": mtp_token_ids == scalar_token_ids,
        "mtp_token_ids": mtp_token_ids,
        "scalar_token_ids": scalar_token_ids,
        "acceptance_rounds": {
            "zero": stats.zero_accept_rounds,
            "partial": stats.partial_accept_rounds,
            "full": stats.full_accept_rounds,
            "total": stats.rounds,
        },
        "rollback": {
            "target_verified_rows": stats.target_verified_rows,
            "target_committed_rows": stats.target_committed_rows,
            "target_rolled_back_rows": stats.target_rolled_back_rows,
        },
        "speculation": stats,
    });
    std::fs::write(path, serde_json::to_vec_pretty(&diagnostics)?)?;
    eprintln!("saved Qwen3.5 parity diagnostics to {}", path.display());
    Ok(())
}

/// Real-checkpoint token parity gate. This is ignored because it loads the
/// complete 35B NVFP4 checkpoint and requires a CUDA device with enough
/// visible memory. Weights are loaded once; each request computes its full
/// prompt with context reuse disabled. Pre-tune recipes separately first.
#[test]
#[ignore = "requires Qwen3.5-35B-A3B-NVFP4 and a large-memory CUDA device"]
fn neutral_mtp_matches_forced_scalar_greedy() -> Result<(), Box<dyn std::error::Error>> {
    let prompt = prompt();
    let output_tokens = output_tokens();
    let fixed_depth = fixed_depth();
    let capacity = prompt
        .len()
        .checked_add(output_tokens)
        .and_then(|value| value.checked_add(MAX_DRAFT_DEPTH))
        .expect("parity KV capacity overflow");
    let options = LoadOptions {
        text_kv_capacity: Some(capacity),
        qwen35_moe_activation: Some(Qwen35MoeActivation::Nvfp4),
        qwen35_kv_cache: Some(Qwen35KvCacheDType::Bf16),
        tuning_path: Some(tuning_dir()),
        autotune: false,
        ..LoadOptions::default()
    };
    let checkpoint = checkpoint();
    let mut model =
        AutoModel::load_model(Device::Cuda(cuda_device()), checkpoint.clone(), &options)?;
    model.set_context_reuse(false)?;
    eprintln!(
        "Qwen3.5 parity execution: target KV=BF16, draft KV=FP8/scale1, MoE=NVFP4, \
depth={fixed_depth}, capacity={capacity}, context_reuse=false, autotune=false, strict recipes={:?}",
        options.tuning_path
    );

    let mtp = model.generate_streaming_with_options(
        LlmInput::text(&prompt),
        &mtp_options(output_tokens),
        |_token| {},
    )?;
    eprintln!("Qwen3.5 MTP profile:\n{}", mtp.profile.summary());
    assert_eq!(
        mtp.profile.input_tokens(),
        prompt.len(),
        "MTP must compute the complete prompt"
    );
    assert_eq!(
        mtp.profile.reused_input_tokens(),
        0,
        "MTP parity must not reuse a prefix"
    );
    let stats = model
        .speculative_generation_stats()?
        .expect("neutral greedy request must expose real MTP counters");
    print_stats(&stats);
    assert!(
        stats.rounds > 0,
        "MTP request did not execute a draft round"
    );
    assert!(stats.proposed_tokens > 0, "MTP request proposed no tokens");
    assert!(
        stats
            .proposed_by_depth
            .iter()
            .skip(fixed_depth)
            .all(|count| *count == 0),
        "MTP proposed beyond the requested fixed depth"
    );
    assert_eq!(
        stats.zero_accept_rounds + stats.partial_accept_rounds + stats.full_accept_rounds,
        stats.rounds,
        "zero/partial/full acceptance diagnostics must partition all rounds"
    );
    assert!(
        stats.target_rolled_back_rows > 0,
        "the output budget must force a truncated or rejected verification window"
    );

    let scalar = model.generate_streaming_with_options(
        LlmInput::text(&prompt),
        &forced_scalar_options(output_tokens),
        |_token| {},
    )?;
    eprintln!("Qwen3.5 scalar profile:\n{}", scalar.profile.summary());
    assert_eq!(
        scalar.profile.input_tokens(),
        prompt.len(),
        "scalar must compute the complete prompt"
    );
    assert_eq!(
        scalar.profile.reused_input_tokens(),
        0,
        "scalar parity must not reuse a prefix"
    );
    assert!(
        model.speculative_generation_stats()?.is_none(),
        "forced-scalar request unexpectedly used MTP"
    );

    let mtp_token_ids = mtp.token_ids();
    let scalar_token_ids = scalar.token_ids();
    if let Some(path) = std::env::var_os(DIAGNOSTICS_ENV) {
        write_diagnostics(
            Path::new(&path),
            &checkpoint,
            output_tokens,
            &stats,
            &mtp_token_ids,
            &scalar_token_ids,
            &options,
            fixed_depth,
            prompt.len(),
        )?;
    }
    assert_eq!(mtp.tokens.len(), output_tokens);
    assert_eq!(scalar.tokens.len(), output_tokens);
    // Report where the two sequences part company. Speculative decoding is
    // exact, so any divergence is a bug, and its position says which round of
    // the accept/rollback protocol produced it.
    if mtp_token_ids != scalar_token_ids {
        let first = mtp_token_ids
            .iter()
            .zip(scalar_token_ids.iter())
            .position(|(a, b)| a != b)
            .expect("sequences differ but no differing position found");
        let window = first.saturating_sub(3)..(first + 4).min(mtp_token_ids.len());
        let mtp_window = &mtp_token_ids[window.clone()];
        let scalar_window = &scalar_token_ids[window.clone()];
        panic!(
            "MTP diverged from forced-scalar greedy at output index {first} of {output_tokens} \
(prompt {} tokens, prompt % 64 = {}).\n  window {window:?}\n  mtp    = {mtp_window:?}\n  \
scalar = {scalar_window:?}\n  rounds={} zero={} partial={} full={} proposed={} committed={} \
rolled_back_rows={}",
            prompt.len(),
            prompt.len() % 64,
            stats.rounds,
            stats.zero_accept_rounds,
            stats.partial_accept_rounds,
            stats.full_accept_rounds,
            stats.proposed_tokens,
            stats.committed_accepted_tokens,
            stats.target_rolled_back_rows,
        );
    }
    Ok(())
}

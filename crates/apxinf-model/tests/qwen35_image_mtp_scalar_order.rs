#![cfg(feature = "qwen35-cuda")]
//! Public-entry regression for the single-image MTP shared-gate rounding bug.
use apxinf_core::{Device, Tensor};
use apxinf_model::qwen35moe::{Qwen35KvCacheDType, Qwen35MoeActivation};
use apxinf_model::{
    AutoModel, GenerationConfigSource, GenerationOptions, ImageInput, LlmInput, LoadOptions,
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

type TestResult = Result<(), Box<dyn std::error::Error>>;
const BUDGET: usize = 1024;
const FIXTURE: &str = include_str!("fixtures/qwen35_image_mtp/single212.json");

fn fixture() -> Result<(Vec<u32>, Vec<[u32; 3]>, Tensor), Box<dyn std::error::Error>> {
    let data: serde_json::Value = serde_json::from_str(FIXTURE)?;
    let tokens: Vec<u32> = serde_json::from_value(data["tokens"].clone())?;
    let grids: Vec<[u32; 3]> = serde_json::from_value(data["grids"].clone())?;
    let shape: Vec<usize> = serde_json::from_value(data["shape"].clone())?;
    let palette: Vec<u32> = serde_json::from_value(data["palette_bits"].clone())?;
    let patches: Vec<Vec<[usize; 2]>> = serde_json::from_value(data["patch_runs"].clone())?;
    let ids: Vec<usize> = serde_json::from_value(data["patch_ids"].clone())?;
    assert_eq!(tokens.len(), 212);
    assert_eq!(shape, [256, 1536]);
    assert_eq!(grids, [[1, 16, 16]]);
    let mut values = Vec::with_capacity(shape.iter().product::<usize>());
    for id in ids {
        let start = values.len();
        for &[color, count] in &patches[id] {
            values.extend(std::iter::repeat(f32::from_bits(palette[color])).take(count));
        }
        assert_eq!(values.len() - start, 1536);
    }
    assert_eq!(values.len(), shape.iter().product::<usize>());
    assert!(values.iter().all(|v| v.is_finite()));
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        data["pixels_sha256"].as_str().unwrap()
    );
    Ok((tokens, grids, Tensor::from_f32(shape, &values)?))
}

fn run(prepare: bool) -> TestResult {
    let checkpoint = PathBuf::from(std::env::var("APXINF_QWEN35_CHECKPOINT")?);
    let recipes = PathBuf::from(std::env::var("APXINF_QWEN35_IMAGE_RECIPES")?);
    std::env::set_var("APXINF_REQUIRE_RECIPES", if prepare { "0" } else { "1" });
    std::env::set_var("APXINF_QWEN35_CUDA_GRAPHS", "1");
    std::env::set_var("APXINF_QWEN35_GRAPH_GDN", "full");
    std::env::set_var("APXINF_FA2_PACKED_GQA", "0");
    for name in [
        "APXINF_QWEN35_MTP_FIXED_DEPTH",
        "APXINF_QWEN35_DECODE_KERNEL",
        "APXINF_QWEN35_DECODE_SPLIT_TOKENS",
    ] {
        std::env::remove_var(name);
    }
    let (tokens, grids, pixels) = fixture()?;
    let before = pixels.to_f32_vec()?;
    let load = LoadOptions {
        model_name: Some("qwen3_5_moe".into()),
        text_kv_capacity: Some(tokens.len() + BUDGET + 16),
        qwen35_moe_activation: Some(Qwen35MoeActivation::Nvfp4),
        qwen35_kv_cache: Some(Qwen35KvCacheDType::Fp8Dynamic),
        tuning_path: Some(recipes),
        autotune: prepare,
        generation_config: GenerationConfigSource::from_cli_value("apxinf"),
        ..LoadOptions::default()
    };
    let mut model = AutoModel::load_model(Device::Cuda(0), &checkpoint, &load)?;
    let input = LlmInput::with_image(&tokens, ImageInput::new(&pixels, &grids));
    let mut options = GenerationOptions::greedy(BUDGET, None);
    options.eos_token_ids = Some(vec![248046, 248044]);
    let mut reference = None;
    for (label, mtp) in [("scalar", false), ("mtp-cold", true), ("mtp-reused", true)] {
        options.speculative_decoding = Some(mtp);
        // Match the checkpoint-aware prefill arithmetic of the frozen case
        // in both modes. Reset caches before each cold request.
        if label != "mtp-reused" {
            model.set_context_reuse(false)?;
        }
        model.set_context_reuse(true)?;
        let output = model.generate_streaming_with_options(input, &options, |_| {})?;
        let ids = output.token_ids();
        assert_eq!(
            ids.len(),
            BUDGET,
            "natural EOS must not shorten this regression input"
        );
        assert!(!ids.iter().any(|id| [248046, 248044].contains(id)));
        if !prepare {
            if let Some(expected) = &reference {
                assert_eq!(
                    &ids, expected,
                    "{label}: scalar/MTP shared-gate rounding regression"
                );
            } else {
                reference = Some(ids.clone());
            }
            assert_eq!(
                output.profile.reused_input_tokens(),
                if label == "mtp-reused" {
                    tokens.len()
                } else {
                    0
                }
            );
        }
        if mtp {
            let stats = model
                .speculative_generation_stats()?
                .expect("native image MTP was not selected");
            assert!(stats.rounds > 0);
            assert_eq!(stats.emitted_tokens, BUDGET - 1);
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        println!(
            "{}",
            serde_json::json!({"case":label,"prepare":prepare,"output_tokens":ids.len(),
            "output_sha256":format!("{:x}",Sha256::digest(&bytes)),"reused_tokens":output.profile.reused_input_tokens(),
            "natural_eos":true,"performance_result":false})
        );
    }
    assert_eq!(
        pixels.to_f32_vec()?,
        before,
        "processed pixels must remain read-only"
    );
    Ok(())
}

#[test]
#[ignore = "exclusive CUDA GPU, Qwen3.6 NVFP4 checkpoint and prepared recipes; see fixture README"]
fn image_mtp_single212_matches_scalar_and_reuse() -> TestResult {
    run(false)
}

#[test]
#[ignore = "RECIPE PREPARATION ONLY; invoke this exact test separately, not a quality result"]
fn prepare_image_mtp_single212_recipes() -> TestResult {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.iter()
            .any(|a| a == "prepare_image_mtp_single212_recipes")
            && args.iter().any(|a| a == "--exact")
    );
    run(true)
}

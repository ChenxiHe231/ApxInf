use super::*;

// Upstream config.json, revision CHECKPOINT_REVISION, SHA256
// a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7.
const CONFIG: &str = include_str!("fixtures/config.json");

#[test]
fn pinned_checkpoint_geometry_and_feedback_are_distinct_from_qwen36() {
    let config = Qwen4Config::from_json(CONFIG).unwrap();
    let text = &config.text_config;
    assert_eq!(text.hyper_hidden_size(), 8192);
    assert_eq!(text.index_width(), 2051);
    assert_eq!(text.ple_history_tokens(), 9);
    assert!(text.norm_topk_prob);
    assert_eq!(
        text.layer_types
            .iter()
            .filter(|&&x| x == LayerType::FullAttention)
            .count(),
        10
    );
    assert_eq!(config.quantization_config.quantized_layers.len(), 41);
}

fn reject(mutator: impl FnOnce(&mut serde_json::Value)) {
    let mut value: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    mutator(&mut value);
    assert!(Qwen4Config::from_json(&value.to_string()).is_err());
}

#[test]
fn rejects_changed_hc_qsa_gdn_and_mtp_semantics() {
    for (field, value) in [
        ("hc_count", serde_json::json!(1)),
        ("output_gate_type", serde_json::json!("silu")),
        ("indexer_budget", serde_json::json!(512)),
        ("ple_layer_ids", serde_json::json!([1])),
        ("mamba_ssm_dtype", serde_json::json!("bfloat16")),
        ("norm_topk_prob", serde_json::json!(false)),
    ] {
        reject(|v| v["text_config"][field] = value);
    }
    reject(|v| v["text_config"]["layer_types"][0] = serde_json::json!("full_attention"));
    reject(|v| v["text_config"]["mtp"]["mtp_use_hidden_state_from_layer"] = serde_json::json!(39));
}

#[test]
fn rejects_weight_only_experts_extra_quantization_and_metadata_drift() {
    reject(|v| {
        v["quantization_config"]["config_groups"]["group_0"]["input_activations"]["num_bits"] =
            serde_json::json!(16)
    });
    reject(|v| {
        v["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"] =
            serde_json::json!(32)
    });
    reject(|v| {
        v["quantization_config"]["config_groups"]["group_0"]["targets"][0] =
            serde_json::json!("mtp.layers.0.mlp.experts")
    });
    reject(|v| {
        v["quantization_config"]["quantized_layers"][PLE_TABLE]["quant_algo"] =
            serde_json::json!("NVFP4")
    });
    reject(|v| v["quantization_config"]["kv_cache_scheme"] = serde_json::json!({"num_bits": 8}));
    reject(|v| {
        v["quantization_config"]["ignore"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(
                "model.language_model.layers.0.mlp.experts*"
            ))
    });
    reject(|v| {
        v["quantization_config"]["quantized_layers"]
            .as_object_mut()
            .unwrap()
            .remove(PLE_TABLE);
    });
}

#[test]
fn precision_profiles_keep_target_draft_and_recurrence_contracts_explicit() {
    for (profile, dtype) in [
        (PrecisionProfile::Bf16, DType::BF16),
        (PrecisionProfile::Fp16, DType::F16),
    ] {
        assert_eq!(profile.nonquantized_dtype(), dtype);
        assert_eq!(profile.kv_dtype(), dtype);
        assert_eq!(profile.draft_dtype(), dtype);
        assert_eq!(profile.recurrent_state_dtype(), DType::F32);
    }
}

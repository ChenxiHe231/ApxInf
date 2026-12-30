//! Physical checkpoint manifest, before any device-specific weight packing.

use apxinf_core::{Error, Result};

use super::config::{LayerType, Qwen4Config};

/// The pinned table has 160,003,584 rows split evenly over 128 tensors.
/// Hash vocabulary sizes/offsets must also be checked when their payloads load.
pub const PLE_SHARD_ROWS: usize = 1_250_028;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointDType {
    Bf16,
    F32,
    Fp8E4m3,
    U8,
    I64,
}

impl CheckpointDType {
    pub fn safetensors_name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::Fp8E4m3 => "F8_E4M3",
            Self::U8 => "U8",
            Self::I64 => "I64",
        }
    }

    fn element_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::Fp8E4m3 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightSpec {
    pub name: String,
    pub dtype: CheckpointDType,
    /// Empty shape is a scalar. Expert F32 scales are [], PLE scale is [1].
    pub shape: Vec<usize>,
}

impl WeightSpec {
    pub fn payload_bytes(&self) -> Result<usize> {
        self.shape
            .iter()
            .try_fold(self.dtype.element_bytes(), |bytes, &dim| {
                bytes.checked_mul(dim).ok_or_else(|| {
                    Error::Other(format!("Qwen4 tensor byte size overflow: {}", self.name))
                })
            })
    }
}

pub fn is_visual_weight(name: &str) -> bool {
    name.starts_with("model.visual.")
}

pub fn expected_text_and_mtp_weights(config: &Qwen4Config) -> Result<Vec<WeightSpec>> {
    config.validate()?;
    let c = &config.text_config;
    let h = c.hidden_size;
    let bus = c.hyper_hidden_size();
    let mut out = Vec::new();
    add(
        &mut out,
        "model.language_model.embed_tokens.weight",
        CheckpointDType::Bf16,
        &[c.vocab_size, h],
    );
    add(
        &mut out,
        "lm_head.weight",
        CheckpointDType::Bf16,
        &[c.vocab_size, h],
    );
    for (i, &kind) in c.layer_types.iter().enumerate() {
        let prefix = format!("model.language_model.layers.{i}");
        residual(
            &mut out,
            &format!("{prefix}.attn_hyper_connection"),
            h,
            c.hc_count,
            c.hc_lowrank,
            true,
        );
        residual(
            &mut out,
            &format!("{prefix}.mlp_hyper_connection"),
            h,
            c.hc_count,
            c.hc_lowrank,
            true,
        );
        match kind {
            LayerType::LinearAttention => {
                let p = format!("{prefix}.linear_attn");
                let keys = c.linear_num_key_heads * c.linear_key_head_dim;
                let values = c.linear_num_value_heads * c.linear_value_head_dim;
                for name in ["A_log", "dt_bias"] {
                    add(
                        &mut out,
                        &format!("{p}.{name}"),
                        CheckpointDType::Bf16,
                        &[c.linear_num_value_heads],
                    );
                }
                dense(&mut out, &format!("{p}.in_proj_qkv"), 2 * keys + values, h);
                dense(&mut out, &format!("{p}.in_proj_z"), values, h);
                dense(
                    &mut out,
                    &format!("{p}.in_proj_a"),
                    c.linear_num_value_heads,
                    h,
                );
                dense(
                    &mut out,
                    &format!("{p}.in_proj_b"),
                    c.linear_num_value_heads,
                    h,
                );
                add(
                    &mut out,
                    &format!("{p}.conv1d.weight"),
                    CheckpointDType::Bf16,
                    &[2 * keys + values, 1, c.linear_conv_kernel_dim],
                );
                add(
                    &mut out,
                    &format!("{p}.norm.weight"),
                    CheckpointDType::Bf16,
                    &[c.linear_value_head_dim],
                );
                dense(&mut out, &format!("{p}.out_proj"), h, values);
            }
            LayerType::FullAttention => qsa(&mut out, &format!("{prefix}.self_attn"), config),
        }
        shared_and_router(&mut out, &format!("{prefix}.mlp"), config);
        for expert in 0..c.num_experts {
            let p = format!("{prefix}.mlp.experts.{expert}");
            nvfp4(
                &mut out,
                &format!("{p}.gate_proj"),
                c.moe_intermediate_size,
                h,
            );
            nvfp4(
                &mut out,
                &format!("{p}.up_proj"),
                c.moe_intermediate_size,
                h,
            );
            nvfp4(
                &mut out,
                &format!("{p}.down_proj"),
                h,
                c.moe_intermediate_size,
            );
        }
    }
    residual(
        &mut out,
        "model.language_model.hyper_connection_mixer",
        h,
        c.hc_count,
        c.hc_lowrank,
        false,
    );
    let p = "model.language_model.layers.1.ple";
    dense(&mut out, &format!("{p}.key_proj"), bus, c.ple_embed_dim);
    dense(&mut out, &format!("{p}.value_proj"), h, c.ple_embed_dim);
    for name in ["norm_key", "norm_query", "norm_conv"] {
        add(
            &mut out,
            &format!("{p}.{name}.weight"),
            CheckpointDType::Bf16,
            &[bus],
        );
    }
    add(
        &mut out,
        &format!("{p}.conv1d.weight"),
        CheckpointDType::Bf16,
        &[bus, 1, c.ple_conv_kernel_size],
    );
    let p = format!("{p}.ple_embedding");
    let heads = (c.ngram_size - 1) * c.heads_per_ngram;
    add(
        &mut out,
        &format!("{p}.layer_multipliers"),
        CheckpointDType::I64,
        &[c.ngram_size],
    );
    for name in ["ngram_heads_offsets", "ngram_heads_vocab_sizes"] {
        add(
            &mut out,
            &format!("{p}.{name}"),
            CheckpointDType::I64,
            &[heads],
        );
    }
    add(
        &mut out,
        &format!("{p}.ngram_embedding.weight_scale"),
        CheckpointDType::F32,
        &[1],
    );
    for shard in 0..c.split_ngram_parts {
        add(
            &mut out,
            &format!("{p}.ngram_embedding.shard_{shard}.weight"),
            CheckpointDType::Fp8E4m3,
            &[PLE_SHARD_ROWS, c.ple_embed_dim / heads],
        );
    }
    dense(&mut out, "mtp.fc_embedding", h, h);
    dense(&mut out, "mtp.fc_hidden", h, h);
    add(
        &mut out,
        "mtp.pre_fc_norm_embedding.weight",
        CheckpointDType::Bf16,
        &[h],
    );
    add(
        &mut out,
        "mtp.pre_fc_norm_hidden.weight",
        CheckpointDType::Bf16,
        &[bus],
    );
    residual(
        &mut out,
        "mtp.hyper_connection_mixer",
        h,
        c.hc_count,
        c.hc_lowrank,
        false,
    );
    let p = "mtp.layers.0";
    residual(
        &mut out,
        &format!("{p}.attn_hyper_connection"),
        h,
        c.hc_count,
        c.hc_lowrank,
        true,
    );
    residual(
        &mut out,
        &format!("{p}.mlp_hyper_connection"),
        h,
        c.hc_count,
        c.hc_lowrank,
        true,
    );
    qsa(&mut out, &format!("{p}.self_attn"), config);
    shared_and_router(&mut out, &format!("{p}.mlp"), config);
    // MTP uses BF16 stacked experts, not the target's per-expert NVFP4 entries.
    add(
        &mut out,
        &format!("{p}.mlp.experts.gate_up_proj"),
        CheckpointDType::Bf16,
        &[c.num_experts, 2 * c.moe_intermediate_size, h],
    );
    add(
        &mut out,
        &format!("{p}.mlp.experts.down_proj"),
        CheckpointDType::Bf16,
        &[c.num_experts, h, c.moe_intermediate_size],
    );
    Ok(out)
}

fn add(out: &mut Vec<WeightSpec>, name: &str, dtype: CheckpointDType, shape: &[usize]) {
    out.push(WeightSpec {
        name: name.into(),
        dtype,
        shape: shape.into(),
    });
}

fn dense(out: &mut Vec<WeightSpec>, prefix: &str, n: usize, k: usize) {
    add(
        out,
        &format!("{prefix}.weight"),
        CheckpointDType::Bf16,
        &[n, k],
    );
}

fn nvfp4(out: &mut Vec<WeightSpec>, prefix: &str, n: usize, k: usize) {
    add(
        out,
        &format!("{prefix}.weight"),
        CheckpointDType::U8,
        &[n, k / 2],
    );
    add(
        out,
        &format!("{prefix}.weight_scale"),
        CheckpointDType::Fp8E4m3,
        &[n, k / 16],
    );
    for name in ["weight_scale_2", "input_scale"] {
        add(out, &format!("{prefix}.{name}"), CheckpointDType::F32, &[]);
    }
}

fn residual(
    out: &mut Vec<WeightSpec>,
    prefix: &str,
    h: usize,
    streams: usize,
    rank: usize,
    inject: bool,
) {
    add(
        out,
        &format!("{prefix}.hc_norm.weight"),
        CheckpointDType::Bf16,
        &[h * streams],
    );
    dense(
        out,
        &format!("{prefix}.input_mix_weight_down"),
        rank,
        h * streams,
    );
    dense(
        out,
        &format!("{prefix}.input_mix_weight_up"),
        h * streams,
        rank,
    );
    if inject {
        dense(
            out,
            &format!("{prefix}.block_inject_weight"),
            streams,
            h * streams,
        );
    }
}

fn shared_and_router(out: &mut Vec<WeightSpec>, prefix: &str, config: &Qwen4Config) {
    let c = &config.text_config;
    dense(out, &format!("{prefix}.gate"), c.num_experts, c.hidden_size);
    dense(
        out,
        &format!("{prefix}.shared_expert_gate"),
        1,
        c.hidden_size,
    );
    for name in ["gate_proj", "up_proj"] {
        dense(
            out,
            &format!("{prefix}.shared_expert.{name}"),
            c.shared_expert_intermediate_size,
            c.hidden_size,
        );
    }
    dense(
        out,
        &format!("{prefix}.shared_expert.down_proj"),
        c.hidden_size,
        c.shared_expert_intermediate_size,
    );
}

fn qsa(out: &mut Vec<WeightSpec>, prefix: &str, config: &Qwen4Config) {
    let c = &config.text_config;
    dense(
        out,
        &format!("{prefix}.q_proj"),
        2 * c.num_attention_heads * c.head_dim,
        c.hidden_size,
    );
    for name in ["k_proj", "v_proj"] {
        dense(
            out,
            &format!("{prefix}.{name}"),
            c.num_key_value_heads * c.head_dim,
            c.hidden_size,
        );
    }
    dense(
        out,
        &format!("{prefix}.o_proj"),
        c.hidden_size,
        c.num_attention_heads * c.head_dim,
    );
    for name in ["q_norm", "k_norm"] {
        add(
            out,
            &format!("{prefix}.{name}.weight"),
            CheckpointDType::Bf16,
            &[c.head_dim],
        );
    }
    dense(
        out,
        &format!("{prefix}.indexer.index_qk_proj"),
        (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim,
        c.hidden_size,
    );
    for name in ["q_layernorm", "k_layernorm"] {
        add(
            out,
            &format!("{prefix}.indexer.{name}.weight"),
            CheckpointDType::Bf16,
            &[c.indexer_head_dim],
        );
    }
}

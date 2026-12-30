//! Contract for RadixArk/Qwen4-35B-A3B-NVFP4, not the Qwen3.5 ModelOpt recipe.
//!
//! Routed experts are W4A4, PLE is FP8, and the remaining tensors (including
//! MTP) retain source BF16. Execution precision is selected independently.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use apxinf_core::{DType, Error, Result};
use serde::Deserialize;

pub const CHECKPOINT_REPOSITORY: &str = "RadixArk/Qwen4-35B-A3B-NVFP4";
pub const CHECKPOINT_REVISION: &str = "b5e5f103d0413640b83981af5b9cb932fd0e6d53";
const PLE_TABLE: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";

/// Deployment precision changes only nonquantized tensors. Packed expert and
/// PLE bytes/scales remain immutable in both profiles; recurrence stays FP32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionProfile {
    Bf16,
    Fp16,
}

/// Width of the source FP32 reduction tree for a 2048-column grouped norm.
pub(super) fn grouped_rms_lanes(tokens: usize, groups: usize) -> u32 {
    let split = (tokens * groups).min(16).ilog2();
    512 >> split
}

impl PrecisionProfile {
    pub fn nonquantized_dtype(self) -> DType {
        match self {
            Self::Bf16 => DType::BF16,
            Self::Fp16 => DType::F16,
        }
    }

    pub fn kv_dtype(self) -> DType {
        self.nonquantized_dtype()
    }
    pub fn draft_dtype(self) -> DType {
        self.nonquantized_dtype()
    }
    pub fn recurrent_state_dtype(self) -> DType {
        DType::F32
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen4Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub tie_word_embeddings: bool,
    pub text_config: TextConfig,
    pub quantization_config: QuantizationConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub dtype: String,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub full_attention_interval: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub mamba_ssm_dtype: String,
    pub output_gate_type: String,
    pub hidden_act: String,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    // Official Qwen4MoeTextConfig default; absent in the pinned config.json.
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub mtp: MtpConfig,
    pub mtp_num_hidden_layers: usize,
    pub mtp_use_dedicated_embeddings: bool,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub max_position_embeddings: usize,
    pub partial_rotary_factor: f64,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub rope_parameters: RopeConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MtpConfig {
    pub hybrid: bool,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub mtp_use_hidden_state_from_layer: Option<usize>,
    pub rope_theta: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RopeConfig {
    pub rope_type: String,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub quant_algo: String,
    pub config_groups: HashMap<String, QuantizationGroup>,
    pub quantized_layers: HashMap<String, QuantizedLayer>,
    pub ignore: Vec<String>,
    pub producer: serde_json::Value,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizationGroup {
    pub input_activations: QuantizedTensor,
    pub weights: QuantizedTensor,
    pub targets: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QuantizedTensor {
    pub dynamic: bool,
    pub num_bits: u8,
    #[serde(rename = "type")]
    pub kind: String,
    pub group_size: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizedLayer {
    pub quant_algo: String,
    pub group_size: Option<usize>,
}

impl Qwen4Config {
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| invalid(format!("read {}: {error}", path.display())))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(text)
            .map_err(|error| invalid(format!("invalid configuration: {error}")))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if self.architectures != ["Qwen4MoeForConditionalGeneration"]
            || self.model_type != "qwen4_moe"
            || self.tie_word_embeddings
        {
            return Err(invalid(
                "unsupported checkpoint identity or tied embeddings",
            ));
        }
        self.text_config.validate()?;
        self.quantization_config
            .validate(self.text_config.num_hidden_layers)
    }
}

impl TextConfig {
    pub fn hyper_hidden_size(&self) -> usize {
        self.hidden_size * self.hc_count
    }

    pub fn index_width(&self) -> usize {
        self.indexer_budget + self.indexer_compress_ratio - 1
    }

    pub fn ple_history_tokens(&self) -> usize {
        (self.ple_conv_kernel_size - 1) * self.ngram_size
    }

    fn validate(&self) -> Result<()> {
        if self.model_type != "qwen4_moe_text"
            || self.dtype != "bfloat16"
            || self.attention_bias
            || self.attention_dropout != 0.0
            || self.hidden_size != 2048
            || self.num_hidden_layers != 40
            || self.hc_count != 4
            || self.hc_lowrank != 256
            || self.full_attention_interval != 4
            || self.head_dim != 256
            || self.num_attention_heads != 16
            || self.num_key_value_heads != 2
            || self.indexer_n_heads != 4
            || self.indexer_kv_heads != 1
            || self.indexer_head_dim != 128
            || self.indexer_budget != 2048
            || self.indexer_compress_ratio != 4
            || self.linear_conv_kernel_dim != 4
            || self.linear_key_head_dim != 128
            || self.linear_value_head_dim != 128
            || self.linear_num_key_heads != 16
            || self.linear_num_value_heads != 32
            || self.mamba_ssm_dtype != "float32"
            || self.output_gate_type != "sigmoid"
            || self.hidden_act != "silu"
            || self.num_experts != 256
            || self.num_experts_per_tok != 8
            || !self.norm_topk_prob
            || self.moe_intermediate_size != 512
            || self.shared_expert_intermediate_size != 512
        {
            return Err(invalid("unsupported decoder, HC, GDN, QSA or MoE geometry"));
        }
        if self.layer_types.len() != self.num_hidden_layers
            || self.layer_types.iter().enumerate().any(|(i, kind)| {
                *kind
                    != if i % 4 == 3 {
                        LayerType::FullAttention
                    } else {
                        LayerType::LinearAttention
                    }
            })
        {
            return Err(invalid(
                "decoder must repeat three GDN layers followed by QSA",
            ));
        }
        // Checkpoint PLE layer IDs are one-based: [2] means decoder index 1.
        if self.ple_layer_ids != [2]
            || self.ple_embed_dim != 2048
            || self.ple_conv_kernel_size != 4
            || self.ngram_size != 3
            || self.heads_per_ngram != 8
            || self.ngram_vocab_size_base != 10_000_000
            || self.make_ngram_vocab_size_divisible_by != 512
            || self.split_ngram_parts != 128
        {
            return Err(invalid(
                "unsupported PLE lookup, shard or convolution geometry",
            ));
        }
        if !self.mtp.hybrid
            || self.mtp.num_hidden_layers != 1
            || self.mtp.layer_types != [LayerType::FullAttention]
            || self.mtp.mtp_use_hidden_state_from_layer.is_some()
            || self.mtp.rope_theta != 10_000_000.0
            || self.mtp_num_hidden_layers != 1
            || self.mtp_use_dedicated_embeddings
        {
            return Err(invalid("unsupported MTP architecture or feedback source"));
        }
        if self.vocab_size != 248_320
            || self.bos_token_id != 248_044
            || self.eos_token_id != 248_044
            || self.max_position_embeddings != 1_048_576
            || self.partial_rotary_factor != 0.25
            || self.rms_norm_eps != 1e-6
            || self.tie_word_embeddings
            || self.rope_parameters.rope_type != "default"
            || self.rope_parameters.rope_theta != 10_000_000.0
            || self.rope_parameters.partial_rotary_factor != 0.25
            || !self.rope_parameters.mrope_interleaved
            || self.rope_parameters.mrope_section != [11, 11, 10]
        {
            return Err(invalid(
                "unsupported vocabulary, normalization, context or RoPE contract",
            ));
        }
        Ok(())
    }
}

fn default_norm_topk_prob() -> bool {
    true
}

impl QuantizationConfig {
    fn validate(&self, layers: usize) -> Result<()> {
        if self.quant_method != "modelopt"
            || self.quant_algo != "MIXED_PRECISION"
            || self.config_groups.len() != 2
            || self.quantized_layers.len() != layers + 1
        {
            return Err(invalid("expected experts-only ModelOpt NVFP4 plus FP8 PLE"));
        }
        let experts: HashSet<String> = (0..layers)
            .map(|i| format!("model.language_model.layers.{i}.mlp.experts"))
            .collect();
        let mut seen = HashSet::new();
        for group in self.config_groups.values() {
            let bits = group.weights.num_bits;
            let expected = QuantizedTensor {
                dynamic: false,
                num_bits: bits,
                kind: "float".into(),
                group_size: if bits == 4 { Some(16) } else { None },
            };
            if !matches!(bits, 4 | 8)
                || group.weights != expected
                || group.input_activations != expected
            {
                return Err(invalid(
                    "expert W4A4/group16 or PLE FP8 quantization changed",
                ));
            }
            for target in &group.targets {
                if !seen.insert(target.clone()) {
                    return Err(invalid("duplicate quantization target"));
                }
                if self.ignore.iter().any(|pattern| {
                    if let Some(prefix) = pattern.strip_suffix('*') {
                        target.starts_with(prefix)
                    } else {
                        target == pattern
                            || target
                                .strip_prefix(pattern)
                                .is_some_and(|tail| tail.starts_with('.'))
                    }
                }) {
                    return Err(invalid(format!(
                        "quantization target also excluded by ignore: {target}"
                    )));
                }
                let (algo, group_size) = if experts.contains(target) && bits == 4 {
                    ("NVFP4", Some(16))
                } else if target == PLE_TABLE && bits == 8 {
                    ("FP8", None)
                } else {
                    return Err(invalid(format!("unexpected quantization target {target}")));
                };
                let layer = self
                    .quantized_layers
                    .get(target)
                    .ok_or_else(|| invalid(format!("missing quantized_layers entry {target}")))?;
                if layer.quant_algo != algo || layer.group_size != group_size {
                    return Err(invalid(format!(
                        "inconsistent quantization metadata for {target}"
                    )));
                }
            }
        }
        if seen.len() != layers + 1
            || !experts.iter().all(|name| seen.contains(name))
            || !seen.contains(PLE_TABLE)
        {
            return Err(invalid("incomplete quantized expert or PLE coverage"));
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(format!("Qwen4 NVFP4: {}", message.into()))
}

#[cfg(test)]
mod tests;

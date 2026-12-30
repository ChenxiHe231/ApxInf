//! Application-only Qwen4 chat/BPE boundary; model tensors stay in cuda_qwen4.
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// The compatibility file omits243 reserved IDs present in the native codec.
/// They are ordinary HF-decoder tokens: the native HF skip-special contract
/// does not classify its fallback reserved strings as configured special IDs.
pub fn complete_decoder_vocabulary(
    tokenizer: &mut apxinf_tokenizer::Tokenizer,
) -> Result<(), String> {
    if tokenizer.vocab_size() != 248077 {
        return Err("Qwen4 requires its pinned compatibility decoding vocabulary".into());
    }
    let tokens: Vec<String> = (248077..248320)
        .map(|id| format!("<|reserved_token_{id}|>"))
        .collect();
    if tokenizer.add_tokens(&tokens) != 243 || tokenizer.vocab_size() != 248320 {
        return Err("Qwen4 reserved decoding vocabulary is incomplete".into());
    }
    for (id, token) in (248077..248320).zip(&tokens) {
        if tokenizer.token_to_id(token) != Some(id) {
            return Err("Qwen4 reserved decoding token ID mismatch".into());
        }
    }
    Ok(())
}

pub fn encode_prompt(
    directory: &Path,
    prompt: &str,
    system: Option<&str>,
    options: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<Vec<u32>, String> {
    let python = std::env::var("APXINF_PYTHON").unwrap_or_else(|_| "python3".into());
    let request = serde_json::json!({
        "model_dir": directory, "prompt": prompt, "system": system, "options": options,
    });
    let data = serde_json::to_vec(&request).map_err(|e| e.to_string())?;
    let mut child = Command::new(&python)
        .arg("-c")
        .arg(include_str!(
            "../python/apxinf/apxinf/processors/qwen4_text.py"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Qwen4 text encoder {python}: {e}"))?;
    let written = child.stdin.take().unwrap().write_all(&data);
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "Qwen4 text encoding failed (APXINF_PYTHON requires Python3.10+ and tiktoken): {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    written.map_err(|e| format!("Qwen4 encoder input: {e}"))?;
    let result: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("invalid Qwen4 encoder response: {e}"))?;
    let values = result["token_ids"]
        .as_array()
        .ok_or_else(|| "Qwen4 encoder omitted token IDs".to_owned())?;
    if values.is_empty() {
        return Err("Qwen4 encoder produced an empty prompt".into());
    }
    values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .filter(|&id| id < 248320)
                .map(|id| id as u32)
                .ok_or_else(|| "Qwen4 encoder produced an invalid token ID".to_owned())
        })
        .collect()
}

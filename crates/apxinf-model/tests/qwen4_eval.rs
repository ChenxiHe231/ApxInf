//! Read-only end-to-end evaluation harness for the Qwen4-35B-A3B-NVFP4 decode task.
//!
//! eval.py overwrites this file with its pristine copy before building, so edits here do
//! not affect scoring. It drives the model only through the public `Qwen4` API
//! (`from_checkpoint_path_source_exact`, `LlmTrait::forward`, `to_cpu`).
//!
//! Protocol
//! - Correctness: `Decoder::reset`, then 16 teacher-forced decode steps over PROBE_TOKENS
//!   (positions 0..16). The full f32 logits of every step are dumped raw for eval.py,
//!   which compares them against the frozen golden reference (golden/logits_f32.bin).
//! - Timing: `Decoder::reset`, WARMUP steps, then `repeats` runs of 16 decode steps at
//!   positions warmup..warmup+16; each run is timed with one synchronize at the end and
//!   the median ms/token is reported.
//!
//! Env: APXINF_QWEN4_CHECKPOINT, APXINF_QWEN4_RECIPES (optional recipe cache dir),
//! APXINF_E2E_OUT (json), APXINF_E2E_DUMP_LOGITS (optional f32 raw path),
//! APXINF_E2E_REPEATS (default 3), APXINF_E2E_WARMUP (default 2).
#![allow(dead_code, unused_imports, unused_variables, unused_mut)]

use apxinf_core::Backend;
use apxinf_cuda_new::transfers::to_cpu;
use apxinf_model::cuda_qwen4::{
    config::{PrecisionProfile, Qwen4Config},
    llm::Qwen4,
};
use apxinf_model::llm_trait::LlmTrait;
use std::path::Path;
use std::time::Instant;

const VOCAB: usize = 248320;
const PROBE_TOKENS: [i32; 16] = [
    0, 2349, 1074, 5928, 59427, 26073, 2572, 6125, 14507, 2349, 1074, 5928, 59427, 26073, 2572, 6125,
];
const TIMED_STEPS: usize = 16;
const DEFAULT_WARMUP: usize = 2;
const DEFAULT_REPEATS: usize = 3;

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

struct Decoder {
    model: Qwen4,
    logits: Vec<f32>,
}

impl Decoder {
    fn load() -> Self {
        let checkpoint = std::env::var("APXINF_QWEN4_CHECKPOINT")
            .expect("set APXINF_QWEN4_CHECKPOINT");
        let checkpoint = Path::new(&checkpoint);
        let recipes = std::env::var("APXINF_QWEN4_RECIPES")
            .ok()
            .filter(|v| !v.is_empty());
        let config = Qwen4Config::from_json_file(&checkpoint.join("config.json"))
            .expect("load Qwen4 config");
        let model = Qwen4::from_checkpoint_path_source_exact(
            config,
            checkpoint,
            0,
            PrecisionProfile::Bf16,
            33792,
            false,
            recipes,
        )
        .expect("load Qwen4 checkpoint");
        Self {
            model,
            logits: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.model.reset_sequence().expect("reset Qwen4 sequence");
        self.model
            .set_context_reuse(false)
            .expect("disable context reuse");
        self.model.prepare_mtp(0).expect("prepare target-only decode");
    }

    fn step(&mut self, token: i32, position: usize) {
        let logits = self
            .model
            .forward(&[token as u32], position as u32)
            .expect("Qwen4 decode forward");
        self.logits = to_cpu(&logits)
            .expect("copy logits to host")
            .to_f32_vec()
            .expect("decode logits to f32");
    }

    fn logits_f32(&self) -> &[f32] {
        &self.logits
    }

    fn synchronize(&mut self) {
        self.model.backend().synchronize().expect("synchronize CUDA");
    }
}

#[test]
fn eval_decode() {
    let out_path = std::env::var("APXINF_E2E_OUT").expect("set APXINF_E2E_OUT");
    let dump_path = std::env::var("APXINF_E2E_DUMP_LOGITS").ok();
    let repeats: usize = env_parse("APXINF_E2E_REPEATS", DEFAULT_REPEATS);
    let warmup_steps: usize = env_parse("APXINF_E2E_WARMUP", DEFAULT_WARMUP);

    let mut decoder = Decoder::load();

    // Correctness pass: teacher-forced fixed tokens, one full-vocab logits row per position.
    decoder.reset();
    let mut logits: Vec<f32> = Vec::with_capacity(PROBE_TOKENS.len() * VOCAB);
    for (position, &token) in PROBE_TOKENS.iter().enumerate() {
        decoder.step(token, position);
        if decoder.logits_f32().len() != VOCAB {
            panic!(
                "position {position}: logits width {} != {VOCAB}",
                decoder.logits_f32().len()
            );
        }
        logits.extend_from_slice(decoder.logits_f32());
    }
    decoder.synchronize();
    if let Some(path) = dump_path.as_ref() {
        let mut raw = Vec::with_capacity(logits.len() * 4);
        for value in &logits {
            raw.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        std::fs::write(path, raw).unwrap();
    }

    // Timing pass: every repeat runs the same positions (warmup 0..W, timed W..W+T) from a
    // fresh state, so the KV length is identical across repeats.
    let mut per_repeat = Vec::new();
    for _ in 0..repeats {
        decoder.reset();
        for position in 0..warmup_steps {
            decoder.step(PROBE_TOKENS[position % PROBE_TOKENS.len()], position);
        }
        decoder.synchronize();
        let start = Instant::now();
        for position in warmup_steps..(warmup_steps + TIMED_STEPS) {
            decoder.step(PROBE_TOKENS[position % PROBE_TOKENS.len()], position);
        }
        decoder.synchronize();
        per_repeat.push(start.elapsed().as_secs_f64() * 1e3 / TIMED_STEPS as f64);
    }
    let position = warmup_steps + TIMED_STEPS;
    let mut sorted = per_repeat.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let finite = logits.iter().all(|v| v.is_finite());
    let repeats_str = per_repeat
        .iter()
        .map(|v| format!("{:.6}", v))
        .collect::<Vec<_>>()
        .join(", ");
    let json = format!(
        "{{\"ms_per_token\": {:.6}, \"repeats_ms\": [{}], \"steps\": {}, \"repeats\": {}, \"finite\": {}, \"positions_used\": {}}}\n",
        median, repeats_str, TIMED_STEPS, repeats, finite, position
    );
    std::fs::write(&out_path, &json).unwrap();
    println!("E2E_RESULT {json}");
}

//! Read-only end-to-end evaluation harness for the Qwen4-35B-A3B-NVFP4 e2e task.
//!
//! eval.py overwrites this file with its pristine copy before building, so edits here do
//! not affect scoring. It drives the model only through the public `Qwen4` API
//! (`from_checkpoint_path_source_exact`, `LlmTrait::forward`, `LlmTrait::prefill`, `to_cpu`).
//!
//! Protocol
//! - Prefill prompt: PROMPT_LEN = 2048 tokens of the fixed deterministic LCG prompt.
//! - Decode probe: PROBE_TOKENS = 16 fixed teacher-forced tokens.
//! - Correctness: `reset`, one full-logit `forward` over the prompt (f32 logits of the
//!   fixed LOGIT_ROWS rows are dumped raw), then `reset` and 16 teacher-forced decode
//!   steps over PROBE_TOKENS (every step's full f32 logits row is dumped raw). eval.py
//!   compares both dumps against the frozen golden references.
//! - Timing: prefill = `reset` + one warmup `prefill`, then `repeats` runs of (reset, time
//!   one `prefill`, which synchronizes at the end); median ms. Decode = same protocol as
//!   the decode task: per repeat `reset`, warmup steps, then 16 timed steps at positions
//!   warmup..warmup+16 with one synchronize; median ms/token. The reported latency is
//!   ms_e2e = ms_prefill + 16 * ms_per_token (one 2048-token prefill followed by 16
//!   decode steps).
//!
//! Env: APXINF_QWEN4_CHECKPOINT, APXINF_QWEN4_RECIPES (optional recipe cache dir),
//! APXINF_E2E_OUT (json), APXINF_E2E_PREFILL_DUMP_LOGITS / APXINF_E2E_DECODE_DUMP_LOGITS
//! (optional f32 raw paths), APXINF_E2E_REPEATS (default 3), APXINF_E2E_WARMUP (default 2).
#![allow(dead_code, unused_imports, unused_variables, unused_mut)]

use apxinf_core::Backend;
use apxinf_cuda_new::transfers::to_cpu;
use apxinf_model::cuda_qwen4::{
    config::{PrecisionProfile, Qwen4Config},
    llm::Qwen4,
};
use apxinf_model::llm_trait::{LlmInput, LlmTrait};
use std::path::Path;
use std::time::Instant;

const VOCAB: usize = 248320;
const PROMPT_LEN: usize = 2048;
const LOGIT_ROWS: [usize; 8] = [0, 15, 63, 64, 511, 1023, 1535, PROMPT_LEN - 1];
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

/// The fixed deterministic prompt of the production benchmark.
fn deterministic_prompt(n: usize) -> Vec<u32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 16) as usize % (VOCAB - 1000)) as u32
        })
        .collect()
}

struct Engine {
    model: Qwen4,
    logits: Vec<f32>,
}

impl Engine {
    fn load() -> Self {
        let checkpoint =
            std::env::var("APXINF_QWEN4_CHECKPOINT").expect("set APXINF_QWEN4_CHECKPOINT");
        let checkpoint = Path::new(&checkpoint);
        let recipes = std::env::var("APXINF_QWEN4_RECIPES")
            .ok()
            .filter(|v| !v.is_empty());
        let config =
            Qwen4Config::from_json_file(&checkpoint.join("config.json")).expect("load Qwen4 config");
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

    /// Full-logit forward over the prompt: all `PROMPT_LEN` rows of f32 logits.
    fn forward_all_rows(&mut self, tokens: &[u32]) -> Vec<f32> {
        let logits = self
            .model
            .forward(tokens, 0)
            .expect("Qwen4 full-logit prefill forward");
        to_cpu(&logits)
            .expect("copy logits to host")
            .to_f32_vec()
            .expect("prefill logits to f32")
    }

    /// Production prefill API: only the final row is kept.
    fn prefill(&mut self, tokens: &[u32]) {
        self.model
            .prefill(LlmInput::text(tokens))
            .expect("Qwen4 prefill");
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

fn write_raw_f32(path: &str, values: &[f32]) {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for value in values {
        raw.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    std::fs::write(path, raw).unwrap();
}

#[test]
fn eval_e2e() {
    let out_path = std::env::var("APXINF_E2E_OUT").expect("set APXINF_E2E_OUT");
    let prefill_dump = std::env::var("APXINF_E2E_PREFILL_DUMP_LOGITS").ok();
    let decode_dump = std::env::var("APXINF_E2E_DECODE_DUMP_LOGITS").ok();
    let repeats: usize = env_parse("APXINF_E2E_REPEATS", DEFAULT_REPEATS);
    let warmup_steps: usize = env_parse("APXINF_E2E_WARMUP", DEFAULT_WARMUP);

    let mut engine = Engine::load();
    let prompt = deterministic_prompt(PROMPT_LEN);

    // Correctness pass 1: full-logit forward over the prompt, keep the fixed rows.
    engine.reset();
    let all = engine.forward_all_rows(&prompt);
    assert_eq!(
        all.len(),
        PROMPT_LEN * VOCAB,
        "prefill forward rows {} != {}",
        all.len() / VOCAB,
        PROMPT_LEN
    );
    let mut rows_raw: Vec<f32> = Vec::with_capacity(LOGIT_ROWS.len() * VOCAB);
    for &row in LOGIT_ROWS.iter() {
        let start = row * VOCAB;
        rows_raw.extend_from_slice(&all[start..start + VOCAB]);
    }
    let mut finite = all.iter().all(|v| v.is_finite());
    drop(all);
    engine.synchronize();
    if let Some(path) = prefill_dump.as_ref() {
        write_raw_f32(path, &rows_raw);
    }
    drop(rows_raw);

    // Correctness pass 2: 16 teacher-forced decode steps, one full-vocab row per position.
    engine.reset();
    let mut decode_logits: Vec<f32> = Vec::with_capacity(PROBE_TOKENS.len() * VOCAB);
    for (position, &token) in PROBE_TOKENS.iter().enumerate() {
        engine.step(token, position);
        if engine.logits_f32().len() != VOCAB {
            panic!(
                "position {position}: logits width {} != {VOCAB}",
                engine.logits_f32().len()
            );
        }
        decode_logits.extend_from_slice(engine.logits_f32());
    }
    engine.synchronize();
    finite = finite && decode_logits.iter().all(|v| v.is_finite());
    if let Some(path) = decode_dump.as_ref() {
        write_raw_f32(path, &decode_logits);
    }
    drop(decode_logits);

    // Timing pass 1: prefill. reset + warmup prefill, then timed repeats from a fresh
    // state. `prefill` synchronizes before returning.
    engine.reset();
    engine.prefill(&prompt);
    let mut prefill_repeats = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        engine.reset();
        let start = Instant::now();
        engine.prefill(&prompt);
        prefill_repeats.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let mut sorted = prefill_repeats.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ms_prefill = sorted[sorted.len() / 2];

    // Timing pass 2: decode. Every repeat runs the same positions from a fresh state.
    let mut decode_repeats = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        engine.reset();
        for position in 0..warmup_steps {
            engine.step(PROBE_TOKENS[position % PROBE_TOKENS.len()], position);
        }
        engine.synchronize();
        let start = Instant::now();
        for position in warmup_steps..(warmup_steps + TIMED_STEPS) {
            engine.step(PROBE_TOKENS[position % PROBE_TOKENS.len()], position);
        }
        engine.synchronize();
        decode_repeats.push(start.elapsed().as_secs_f64() * 1e3 / TIMED_STEPS as f64);
    }
    let mut sorted = decode_repeats.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ms_per_token = sorted[sorted.len() / 2];
    let ms_e2e = ms_prefill + TIMED_STEPS as f64 * ms_per_token;

    let prefill_str = prefill_repeats
        .iter()
        .map(|v| format!("{:.6}", v))
        .collect::<Vec<_>>()
        .join(", ");
    let decode_str = decode_repeats
        .iter()
        .map(|v| format!("{:.6}", v))
        .collect::<Vec<_>>()
        .join(", ");
    let rows_str = LOGIT_ROWS
        .iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let json = format!(
        "{{\"ms_prefill\": {:.6}, \"ms_per_token\": {:.6}, \"ms_e2e\": {:.6}, \"repeats_prefill_ms\": [{}], \"repeats_decode_ms\": [{}], \"prompt_len\": {}, \"steps\": {}, \"repeats\": {}, \"rows\": [{}], \"finite\": {}}}\n",
        ms_prefill, ms_per_token, ms_e2e, prefill_str, decode_str, PROMPT_LEN, TIMED_STEPS,
        repeats, rows_str, finite
    );
    std::fs::write(&out_path, &json).unwrap();
    println!("E2E_RESULT {json}");
}

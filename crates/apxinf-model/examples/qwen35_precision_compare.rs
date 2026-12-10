//! Full-vocabulary target-logit comparison on one fixed teacher-forced trajectory.
//! This diagnostic does not report performance or use the current path as a quality oracle.
use apxinf_core::{Backend, DType, Device, Tensor};
use apxinf_cpu::CpuBackend;
use apxinf_cuda_new::transfers;
use apxinf_model::qwen35moe::{
    Qwen35ActivationStorage, Qwen35DraftKvCacheDType, Qwen35ExecutionOptions, Qwen35KvCacheDType,
    Qwen35Moe, Qwen35MoeActivation, Qwen35MoeConfig,
};
use serde_json::json;
use std::{
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::Arc,
};
#[path = "support/qwen35_benchmark.rs"]
mod benchmark;
fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter()
        .position(|v| v == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_owned())
}
fn values(t: &Tensor) -> apxinf_core::Result<Vec<f32>> {
    let host = transfers::to_cpu(t)?;
    match host.dtype() {
        DType::F16 => Ok(host.as_f16()?.iter().map(|v| v.to_f32()).collect()),
        DType::BF16 => Ok(host.as_bf16()?.iter().map(|v| v.to_f32()).collect()),
        _ => Err(apxinf_core::Error::Other("expected 16-bit logits".into())),
    }
}
#[derive(Default)]
struct Metrics {
    rows: usize,
    n: usize,
    ss: f64,
    rr: f64,
    aa: f64,
    dot: f64,
    absolute: f64,
    max_abs: f64,
    kl: f64,
    nll_delta: f64,
    top1: usize,
}
fn best(a: &[f32]) -> usize {
    a.iter()
        .enumerate()
        .max_by(|(ai, a), (bi, b)| a.total_cmp(b).then_with(|| bi.cmp(ai)))
        .unwrap()
        .0
}
impl Metrics {
    fn add(&mut self, r: &[f32], a: &[f32], token: usize) {
        assert_eq!(r.len(), a.len());
        assert!(r.iter().chain(a).all(|v| v.is_finite()));
        let rm = r.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let am = a.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let rz = r.iter().map(|&v| (v as f64 - rm).exp()).sum::<f64>().ln() + rm;
        let az = a.iter().map(|&v| (v as f64 - am).exp()).sum::<f64>().ln() + am;
        for (&r, &a) in r.iter().zip(a) {
            let r = r as f64;
            let a = a as f64;
            let d = a - r;
            self.ss += d * d;
            self.rr += r * r;
            self.aa += a * a;
            self.dot += r * a;
            self.absolute += d.abs();
            self.max_abs = self.max_abs.max(d.abs());
            self.kl += (r - rz).exp() * ((r - rz) - (a - az));
        }
        self.nll_delta += (az - a[token] as f64) - (rz - r[token] as f64);
        self.top1 += usize::from(best(r) == best(a));
        self.rows += 1;
        self.n += r.len();
    }
    fn report(&self) -> serde_json::Value {
        json!({"rows":self.rows,"vocabulary_elements":self.n,"relative_l2":(self.ss/self.rr).sqrt(),"cosine":self.dot/(self.rr*self.aa).sqrt(),"mean_abs":self.absolute/self.n as f64,"max_abs":self.max_abs,"mean_kl_reference_to_candidate":self.kl/self.rows as f64,"mean_delta_nll_reference_tokens":self.nll_delta/self.rows as f64,"top1_agreement":self.top1 as f64/self.rows as f64})
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args.get(1).ok_or("checkpoint required")?;
    let prefix: usize = arg(&args, "--prefix-tokens", "16384").parse()?;
    let input: usize = arg(&args, "--input-tokens", "4096").parse()?;
    let count: usize = arg(&args, "--output-tokens", "1024").parse()?;
    let mode = arg(&args, "--mode", "write-reference");
    let bank = arg(&args, "--tuning-dir", "");
    let raw_path = arg(&args, "--reference-logits", "");
    let token_path = arg(&args, "--reference-tokens", "");
    if bank.is_empty() || raw_path.is_empty() || token_path.is_empty() || count == 0 {
        return Err(
            "explicit tuning/reference paths and positive output count are required".into(),
        );
    }
    let half = mode == "compare";
    if !half && mode != "write-reference" {
        return Err("mode must be write-reference or compare".into());
    }
    let execution = Qwen35ExecutionOptions {
        activation_storage: if half {
            Qwen35ActivationStorage::Fp16
        } else {
            Qwen35ActivationStorage::Bf16
        },
        moe_activation: Qwen35MoeActivation::Nvfp4,
        kv_cache: if half {
            Qwen35KvCacheDType::Fp16
        } else {
            Qwen35KvCacheDType::Fp8Dynamic
        },
        draft_kv_cache: if half {
            Qwen35DraftKvCacheDType::Fp16
        } else {
            Qwen35DraftKvCacheDType::Fp8
        },
    };
    let config = Qwen35MoeConfig::from_json_file(&Path::new(checkpoint).join("config.json"))?;
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let mut model = Qwen35Moe::from_checkpoint_path_with_runtime_options(
        config,
        Path::new(checkpoint),
        Device::Cuda(0),
        backend,
        prefix + input + count + 3,
        execution,
        args.iter().any(|v| v == "--autotune"),
        Some(Path::new(&bank).to_path_buf()),
        None,
    )?;
    let prompt = benchmark::exact_tokens(prefix + input);
    model.benchmark_prepare_scalar_prefix(&prompt[..prefix])?;
    let mut logits = model.benchmark_teacher_force_logits(&prompt[prefix..])?;
    let mut reference_tokens: Vec<u32> = if half {
        serde_json::from_slice(&std::fs::read(&token_path)?)?
    } else {
        Vec::new()
    };
    if half && reference_tokens.len() != count {
        return Err("reference token count mismatch".into());
    }
    let mut reader = if half {
        Some(BufReader::new(std::fs::File::open(&raw_path)?))
    } else {
        None
    };
    let mut writer = if half {
        None
    } else {
        Some(BufWriter::new(std::fs::File::create(&raw_path)?))
    };
    let mut all = Metrics::default();
    let mut prefill = Metrics::default();
    let mut decode = Metrics::default();
    for step in 0..count {
        let actual = values(&logits)?;
        if !actual.iter().all(|v| v.is_finite()) {
            return Err(format!("nonfinite logits at step {step}").into());
        }
        if half {
            let mut bytes = vec![0u8; actual.len() * 2];
            reader.as_mut().unwrap().read_exact(&mut bytes)?;
            let reference: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|v| half::bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
                .collect();
            let token = reference_tokens[step] as usize;
            all.add(&reference, &actual, token);
            if step == 0 {
                prefill.add(&reference, &actual, token)
            } else {
                decode.add(&reference, &actual, token)
            };
        } else {
            reference_tokens.push(best(&actual) as u32);
            let mut bytes = Vec::with_capacity(actual.len() * 2);
            for &v in &actual {
                bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
            writer.as_mut().unwrap().write_all(&bytes)?;
        }
        if step + 1 < count {
            logits = model.benchmark_teacher_force_logits(&[reference_tokens[step]])?;
        }
    }
    if let Some(mut writer) = writer {
        writer.flush()?;
        std::fs::write(&token_path, serde_json::to_vec(&reference_tokens)?)?;
    }
    if let Some(mut reader) = reader {
        let mut extra = [0];
        if reader.read(&mut extra)? != 0 {
            return Err("extra reference logits rows".into());
        }
    }
    println!(
        "{}",
        json!({"schema":"apxinf.qwen35.precision_compare.v1","mode":mode,"performance_result":false,"initial_kv":prefix,"new_input":input,"output_tokens":count,"teacher_forcing":"identical current-path greedy tokens","reference":"current BF16 activation + dynamic FP8 KV; not an FP32 quality oracle","prefill":if half{prefill.report()}else{json!(null)},"decode":if half{decode.report()}else{json!(null)},"all":if half{all.report()}else{json!(null)}})
    );
    Ok(())
}

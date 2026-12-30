//! Family-owned public loading policy. Precision selects nonquantized compute;
//! it never changes the packed expert or PLE checkpoint representation.
use std::path::Path;
use std::sync::Arc;

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, Device, Error, Result};

use super::{
    config::{PrecisionProfile, Qwen4Config},
    llm::{Qwen4, DEFAULT_KV_CAPACITY},
};

fn model_variant(variant: Option<&str>) -> Result<(PrecisionProfile, usize, bool)> {
    Ok(match variant.unwrap_or("bf16") {
        "auto" | "bf16" => (PrecisionProfile::Bf16, 0, false),
        "fp16" => (PrecisionProfile::Fp16, 0, false),
        "bf16-exact" => (PrecisionProfile::Bf16, 0, true),
        "fp16-exact" => (PrecisionProfile::Fp16, 0, true),
        "bf16-exact-mtp1" => (PrecisionProfile::Bf16, 1, true),
        "bf16-exact-mtp3" => (PrecisionProfile::Bf16, 3, true),
        "fp16-exact-mtp1" => (PrecisionProfile::Fp16, 1, true),
        "fp16-exact-mtp3" => (PrecisionProfile::Fp16, 3, true),
        "bf16-mtp1" => (PrecisionProfile::Bf16, 1, false),
        "bf16-mtp3" => (PrecisionProfile::Bf16, 3, false),
        "fp16-mtp1" => (PrecisionProfile::Fp16, 1, false),
        "fp16-mtp3" => (PrecisionProfile::Fp16, 3, false),
        _ => {
            return Err(Error::Contract(
                "Qwen4 model_variant must be auto or bf16/fp16 with optional -exact and -mtp1/-mtp3 suffixes",
            ))
        }
    })
}

pub fn load(
    path: &Path,
    device: Device,
    _backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let Device::Cuda(device_id) = device else {
        return Err(Error::UnsupportedDevice(device));
    };
    let (profile, mtp_depth, source_exact) = model_variant(options.model_variant.as_deref())?;
    if !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) || (options.precision == ModelPrecision::Bf16 && profile != PrecisionProfile::Bf16)
        || options
            .text_weight_dtype
            .is_some_and(|dt| dt != profile.nonquantized_dtype())
    {
        return Err(Error::Contract(
            "Qwen4 precision options conflict with its BF16/FP16 nonquantized profile",
        ));
    }
    if options.qwen35_moe_activation.is_some()
        || options.qwen35_kv_cache.is_some()
        || options.calibration_path.is_some()
        || !options.assets.is_empty()
        || options.config.is_some()
        || options.synthetic.is_some()
    {
        return Err(Error::Contract("Qwen4 requires the original checkpoint and does not accept auxiliary precision/config assets"));
    }
    let model_dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let config = Qwen4Config::from_json_file(&model_dir.join("config.json"))?;
    let load_model = if source_exact { Qwen4::from_checkpoint_path_source_exact } else { Qwen4::from_checkpoint_path };
    let mut model = load_model(
        config,
        path,
        device_id,
        profile,
        options.text_kv_capacity.unwrap_or(DEFAULT_KV_CAPACITY),
        options.autotune,
        options
            .tuning_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
    )?;
    model.prepare_mtp(mtp_depth)?;
    Ok(LoadedModel::text(Box::new(model)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_exact_mtp_and_baseline_variants() {
        for (name, precision, depth, exact) in [
            ("auto", PrecisionProfile::Bf16, 0, false),
            ("bf16", PrecisionProfile::Bf16, 0, false),
            ("fp16", PrecisionProfile::Fp16, 0, false),
            ("bf16-exact", PrecisionProfile::Bf16, 0, true),
            ("fp16-exact", PrecisionProfile::Fp16, 0, true),
            ("bf16-mtp1", PrecisionProfile::Bf16, 1, false),
            ("bf16-mtp3", PrecisionProfile::Bf16, 3, false),
            ("fp16-mtp1", PrecisionProfile::Fp16, 1, false),
            ("fp16-mtp3", PrecisionProfile::Fp16, 3, false),
            ("bf16-exact-mtp1", PrecisionProfile::Bf16, 1, true),
            ("bf16-exact-mtp3", PrecisionProfile::Bf16, 3, true),
            ("fp16-exact-mtp1", PrecisionProfile::Fp16, 1, true),
            ("fp16-exact-mtp3", PrecisionProfile::Fp16, 3, true),
        ] {
            assert_eq!(model_variant(Some(name)).unwrap(), (precision, depth, exact));
        }
        assert_eq!(model_variant(None).unwrap(), (PrecisionProfile::Bf16, 0, false));
        assert!(model_variant(Some("fp16-exact-mtp2")).is_err());
    }
}

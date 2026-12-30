//! Explicit deployment conversion of source BF16 weights, once at load time.
use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::{transfers::to_cuda_on_stream, CudaContext};
use half::f16;

use super::{
    config::PrecisionProfile, hyper_connection::HyperConnectionWeights, loader::CheckpointReader,
};

pub fn load_tensor(
    ctx: &CudaContext,
    reader: &mut CheckpointReader,
    name: &str,
    profile: PrecisionProfile,
) -> Result<Tensor> {
    to_cuda_on_stream(ctx, convert_source(reader.take(name)?, profile)?)
}

fn convert_source(source: Tensor, profile: PrecisionProfile) -> Result<Tensor> {
    if source.device() != Device::Cpu || source.dtype() != DType::BF16 {
        return Err(Error::Contract(
            "Qwen4 nonquantized source must be CPU BF16",
        ));
    }
    let values = source.as_bf16()?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Contract("Qwen4 source weight is nonfinite"));
    }
    if profile == PrecisionProfile::Bf16 {
        return Ok(source);
    }
    let mut bytes = Vec::with_capacity(source.size_in_bytes());
    for &value in values {
        let converted = f16::from_f32(value.to_f32());
        if !converted.is_finite() {
            return Err(Error::Contract("Qwen4 FP16 weight conversion overflow"));
        }
        bytes.extend_from_slice(&converted.to_le_bytes());
    }
    Tensor::from_raw(source.shape().clone(), DType::F16, Device::Cpu, bytes)
}

pub fn load_hyper_connection(
    ctx: &CudaContext,
    reader: &mut CheckpointReader,
    prefix: &str,
    injection: bool,
    profile: PrecisionProfile,
) -> Result<HyperConnectionWeights> {
    let mut take =
        |suffix: &str| load_tensor(ctx, reader, &format!("{prefix}.{suffix}.weight"), profile);
    let result = HyperConnectionWeights {
        norm: take("hc_norm")?.reshape(vec![4, 2048])?,
        down: take("input_mix_weight_down")?,
        up: take("input_mix_weight_up")?,
        injection: if injection {
            Some(take("block_inject_weight")?)
        } else {
            None
        },
    };
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    fn deployment_conversion_is_explicit_and_rejects_overflow() {
        let values = [
            bf16::from_f32(-1.5),
            bf16::from_bits(1),
            bf16::NEG_ZERO,
            bf16::from_f32(65504.0),
        ];
        let source = Tensor::from_bf16(vec![2, 2], &values).unwrap();
        let bf = convert_source(source.clone(), PrecisionProfile::Bf16).unwrap();
        assert_eq!(bf.storage().as_cpu(), source.storage().as_cpu());
        // Last BF16 value rounds to 65536, which does not fit FP16.
        assert!(convert_source(source, PrecisionProfile::Fp16).is_err());
        let source = Tensor::from_bf16(vec![3], &values[..3]).unwrap();
        let fp = convert_source(source, PrecisionProfile::Fp16).unwrap();
        assert_eq!(fp.dtype(), DType::F16);
        assert_eq!(fp.as_f16().unwrap()[0], f16::from_f32(-1.5));
        assert_eq!(fp.as_f16().unwrap()[1].to_bits(), 0);
        assert_eq!(fp.as_f16().unwrap()[2].to_bits(), 0x8000);
        for profile in [PrecisionProfile::Bf16, PrecisionProfile::Fp16] {
            assert!(convert_source(Tensor::from_f32(vec![1], &[1.0]).unwrap(), profile).is_err());
            assert!(
                convert_source(Tensor::from_bf16(vec![1], &[bf16::NAN]).unwrap(), profile).is_err()
            );
        }
    }
}

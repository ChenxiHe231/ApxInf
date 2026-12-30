//! Bounded host staging of checkpoint NVFP4 experts into resident layer storage.
//! Packing changes byte positions only; it never dequantizes or rescales them.

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::transfers::{copy_cpu_rows_to_cuda_on_stream, to_cuda_on_stream};
use apxinf_cuda_new::CudaContext;
use apxinf_cuda_new::{prepare_expert_fc1, prepare_expert_scales, EdgeNvfp4MoeWeights};

use super::{config::Qwen4Config, loader::CheckpointReader};

const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 512;
const EXPERTS: usize = 256;

struct Projection {
    weight: Tensor,
    scales: Tensor,
    alpha: f32,
    input_scale: f32,
}

impl Projection {
    fn take(
        take: &mut impl FnMut(&str) -> Result<Tensor>,
        prefix: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Self> {
        let weight = take(&format!("{prefix}.weight"))?;
        let scales = take(&format!("{prefix}.weight_scale"))?;
        check_host(&weight, DType::E2M1Pair, &[rows, columns / 2])?;
        check_host(&scales, DType::F8E4M3, &[rows, columns / 16])?;
        let mut scalar = |name: &str| -> Result<f32> {
            let tensor = take(&format!("{prefix}.{name}"))?;
            check_host(&tensor, DType::F32, &[])?;
            let value = tensor.as_f32()?[0];
            if !value.is_finite() || value <= 0.0 {
                return Err(invalid(format!(
                    "{prefix}.{name} must be finite and positive"
                )));
            }
            Ok(value)
        };
        Ok(Self {
            weight,
            scales,
            alpha: scalar("weight_scale_2")?,
            input_scale: scalar("input_scale")?,
        })
    }
}

struct PackedExpert {
    fc1_weight: Vec<u8>,
    fc1_scales: Vec<u8>,
    fc2_weight: Tensor,
    fc2_scales: Vec<u8>,
    fc1_alpha: f32,
    input_scale: f32,
    fc2_alpha: f32,
    down_input_scale: f32,
}

impl PackedExpert {
    fn take(take: &mut impl FnMut(&str) -> Result<Tensor>, prefix: &str) -> Result<Self> {
        let gate = Projection::take(take, &format!("{prefix}.gate_proj"), INTERMEDIATE, HIDDEN)?;
        let up = Projection::take(take, &format!("{prefix}.up_proj"), INTERMEDIATE, HIDDEN)?;
        let down = Projection::take(take, &format!("{prefix}.down_proj"), HIDDEN, INTERMEDIATE)?;
        // The pinned checkpoint has equal gate/up global scales in every expert.
        // Reject a different quantization recipe rather than rounding FP8 bytes
        // under a shared alpha or silently replacing W4A4 with weight-only math.
        if gate.alpha.to_bits() != up.alpha.to_bits()
            || gate.input_scale.to_bits() != up.input_scale.to_bits()
        {
            return Err(invalid(format!("{prefix}: gate/up global scales differ")));
        }
        let interleaved_scales = prepare_expert_fc1(
            bytes(&gate.scales)?,
            bytes(&up.scales)?,
            INTERMEDIATE,
            HIDDEN / 16,
        )?;
        Ok(Self {
            fc1_weight: prepare_expert_fc1(
                bytes(&gate.weight)?,
                bytes(&up.weight)?,
                INTERMEDIATE,
                HIDDEN / 2,
            )?,
            fc1_scales: prepare_expert_scales(&interleaved_scales, 2 * INTERMEDIATE, HIDDEN / 16)?
                .0,
            fc2_scales: prepare_expert_scales(bytes(&down.scales)?, HIDDEN, INTERMEDIATE / 16)?.0,
            fc2_weight: down.weight,
            fc1_alpha: gate.alpha,
            input_scale: gate.input_scale,
            fc2_alpha: down.alpha,
            down_input_scale: down.input_scale,
        })
    }
}

/// One layer's four resident byte arrays and per-expert F32 calibration arrays.
/// BF16 and FP16 execution profiles share these exact storage representations.
pub struct Nvfp4Experts {
    fc1_weight: Tensor,
    fc1_scales: Tensor,
    fc2_weight: Tensor,
    fc2_scales: Tensor,
    fc1_alpha: Tensor,
    input_global_scale: Tensor,
    fc2_alpha: Tensor,
    down_input_scale: Tensor,
}

impl Nvfp4Experts {
    pub fn load(
        ctx: &CudaContext,
        config: &Qwen4Config,
        reader: &mut CheckpointReader,
        layer: usize,
    ) -> Result<Self> {
        config.validate()?;
        if layer >= config.text_config.num_hidden_layers {
            return Err(invalid("target expert layer is outside the checkpoint"));
        }
        Self::load_from(ctx, &mut |name| reader.take(name), layer)
    }

    fn load_from(
        ctx: &CudaContext,
        take: &mut impl FnMut(&str) -> Result<Tensor>,
        layer: usize,
    ) -> Result<Self> {
        // Flatten only the preparation views. Backend consumers retain the
        // documented rank-3 weight and rank-6 scale representations below.
        let fc1_weight = ctx.allocate_output(
            vec![EXPERTS, 2 * INTERMEDIATE * HIDDEN / 2].into(),
            DType::E2M1Pair,
        )?;
        let fc2_weight = ctx.allocate_output(
            vec![EXPERTS, HIDDEN * INTERMEDIATE / 2].into(),
            DType::E2M1Pair,
        )?;
        let fc1_scales = ctx.allocate_output(
            vec![EXPERTS, 2 * INTERMEDIATE * HIDDEN / 16].into(),
            DType::F8E4M3,
        )?;
        let fc2_scales = ctx.allocate_output(
            vec![EXPERTS, HIDDEN * INTERMEDIATE / 16].into(),
            DType::F8E4M3,
        )?;
        let mut a1 = Vec::with_capacity(EXPERTS);
        let mut a2 = Vec::with_capacity(EXPERTS);
        let mut input = Vec::with_capacity(EXPERTS);
        let mut down_input = Vec::with_capacity(EXPERTS);
        for expert in 0..EXPERTS {
            let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
            let packed = PackedExpert::take(take, &prefix)?;
            let upload = |data: Vec<u8>, dtype, destination: &Tensor| -> Result<()> {
                let host = Tensor::from_raw(vec![1, data.len()].into(), dtype, Device::Cpu, data)?;
                copy_cpu_rows_to_cuda_on_stream(ctx, host, destination, expert)
            };
            upload(packed.fc1_weight, DType::E2M1Pair, &fc1_weight)?;
            upload(packed.fc1_scales, DType::F8E4M3, &fc1_scales)?;
            copy_cpu_rows_to_cuda_on_stream(
                ctx,
                packed
                    .fc2_weight
                    .reshape(vec![1, HIDDEN * INTERMEDIATE / 2])?,
                &fc2_weight,
                expert,
            )?;
            upload(packed.fc2_scales, DType::F8E4M3, &fc2_scales)?;
            a1.push(packed.fc1_alpha);
            a2.push(packed.fc2_alpha);
            input.push(packed.input_scale);
            down_input.push(packed.down_input_scale);
        }
        let scalars =
            |values: Vec<f32>| to_cuda_on_stream(ctx, Tensor::from_f32(vec![EXPERTS], &values)?);
        Ok(Self {
            fc1_weight: fc1_weight.reshape(vec![EXPERTS, 2 * INTERMEDIATE, HIDDEN / 2])?,
            fc2_weight: fc2_weight.reshape(vec![EXPERTS, HIDDEN, INTERMEDIATE / 2])?,
            fc1_scales: fc1_scales.reshape(vec![
                EXPERTS,
                2 * INTERMEDIATE / 128,
                HIDDEN / 64,
                32,
                4,
                4,
            ])?,
            fc2_scales: fc2_scales.reshape(vec![
                EXPERTS,
                HIDDEN / 128,
                INTERMEDIATE / 64,
                32,
                4,
                4,
            ])?,
            fc1_alpha: scalars(a1)?,
            fc2_alpha: scalars(a2)?,
            input_global_scale: scalars(input)?,
            down_input_scale: scalars(down_input)?,
        })
    }

    pub fn weights(&self) -> EdgeNvfp4MoeWeights<'_> {
        EdgeNvfp4MoeWeights {
            fc1_weight: &self.fc1_weight,
            fc1_scales: &self.fc1_scales,
            fc1_alpha: &self.fc1_alpha,
            input_global_scale: &self.input_global_scale,
            fc2_weight: &self.fc2_weight,
            fc2_scales: &self.fc2_scales,
            fc2_alpha: &self.fc2_alpha,
            down_input_scale: &self.down_input_scale,
        }
    }
}

fn bytes(tensor: &Tensor) -> Result<&[u8]> {
    tensor
        .storage()
        .as_cpu()
        .ok_or_else(|| invalid("expert source must be on CPU"))
}

fn check_host(tensor: &Tensor, dtype: DType, shape: &[usize]) -> Result<()> {
    if tensor.device() != Device::Cpu || tensor.dtype() != dtype || tensor.shape().dims() != shape {
        return Err(invalid(format!(
            "expected CPU {dtype} {shape:?}, got {:?} {} {:?}",
            tensor.device(),
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(format!("Qwen4 NVFP4: {}", message.into()))
}

#[cfg(test)]
mod tests;

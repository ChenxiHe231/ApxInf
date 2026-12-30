//! Header validation and one-tensor-at-a-time native host loading.
//!
//! The device weight owner consumes each tensor before requesting the next;
//! this reader never materializes the whole PLE table or checkpoint at once.

use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_loader::safetensors::NativeSafetensorsReader;

use super::config::Qwen4Config;
use super::weights::{
    expected_text_and_mtp_weights, is_visual_weight, CheckpointDType, WeightSpec,
};

pub struct CheckpointReader {
    reader: NativeSafetensorsReader,
    remaining: HashMap<String, WeightSpec>,
    expected_payload_bytes: usize,
}

impl CheckpointReader {
    /// Check all text/MTP names, source dtypes, physical shapes and byte lengths
    /// before copying any payload. Vision tensors are outside this text port.
    pub fn open(config: &Qwen4Config, path: &Path) -> Result<Self> {
        let reader = NativeSafetensorsReader::open_path(path).map_err(invalid)?;
        let specs = expected_text_and_mtp_weights(config)?;
        let count = specs.len();
        let remaining: HashMap<_, _> = specs
            .into_iter()
            .map(|spec| (spec.name.clone(), spec))
            .collect();
        if remaining.len() != count {
            return Err(invalid("duplicate weight manifest entry"));
        }
        for name in reader.tensor_names() {
            if !remaining.contains_key(name) && !is_visual_weight(name) {
                return Err(invalid(format!("unexpected checkpoint tensor {name}")));
            }
        }
        let mut expected_payload_bytes = 0usize;
        for spec in remaining.values() {
            let metadata = reader
                .tensor_metadata(&spec.name)
                .ok_or_else(|| invalid(format!("missing checkpoint tensor {}", spec.name)))?;
            if metadata.dtype != native_dtype(spec.dtype)
                || metadata.shape != spec.shape
                || metadata.byte_len != spec.payload_bytes()?
            {
                return Err(invalid(format!(
                    "tensor {}: expected {:?} {:?}, found {:?} {:?} ({} bytes)",
                    spec.name,
                    spec.dtype,
                    spec.shape,
                    metadata.dtype,
                    metadata.shape,
                    metadata.byte_len
                )));
            }
            expected_payload_bytes = expected_payload_bytes
                .checked_add(metadata.byte_len)
                .ok_or_else(|| invalid("checkpoint payload byte count overflow"))?;
        }
        Ok(Self {
            reader,
            remaining,
            expected_payload_bytes,
        })
    }

    pub fn expected_payload_bytes(&self) -> usize {
        self.expected_payload_bytes
    }

    pub fn payload_bytes_copied(&self) -> usize {
        self.reader.payload_bytes_copied()
    }

    /// A tensor may be consumed only once. A failed read does not consume it.
    pub fn take(&mut self, name: &str) -> Result<Tensor> {
        if !self.remaining.contains_key(name) {
            return Err(invalid(format!(
                "tensor requested twice or outside manifest: {name}"
            )));
        }
        let tensor = self.reader.load_tensor(name).map_err(invalid)?;
        self.remaining.remove(name);
        Ok(tensor)
    }

    pub fn finish(self) -> Result<usize> {
        if !self.remaining.is_empty() {
            let mut names: Vec<_> = self.remaining.into_keys().collect();
            names.sort();
            let count = names.len();
            names.truncate(8);
            return Err(invalid(format!(
                "{count} unconsumed tensors, including {}",
                names.join(", ")
            )));
        }
        let copied = self.reader.payload_bytes_copied();
        if copied != self.expected_payload_bytes {
            return Err(invalid(format!(
                "copied {copied} bytes, expected {}",
                self.expected_payload_bytes
            )));
        }
        Ok(copied)
    }
}

fn native_dtype(dtype: CheckpointDType) -> DType {
    match dtype {
        CheckpointDType::Bf16 => DType::BF16,
        CheckpointDType::F32 => DType::F32,
        CheckpointDType::Fp8E4m3 => DType::F8E4M3,
        CheckpointDType::U8 => DType::E2M1Pair,
        CheckpointDType::I64 => DType::I64,
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(format!("Qwen4 checkpoint: {}", message.into()))
}

//! Explicit read-only diagnostics, outside request/performance timing. This
//! never performs model mathematics, captures graphs, prepares or tunes kernels.
//! Only published cache prefixes are inspected; capacity tails are unwritten.
use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::{
    transfers::{matrix_rows, to_cpu},
    CudaContext,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{attention::AttentionCache, qsa_indexer::IndexerCache};

#[derive(Debug, Serialize)]
pub struct AuditedTensor {
    pub name: String,
    pub dtype: String,
    pub elements: usize,
    pub sha256: String,
}

#[derive(Debug, Serialize)]
pub struct AuditedCache {
    pub name: String,
    pub capacity: usize,
    pub position: usize,
    pub completed_index_groups: usize,
}

#[derive(Default, Debug, Serialize)]
pub struct StateAuditReport {
    pub tensors: Vec<AuditedTensor>,
    pub caches: Vec<AuditedCache>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct CacheRanges {
    pub value_start: usize,
    pub rows: usize,
    pub compressed_rows: usize,
}

impl CacheRanges {
    pub fn new(capacity: usize, position: usize) -> Result<Self> {
        if !(1..=33792).contains(&capacity) || position > capacity {
            return Err(Error::Contract("invalid Qwen4 cache audit range"));
        }
        Ok(Self {
            value_start: capacity.div_ceil(128) * 128,
            rows: position,
            compressed_rows: position / 4,
        })
    }
}

pub struct StateAudit<'a> {
    context: &'a CudaContext,
    report: StateAuditReport,
}

impl<'a> StateAudit<'a> {
    /// Synchronize before diagnostic reads; model/request execution must be
    /// serialized with this explicit inspection, as with all family text IO.
    pub fn new(context: &'a CudaContext) -> Result<Self> {
        context.synchronize().map_err(Error::Cuda)?;
        Ok(Self {
            context,
            report: StateAuditReport::default(),
        })
    }

    fn host(&self, tensor: &Tensor) -> Result<Tensor> {
        if tensor.device() != Device::Cuda(self.context.device_id()) || tensor.numel() == 0 {
            return Err(Error::Contract(
                "Qwen4 audit requires nonempty device state",
            ));
        }
        to_cpu(tensor)
    }

    fn record(&mut self, name: &str, tensor: &Tensor, host: &Tensor) {
        self.report.tensors.push(AuditedTensor {
            name: name.into(),
            dtype: format!("{:?}", tensor.dtype()),
            elements: tensor.numel(),
            sha256: format!(
                "{:x}",
                Sha256::digest(host.storage().as_cpu().expect("audited host storage"))
            ),
        });
    }

    pub fn floating(&mut self, name: &str, tensor: &Tensor) -> Result<()> {
        let host = self.host(tensor)?;
        let bad = match host.dtype() {
            DType::F32 => host.as_f32()?.iter().position(|v| !v.is_finite()),
            DType::F16 => host.as_f16()?.iter().position(|v| !v.is_finite()),
            DType::BF16 => host.as_bf16()?.iter().position(|v| !v.is_finite()),
            _ => {
                return Err(Error::Contract(
                    "Qwen4 floating audit requires BF16/FP16/FP32",
                ))
            }
        };
        if let Some(index) = bad {
            return Err(Error::Other(format!(
                "Qwen4 non-finite effective state {name}[{index}]"
            )));
        }
        self.record(name, tensor, &host);
        Ok(())
    }

    pub fn lexical(&mut self, name: &str, tensor: &Tensor) -> Result<()> {
        if tensor.dtype() != DType::I32 || tensor.shape().dims() != [2] {
            return Err(Error::Contract("Qwen4 lexical audit requires two I32 IDs"));
        }
        let host = self.host(tensor)?;
        if host.as_i32()?.iter().any(|&id| !(0..248320).contains(&id)) {
            return Err(Error::Other(format!(
                "Qwen4 invalid effective lexical state {name}"
            )));
        }
        self.record(name, tensor, &host);
        Ok(())
    }

    pub fn zero_flags(&mut self, name: &str, tensor: &Tensor) -> Result<()> {
        if tensor.dtype() != DType::I32 {
            return Err(Error::Contract("Qwen4 status audit requires I32 flags"));
        }
        let host = self.host(tensor)?;
        if host.as_i32()?.iter().any(|&flag| flag != 0) {
            return Err(Error::Other(format!(
                "Qwen4 effective state flags are set: {name}"
            )));
        }
        self.record(name, tensor, &host);
        Ok(())
    }

    pub fn attention(
        &mut self,
        name: &str,
        main: &AttentionCache,
        indexer: &IndexerCache,
        position: usize,
    ) -> Result<()> {
        let capacity = main.capacity();
        let range = CacheRanges::new(capacity, position)?;
        let dtype = main.pool.dtype();
        if indexer.capacity() != capacity
            || !matches!(dtype, DType::BF16 | DType::F16)
            || indexer.raw.dtype() != dtype
            || indexer.compressed.dtype() != dtype
        {
            return Err(Error::Contract(
                "Qwen4 cache audit profile/capacity differs",
            ));
        }
        self.report.caches.push(AuditedCache {
            name: name.into(),
            capacity,
            position,
            completed_index_groups: range.compressed_rows,
        });
        if range.rows != 0 {
            let rows = main.pool.reshape(vec![2 * range.value_start, 512])?;
            let keys = matrix_rows(self.context, &rows, 0, range.rows)?;
            let values = matrix_rows(self.context, &rows, range.value_start, range.rows)?;
            self.floating(&format!("{name}.keys"), &keys)?;
            self.floating(&format!("{name}.values"), &values)?;
            let raw = matrix_rows(self.context, &indexer.raw, 0, range.rows)?;
            self.floating(&format!("{name}.indexer_raw"), &raw)?;
        }
        if range.compressed_rows != 0 {
            let groups = matrix_rows(self.context, &indexer.compressed, 0, range.compressed_rows)?;
            self.floating(&format!("{name}.indexer_complete_groups"), &groups)?;
        }
        Ok(())
    }

    pub fn finish(self) -> StateAuditReport {
        self.report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranges_follow_physical_pages_and_complete_groups() {
        for capacity in [1_usize, 3, 4, 5, 127, 128, 129, 2052, 33792] {
            for position in [0, 1, 3, 4, 5, 127, 128, 129, 2051, 2052, 32768, 33792]
                .into_iter()
                .filter(|&n| n <= capacity)
            {
                let r = CacheRanges::new(capacity, position).unwrap();
                assert_eq!(r.rows, position);
                assert_eq!(r.compressed_rows * 4 + position % 4, position);
                assert_eq!(r.value_start % 128, 0);
                for token in [0, 127, 128, position.saturating_sub(1)]
                    .into_iter()
                    .filter(|&n| n < position)
                {
                    // The canonical page table has key pages0..N and value
                    // pagesN..2N. Read only each actual chronological token.
                    let page = capacity.div_ceil(128) + token / 128;
                    assert_eq!(r.value_start + token, page * 128 + token % 128);
                }
            }
        }
        for (capacity, position) in [(0, 0), (33793, 0), (128, 129)] {
            assert!(CacheRanges::new(capacity, position).is_err());
        }
    }
}

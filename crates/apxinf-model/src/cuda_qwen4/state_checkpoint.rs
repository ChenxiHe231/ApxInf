//! Fixed device copies for recurrent/PLE/lexical state. This deliberately does
//! not snapshot QSA KV or certify the caller's retained-prefix lineage.
use apxinf_core::{Device, Error, Result, Tensor};
use apxinf_cuda_new::{transfers::copy_cuda_to_cuda, CudaContext};

pub(super) struct StateCheckpoint {
    bindings: Vec<(Tensor, Tensor)>,
}
impl StateCheckpoint {
    pub fn saved_tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.bindings.iter().map(|(_, saved)| saved)
    }

    pub fn prepare(ctx: &CudaContext, canonical: &[Tensor]) -> Result<Self> {
        if canonical.is_empty()
            || canonical
                .iter()
                .any(|t| t.device() != Device::Cuda(ctx.device_id()) || t.numel() == 0)
        {
            return Err(Error::Contract("invalid Qwen4 checkpoint state bindings"));
        }
        let mut bindings = Vec::with_capacity(canonical.len());
        for source in canonical {
            let saved = ctx.allocate_output(source.shape().clone(), source.dtype())?;
            bindings.push((source.clone(), saved));
        }
        Ok(Self { bindings })
    }
    pub fn save(&self, ctx: &CudaContext) -> Result<()> {
        for (canonical, saved) in &self.bindings {
            copy_cuda_to_cuda(ctx, canonical, saved)?;
        }
        Ok(())
    }
    pub fn restore(&self, ctx: &CudaContext) -> Result<()> {
        for (canonical, saved) in &self.bindings {
            copy_cuda_to_cuda(ctx, saved, canonical)?;
        }
        Ok(())
    }
}

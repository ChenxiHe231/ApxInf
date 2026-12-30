//! Prepared exact-integer n-gram hashing. The token history is read-only;
//! every row's proposed next history is returned for transactional commit.
use crate::ffi::abi::{ngram_hash as abi, status};
use crate::ops::gemm::contracts::{invalid, tensor_storage};
use crate::transfers::to_cuda_on_stream;
use crate::{CudaBuffer, CudaContext};
use apxinf_core::{DType, Result, Tensor};

pub struct NgramHashConfig {
    pub token_vocab_size: u32,
    pub eos_token_id: u32,
    pub heads_per_ngram: usize,
    pub multipliers: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub table_rows: usize,
}

impl NgramHashConfig {
    fn validate(&self) -> Result<()> {
        let n = self.multipliers.len();
        if !(2..=8).contains(&n)
            || !(1..=16).contains(&self.heads_per_ngram)
            || self.token_vocab_size < 2
            || self.token_vocab_size > i32::MAX as u32
            || self.eos_token_id >= self.token_vocab_size
            || self.vocab_sizes.len() != (n - 1) * self.heads_per_ngram
            || self.offsets.len() != self.vocab_sizes.len()
            || self.table_rows == 0
            || self.table_rows > i32::MAX as usize
        {
            return Err(invalid("invalid prepared ngram hash geometry"));
        }
        let multiplier_max = i64::MAX / i64::from(self.token_vocab_size - 1);
        if self
            .multipliers
            .iter()
            .any(|&m| m <= 0 || m > multiplier_max)
        {
            return Err(invalid(
                "ngram hash multiplication can overflow signed INT64",
            ));
        }
        let mut end = 0i64;
        for (&vocab, &offset) in self.vocab_sizes.iter().zip(&self.offsets) {
            if vocab <= 0 || offset != end {
                return Err(invalid(
                    "ngram hash tables must be positive, contiguous head vocabularies",
                ));
            }
            end = end
                .checked_add(vocab)
                .ok_or_else(|| invalid("ngram hash vocabulary sum overflow"))?;
        }
        if end > self.table_rows as i64 {
            return Err(invalid("ngram head vocabulary exceeds embedding table"));
        }
        Ok(())
    }
}

/// Immutable metadata uploaded at preparation time, outside capture. Device
/// tensors stay private so safe callers cannot mutate validated divisors,
/// multipliers or offsets while a phase/Graph still uses them.
pub struct PreparedNgramHash {
    config: NgramHashConfig,
    multipliers: Tensor,
    vocab_sizes: Tensor,
    offsets: Tensor,
}

impl PreparedNgramHash {
    pub fn new(ctx: &CudaContext, config: NgramHashConfig) -> Result<Self> {
        config.validate()?;
        let upload = |v: &[i64]| to_cuda_on_stream(ctx, Tensor::from_i64(vec![v.len()], v)?);
        let multipliers = upload(&config.multipliers)?;
        let vocab_sizes = upload(&config.vocab_sizes)?;
        let offsets = upload(&config.offsets)?;
        Ok(Self {
            config,
            multipliers,
            vocab_sizes,
            offsets,
        })
    }

    pub fn context_len(&self) -> usize {
        self.config.multipliers.len() - 1
    }
    pub fn heads(&self) -> usize {
        self.config.vocab_sizes.len()
    }
}

pub struct NgramHashArgs<'a> {
    pub prepared: &'a PreparedNgramHash,
    /// I32 `[tokens]`. Values outside the prepared vocabulary set error bit 0
    /// and are replaced by EOS solely to keep the device path memory-safe.
    pub tokens: &'a Tensor,
    /// I32 `[ngram_size - 1]`, oldest first; initial history is EOS-filled.
    pub previous_context: &'a Tensor,
    /// I32 `[tokens, heads]` global embedding rows.
    pub indices: &'a Tensor,
    /// I32 `[tokens, ngram_size - 1]`, oldest first. The caller commits the
    /// accepted row on GPU; enqueue never overwrites previous_context.
    pub context_after: &'a Tensor,
    /// I32 `[1]` request accumulator, initialized to zero by the caller before
    /// the request. Enqueue only sets error bits, so later valid chunks cannot
    /// erase an earlier failure. Check at the public completion boundary.
    pub error_flags: &'a Tensor,
}

/// Exact signed-INT64 multiply/XOR/modulo, with EOS segmentation and per-token
/// history proposals. There is no host transfer, allocation, tuning or JIT in
/// enqueue. Metadata must be prepared before phase capture.
pub fn ngram_hash(ctx: &CudaContext, args: NgramHashArgs<'_>) -> Result<()> {
    let meta = args.prepared;
    let count = args.tokens.shape().dims().first().copied().unwrap_or(0);
    if args.tokens.ndim() != 1 || count == 0 || count > i32::MAX as usize / meta.heads() {
        return Err(invalid(
            "ngram hash requires a nonempty bounded token vector",
        ));
    }
    let input = tensor_storage(ctx, args.tokens, DType::I32, &[count])?;
    let previous = tensor_storage(
        ctx,
        args.previous_context,
        DType::I32,
        &[meta.context_len()],
    )?;
    let multiplier = tensor_storage(
        ctx,
        &meta.multipliers,
        DType::I64,
        &[meta.context_len() + 1],
    )?;
    let vocab = tensor_storage(ctx, &meta.vocab_sizes, DType::I64, &[meta.heads()])?;
    let offset = tensor_storage(ctx, &meta.offsets, DType::I64, &[meta.heads()])?;
    let indices = tensor_storage(ctx, args.indices, DType::I32, &[count, meta.heads()])?;
    let after = tensor_storage(
        ctx,
        args.context_after,
        DType::I32,
        &[count, meta.context_len()],
    )?;
    let flags = tensor_storage(ctx, args.error_flags, DType::I32, &[1])?;
    let reads = [
        (&input, args.tokens.size_in_bytes()),
        (&previous, args.previous_context.size_in_bytes()),
        (&multiplier, meta.multipliers.size_in_bytes()),
        (&vocab, meta.vocab_sizes.size_in_bytes()),
        (&offset, meta.offsets.size_in_bytes()),
    ];
    let writes = [
        (&indices, args.indices.size_in_bytes()),
        (&after, args.context_after.size_in_bytes()),
        (&flags, 4),
    ];
    let overlaps = |a: &CudaBuffer, a_size: usize, b: &CudaBuffer, b_size: usize| -> Result<bool> {
        let (a, b) = (a.ptr() as usize, b.ptr() as usize);
        let ae = a
            .checked_add(a_size)
            .ok_or_else(|| invalid("ngram hash address overflow"))?;
        let be = b
            .checked_add(b_size)
            .ok_or_else(|| invalid("ngram hash address overflow"))?;
        Ok(a < be && b < ae)
    };
    for (i, &(out, out_bytes)) in writes.iter().enumerate() {
        for &(input, input_bytes) in reads.iter().chain(writes[..i].iter()) {
            if overlaps(out, out_bytes, input, input_bytes)? {
                return Err(invalid(
                    "ngram hash output overlaps input or another output",
                ));
            }
        }
    }
    let config = &meta.config;
    let spec = abi::Spec {
        version: abi::SPEC_VERSION,
        ngram_size: config.multipliers.len() as u32,
        heads_per_ngram: config.heads_per_ngram as u32,
        token_vocab_size: config.token_vocab_size,
        eos_token_id: config.eos_token_id as i32,
        reserved: 0,
        tokens: count as i64,
        table_rows: config.table_rows as i64,
    };
    let bindings = abi::Bindings {
        tokens: input.ptr().cast(),
        previous_context: previous.ptr().cast(),
        multipliers: multiplier.ptr().cast(),
        vocab_sizes: vocab.ptr().cast(),
        offsets: offset.ptr().cast(),
        indices: indices.ptr().cast(),
        context_after: after.ptr().cast(),
        error_flags: flags.ptr().cast(),
        stream: ctx.stream().handle(),
    };
    unsafe {
        status::check(abi::apxinf_ngram_hash_launch(
            ctx.runtime(),
            &spec,
            &bindings,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> NgramHashConfig {
        NgramHashConfig {
            token_vocab_size: 128,
            eos_token_id: 127,
            heads_per_ngram: 1,
            multipliers: vec![(1i64 << 53) + 1, 17, 31],
            vocab_sizes: vec![101, 103],
            offsets: vec![0, 101],
            table_rows: 256,
        }
    }
    #[test]
    fn metadata_preserves_integer_domain_and_rejects_unsafe_divisors_or_products() {
        config().validate().unwrap();
        let mut bad = config();
        bad.multipliers[0] = i64::MAX;
        assert!(bad.validate().is_err());
        let mut bad = config();
        bad.vocab_sizes[1] = 0;
        assert!(bad.validate().is_err());
        let mut bad = config();
        bad.offsets[1] = 100;
        assert!(bad.validate().is_err());
        let mut bad = config();
        bad.table_rows = 203;
        assert!(bad.validate().is_err());
        let mut bad = config();
        bad.eos_token_id = 128;
        assert!(bad.validate().is_err());
    }
}

use super::types::{CudaStream, Runtime};
pub(crate) const SPEC_VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub token_vocab_size: u32,
    pub eos_token_id: i32,
    pub reserved: u32,
    pub tokens: i64,
    pub table_rows: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub tokens: *const i32,
    pub previous_context: *const i32,
    pub multipliers: *const i64,
    pub vocab_sizes: *const i64,
    pub offsets: *const i64,
    pub indices: *mut i32,
    pub context_after: *mut i32,
    pub error_flags: *mut i32,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_ngram_hash_launch(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

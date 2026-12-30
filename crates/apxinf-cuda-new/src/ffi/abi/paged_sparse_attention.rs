use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

pub(crate) type Execution = *mut c_void;
pub(crate) const VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub rows: i64,
    pub capacity: i64,
    pub flat_pages: i64,
    pub pool_width: i64,
    pub row_offset: i64,
    pub scale: f32,
    pub reserved: u32,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub query: *const c_void,
    pub pool: *const c_void,
    pub pages: *const i32,
    pub indices: *const i32,
    pub position: *const i32,
    pub output: *mut c_void,
    pub checked_indices: *mut i32,
    pub lengths: *mut i32,
    pub partial_output: *mut f32,
    pub partial_stats: *mut f32,
    pub counters: *mut i32,
    pub error_flags: *mut i32,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_paged_sparse_attention_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
        output: *mut Execution,
    ) -> i32;
    pub(crate) fn apxinf_paged_sparse_attention_enqueue(execution: Execution) -> i32;
    pub(crate) fn apxinf_paged_sparse_attention_destroy(execution: Execution) -> i32;
}

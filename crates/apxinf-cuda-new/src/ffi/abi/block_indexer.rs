use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

pub(crate) const SPEC_VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub tokens: i64,
    pub capacity: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub projection: *const c_void,
    pub q_gamma: *const c_void,
    pub k_gamma: *const c_void,
    pub cos_sin: *const f32,
    pub position: *const i32,
    pub query: *mut c_void,
    pub raw_cache: *mut c_void,
    pub compressed_cache: *mut c_void,
    pub error_flags: *mut i32,
    pub stream: CudaStream,
}
#[repr(C)]
pub(crate) struct SelectSpec {
    pub version: u32,
    pub dtype: u32,
    pub rows: i64,
    pub capacity: i64,
    pub row_offset: i64,
    pub group_limit: i64,
}
#[repr(C)]
pub(crate) struct SelectBindings {
    pub query: *const c_void,
    pub compressed_cache: *const c_void,
    pub position: *const i32,
    pub scores: *mut f32,
    pub indices: *mut i32,
    pub error_flags: *mut i32,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_block_indexer_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
    pub(crate) fn apxinf_block_indexer_select(
        runtime: Runtime,
        spec: *const SelectSpec,
        bindings: *const SelectBindings,
    ) -> i32;
    pub(crate) fn apxinf_block_indexer_rank_source(
        runtime: Runtime,
        spec: *const SelectSpec,
        bindings: *const SelectBindings,
        dots: *const f32,
        prefix: i64,
    ) -> i32;
}

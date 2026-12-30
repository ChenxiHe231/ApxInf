use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

pub(crate) const VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub tokens: i64,
    pub capacity: i64,
    pub flat_pages: i64,
    pub pool_width: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub query_gate: *const c_void,
    pub key: *const c_void,
    pub value: *const c_void,
    pub q_gamma: *const c_void,
    pub k_gamma: *const c_void,
    pub cos_sin: *const f32,
    pub position: *const i32,
    pub pages: *const i32,
    pub query: *mut c_void,
    pub gate: *mut c_void,
    pub pool: *mut c_void,
    pub error_flags: *mut i32,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_paged_gated_qkv_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

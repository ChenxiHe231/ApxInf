use super::types::{CudaStream, Runtime};
use std::ffi::c_void;
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub tokens: u32,
    pub experts: u32,
    pub top_k: u32,
    pub hidden: u32,
    pub intermediate: u32,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub input: *const c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub gate_up_weight: *const c_void,
    pub down_weight: *const c_void,
    pub output: *mut c_void,
    pub error_flags: *mut i32,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_moe_dense_workspace_size(spec: *const Spec, bytes: *mut usize) -> i32;
    pub(crate) fn apxinf_moe_dense_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
        execution: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn apxinf_moe_dense_enqueue(execution: *mut c_void) -> i32;
    pub(crate) fn apxinf_moe_dense_destroy(execution: *mut c_void) -> i32;
}

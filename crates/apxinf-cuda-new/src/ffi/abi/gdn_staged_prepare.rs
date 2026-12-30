use super::types::{CudaStream, Runtime};
use std::ffi::c_void;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub tokens: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub qkv: *const c_void,
    pub conv_weight: *const c_void,
    pub history: *const c_void,
    pub a: *const c_void,
    pub b: *const c_void,
    pub a_log: *const c_void,
    pub dt_bias: *const c_void,
    pub query: *mut f32,
    pub key: *mut f32,
    pub value: *mut c_void,
    pub gate_log: *mut f32,
    pub beta: *mut f32,
    pub proposed_history: *mut c_void,
    pub stream: CudaStream,
}
#[repr(C)]
pub(crate) struct VerifyBindings {
    pub source: *const f32,
    pub query: *const f32,
    pub key: *const f32,
    pub value: *const c_void,
    pub gate_log: *const f32,
    pub beta: *const f32,
    pub state: *mut f32,
    pub output: *mut c_void,
    pub checkpoints: *mut f32,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_gdn_recurrent_verify_f32_qk(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const VerifyBindings,
    ) -> i32;
    pub(crate) fn apxinf_gdn_recurrent_scan_f32_qk(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const VerifyBindings,
    ) -> i32;
    pub(crate) fn apxinf_gdn_staged_prepare_source_order(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
    pub(crate) fn apxinf_gdn_staged_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

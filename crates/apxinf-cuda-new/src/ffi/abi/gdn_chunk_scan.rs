use super::types::{CudaStream, Runtime};
use std::ffi::c_void;
pub(crate) type Execution = *mut c_void;
pub(crate) const VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub tokens: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub query: *const f32,
    pub key: *const f32,
    pub value: *const c_void,
    pub gate_log: *const f32,
    pub beta: *const f32,
    pub source: *const f32,
    pub state: *mut f32,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: u64,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_gdn_chunk64_workspace_bytes(spec: *const Spec, bytes: *mut u64) -> i32;
    pub(crate) fn apxinf_gdn_chunk64_prepare(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
        output: *mut Execution,
    ) -> i32;
    pub(crate) fn apxinf_gdn_chunk64_enqueue(execution: Execution) -> i32;
    pub(crate) fn apxinf_gdn_chunk64_destroy(execution: Execution) -> i32;
}

use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

pub(crate) const SPEC_VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub operation: u32,
    pub dtype: u32,
    pub reserved: u32,
    pub tokens: i64,
    pub groups: i64,
    pub cols: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub input: *const c_void,
    pub auxiliary: *const c_void,
    pub weight: *const c_void,
    pub output: *mut c_void,
    pub stream: CudaStream,
    pub epsilon: f32,
    pub next_gamma: *const c_void,
    pub normalized_next: *mut c_void,
}
unsafe extern "C" {
    pub(crate) fn apxinf_grouped_mixer_launch(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

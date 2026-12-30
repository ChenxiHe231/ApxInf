use super::types::{CudaStream, Runtime};
use std::ffi::c_void;

pub(crate) const SPEC_VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub dtype: u32,
    pub tokens: i64,
    pub channels: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub input: *const c_void,
    pub history: *const c_void,
    pub weight: *const c_void,
    pub output: *mut c_void,
    pub stream: CudaStream,
}
unsafe extern "C" {
    pub(crate) fn apxinf_dilated_conv_launch(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

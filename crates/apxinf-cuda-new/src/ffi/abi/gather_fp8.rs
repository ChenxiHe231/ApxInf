use super::types::{CudaStream, Runtime};
use std::ffi::c_void;
pub(crate) const SPEC_VERSION: u32 = 1;
#[repr(C)]
pub(crate) struct Spec {
    pub version: u32,
    pub output_dtype: u32,
    pub rows: i64,
    pub cols: i64,
    pub table_rows: i64,
}
#[repr(C)]
pub(crate) struct Bindings {
    pub table: *const u8,
    pub ids: *const i32,
    pub output: *mut c_void,
    pub stream: CudaStream,
    pub scale: f32,
}
unsafe extern "C" {
    pub(crate) fn apxinf_fp8_embedding_launch(
        runtime: Runtime,
        spec: *const Spec,
        bindings: *const Bindings,
    ) -> i32;
}

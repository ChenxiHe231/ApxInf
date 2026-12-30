use apxinf_core::Result;

use super::cuda_contracts::{
    NormalizedAddShared, NormalizedCombine, NormalizedEdgeBf16Decode, NormalizedEdgeNvfp4,
    NormalizedNvfp4Experts, NormalizedRoute, NormalizedRouteTopk,
};
use crate::ffi::abi::{moe as abi, status};
use crate::CudaContext;

pub(crate) fn route(ctx: &CudaContext, normalized: NormalizedRoute) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_route_topk(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn edge_bf16_decode(
    ctx: &CudaContext,
    normalized: NormalizedEdgeBf16Decode,
) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_edge_bf16_decode(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn route_topk(ctx: &CudaContext, normalized: NormalizedRouteTopk) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_route_topk_only(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn route_topk_source_order(
    ctx: &CudaContext,
    normalized: NormalizedRouteTopk,
) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_route_topk_source_order(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn combine(ctx: &CudaContext, normalized: NormalizedCombine) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_combine(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn add_shared(ctx: &CudaContext, normalized: NormalizedAddShared) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_add_shared(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn nvfp4_experts(ctx: &CudaContext, normalized: NormalizedNvfp4Experts) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        status::check(abi::apxinf_moe_nvfp4_experts(
            ctx.runtime(),
            &normalized.spec,
            &normalized.bindings,
        ))
    }
}

pub(crate) fn edge_nvfp4(ctx: &CudaContext, normalized: NormalizedEdgeNvfp4) -> Result<()> {
    edge_nvfp4_scheduled(ctx, normalized, false)
}

pub(crate) fn edge_nvfp4_concurrent(ctx: &CudaContext, normalized: NormalizedEdgeNvfp4) -> Result<()> {
    edge_nvfp4_scheduled(ctx, normalized, true)
}

fn edge_nvfp4_scheduled(
    ctx: &CudaContext,
    normalized: NormalizedEdgeNvfp4,
    concurrent: bool,
) -> Result<()> {
    let _storage = &normalized.storage;
    crate::workspace::validate_capture_target(
        ctx.device_id(),
        normalized.bindings.stream as usize,
    )?;
    unsafe {
        let execute = if concurrent {
            abi::apxinf_moe_edge_nvfp4_concurrent
        } else {
            abi::apxinf_moe_edge_nvfp4
        };
        status::check(execute(ctx.runtime(), &normalized.spec, &normalized.bindings))
    }
}

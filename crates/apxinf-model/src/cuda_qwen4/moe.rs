//! GPU routing, explicit profile-rounded probabilities, routed W4A4 and shared
//! dense expert. The prepared backend owns private expert workspace/resources.
use super::{config::PrecisionProfile, device_weights::load_tensor, loader::CheckpointReader};
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::quantization::cast;
use apxinf_cuda_new::ops::{
    gemm, pointwise, routed_moe_route_topk_source_order, GemmArgs, GemmWeightLayout, PointwiseArgs,
    PointwiseSemantic, PreparedDenseRoutedMoe, PreparedDenseRoutedMoeArgs, RoutedMoeConfig,
    RoutedMoeRouteTopkArgs,
};
use apxinf_cuda_new::transfers::to_cuda_on_stream;
use apxinf_cuda_new::{
    grouped_mixer, CudaContext, EdgeNvfp4MoeWeights, GroupedMixerArgs, PreparedRoutedMoe,
    PreparedRoutedMoeArgs, PreparedSourceExactMultiMoe, SourceExactMoeWorkspace,
};

pub struct DenseWeights {
    pub router: Tensor,
    pub shared_gate: Tensor,
    pub shared_up: Tensor,
    pub shared_down: Tensor,
    pub shared_output_gate: Tensor,
}
impl DenseWeights {
    pub fn load(
        ctx: &CudaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        let mut take = |name: &str| load_tensor(ctx, reader, &format!("{prefix}.{name}"), profile);
        let result = Self {
            router: take("gate.weight")?,
            shared_gate: take("shared_expert.gate_proj.weight")?,
            shared_up: take("shared_expert.up_proj.weight")?,
            shared_down: take("shared_expert.down_proj.weight")?,
            shared_output_gate: take("shared_expert_gate.weight")?,
        };
        result.validate()?;
        Ok(result)
    }
    fn validate(&self) -> Result<DType> {
        let dt = self.router.dtype();
        if !matches!(dt, DType::BF16 | DType::F16) {
            return Err(Error::Contract("invalid MoE profile"));
        }
        for (value, shape) in [
            (&self.router, &[256, 2048][..]),
            (&self.shared_gate, &[512, 2048][..]),
            (&self.shared_up, &[512, 2048][..]),
            (&self.shared_down, &[2048, 512][..]),
            (&self.shared_output_gate, &[1, 2048][..]),
        ] {
            if value.dtype() != dt || value.shape().dims() != shape {
                return Err(Error::Contract("invalid dense MoE weight shape/dtype"));
            }
        }
        Ok(dt)
    }
}

enum ExpertBindings<'a> {
    Nvfp4(EdgeNvfp4MoeWeights<'a>, Option<&'a SourceExactMoeWorkspace>, bool),
    Dense {
        gate_up: &'a Tensor,
        down: &'a Tensor,
        flags: &'a Tensor,
    },
}
enum PreparedExperts {
    Nvfp4(PreparedRoutedMoe),
    Dense(PreparedDenseRoutedMoe),
}
pub struct MoeBuffers {
    pub(super) input: Tensor,
    logits: Tensor,
    pub expert_ids: Tensor,
    route_f32: Tensor,
    pub route_profile: Tensor,
    pub expert_weights: Tensor,
    pub routed: Tensor,
    routed_bus: Tensor,
    prepared: PreparedExperts,
    pub(super) multi: Option<PreparedSourceExactMultiMoe>,
    gate: Tensor,
    up: Tensor,
    activated: Tensor,
    shared_intermediate: Tensor,
    pub shared: Tensor,
    pub(super) shared_gate: Tensor,
    shared_gate_groups: Tensor,
    ones: Tensor,
    pub(super) sigmoid_gate: Tensor,
    output_bus: Tensor,
    pub output: Tensor,
    // Single-row source-exact decode binds raw route logits as expert weights
    // and rounds them inside the combine kernel, skipping both cast launches.
    fused_route: bool,
}
impl MoeBuffers {
    /// Point the routed output (and its bus view) at a multi-tile slice.
    pub(super) fn retarget_routed(&mut self, routed: Tensor) -> Result<()> {
        let dims = routed.shape().dims();
        if dims != self.routed.shape().dims() || routed.dtype() != self.routed.dtype() {
            return Err(Error::Contract("retargeted MoE routed shape/dtype mismatch"));
        }
        let rows = dims[0];
        self.routed_bus = routed.reshape(vec![rows, 1, 2048])?;
        self.routed = routed;
        Ok(())
    }
    /// Point the routed MoE input at a multi-tile slice (host descriptor only).
    pub(super) fn retarget_input(&mut self, input: Tensor) -> Result<()> {
        if input.shape().dims() != self.input.shape().dims() || input.dtype() != self.input.dtype()
        {
            return Err(Error::Contract("retargeted MoE input shape/dtype mismatch"));
        }
        self.input = input;
        Ok(())
    }
    /// Point the router outputs at multi-tile slices (host descriptor only).
    pub(super) fn retarget_route_outputs(&mut self, ids: Tensor, weights: Tensor) -> Result<()> {
        if ids.shape().dims() != self.expert_ids.shape().dims()
            || ids.dtype() != self.expert_ids.dtype()
            || weights.shape().dims() != self.expert_weights.shape().dims()
            || weights.dtype() != self.expert_weights.dtype()
        {
            return Err(Error::Contract(
                "retargeted MoE route outputs shape/dtype mismatch",
            ));
        }
        self.expert_ids = ids;
        self.expert_weights = weights;
        Ok(())
    }
    /// Point the shared expert outputs at multi-tile slices (host descriptor only).
    pub(super) fn retarget_shared(&mut self, shared: Tensor, shared_gate: Tensor) -> Result<()> {
        if shared.shape().dims() != self.shared.shape().dims()
            || shared.dtype() != self.shared.dtype()
            || shared_gate.shape().dims() != self.shared_gate.shape().dims()
            || shared_gate.dtype() != self.shared_gate.dtype()
        {
            return Err(Error::Contract(
                "retargeted MoE shared outputs shape/dtype mismatch",
            ));
        }
        let groups = shared_gate
            .clone()
            .reshape(vec![shared_gate.shape().dims()[0], 1, 1])?;
        self.shared = shared;
        self.shared_gate = shared_gate;
        self.shared_gate_groups = groups;
        Ok(())
    }
    pub(super) fn diagnostic_tensors(&self) -> Vec<(&'static str, Tensor)> {
        vec![
            ("router_logits", self.logits.clone()),
            ("expert_ids", self.expert_ids.clone()),
            ("expert_weights", self.expert_weights.clone()),
            ("routed", self.routed.clone()),
            ("shared", self.shared.clone()),
            ("shared_gate", self.shared_gate.clone()),
            ("output", self.output.clone()),
        ]
    }

    pub fn new(
        ctx: &CudaContext,
        input: &Tensor,
        experts: EdgeNvfp4MoeWeights<'_>,
    ) -> Result<Self> {
        Self::new_bound(ctx, input, ExpertBindings::Nvfp4(experts, None, false))
    }
    pub(super) fn new_source_exact(
        ctx: &CudaContext,
        input: &Tensor,
        experts: EdgeNvfp4MoeWeights<'_>,
        workspace: &SourceExactMoeWorkspace,
        verifier: bool,
    ) -> Result<Self> {
        Self::new_bound(ctx, input, ExpertBindings::Nvfp4(experts, Some(workspace), verifier))
    }

    /// Unquantized MTP experts use their canonical checkpoint stacks, with
    /// matching BF16/F16 computation and explicit source rounding.
    pub fn new_dense(
        ctx: &CudaContext,
        input: &Tensor,
        gate_up: &Tensor,
        down: &Tensor,
        flags: &Tensor,
    ) -> Result<Self> {
        Self::new_bound(
            ctx,
            input,
            ExpertBindings::Dense {
                gate_up,
                down,
                flags,
            },
        )
    }
    fn new_bound(ctx: &CudaContext, input: &Tensor, experts: ExpertBindings<'_>) -> Result<Self> {
        let shape = input.shape().dims();
        let dt = input.dtype();
        if shape.len() != 2
            || shape[1] != 2048
            || !(1..=32768).contains(&shape[0])
            || !matches!(dt, DType::BF16 | DType::F16)
        {
            return Err(Error::Contract("invalid MoE phase input"));
        }
        let rows = shape[0];
        let allocate = |cols, dt| ctx.allocate_output(vec![rows, cols].into(), dt);
        let ids = allocate(8, DType::I32)?;
        let probabilities = allocate(8, DType::F32)?;
        let route_f32 = allocate(8, DType::F32)?;
        let routed = allocate(2048, dt)?;
        let shared_gate = allocate(1, dt)?;
        let output = allocate(2048, dt)?;
        let fused_route = rows == 1 && matches!(&experts, ExpertBindings::Nvfp4(_, Some(_), false));
        let one_bits: u16 = if dt == DType::F16 { 0x3c00 } else { 0x3f80 };
        let ones_host = Tensor::from_raw(
            vec![rows, 1, 1].into(),
            dt,
            apxinf_core::Device::Cpu,
            (0..rows).flat_map(|_| one_bits.to_le_bytes()).collect(),
        )?;
        let (prepared, multi) = match experts {
            ExpertBindings::Nvfp4(experts, workspace, verifier) => {
                let weights_binding = if fused_route { &route_f32 } else { &probabilities };
                let multi = match workspace {
                    Some(workspace) if !verifier => Some(PreparedSourceExactMultiMoe::new(
                        ctx,
                        PreparedRoutedMoeArgs {
                            config: RoutedMoeConfig::new(256, 8),
                            intermediate: 512,
                            input,
                            expert_ids: &ids,
                            expert_weights: &probabilities,
                            weights: experts,
                            output: &routed,
                        },
                        workspace,
                    )?),
                    _ => None,
                };
                let args = PreparedRoutedMoeArgs {
                    config: RoutedMoeConfig::new(256, 8),
                    intermediate: 512,
                    input,
                    expert_ids: &ids,
                    expert_weights: weights_binding,
                    weights: experts,
                    output: &routed,
                };
                let prepared = match workspace {
                    Some(workspace) if verifier => {
                        PreparedRoutedMoe::new_source_exact_verifier(ctx, args, workspace)?
                    }
                    Some(workspace) => PreparedRoutedMoe::new_source_exact(ctx, args, workspace)?,
                    None => PreparedRoutedMoe::new_source_profile(ctx, args)?,
                };
                (PreparedExperts::Nvfp4(prepared), multi)
            }
            ExpertBindings::Dense {
                gate_up,
                down,
                flags,
            } => (
                PreparedExperts::Dense(PreparedDenseRoutedMoe::new(
                    ctx,
                    PreparedDenseRoutedMoeArgs {
                        config: RoutedMoeConfig::new(256, 8),
                        input,
                        expert_ids: &ids,
                        expert_weights: &probabilities,
                        gate_up_weight: gate_up,
                        down_weight: down,
                        output: &routed,
                        error_flags: flags,
                    },
                )?),
                None,
            ),
        };
        Ok(Self {
            input: input.clone(),
            logits: allocate(256, dt)?,
            expert_ids: ids,
            route_f32,
            route_profile: allocate(8, dt)?,
            expert_weights: probabilities,
            routed_bus: routed.reshape(vec![rows, 1, 2048])?,
            routed,
            prepared,
            multi,
            gate: allocate(512, dt)?,
            up: allocate(512, dt)?,
            activated: allocate(512, dt)?,
            shared_intermediate: allocate(512, dt)?,
            shared: allocate(2048, dt)?,
            shared_gate_groups: shared_gate.reshape(vec![rows, 1, 1])?,
            shared_gate,
            ones: to_cuda_on_stream(ctx, ones_host)?,
            sigmoid_gate: allocate(1, dt)?,
            output_bus: output.reshape(vec![rows, 1, 2048])?,
            output,
            fused_route,
        })
    }
}
fn project(ctx: &CudaContext, input: &Tensor, weight: &Tensor, output: &mut Tensor) -> Result<()> {
    let mut args = GemmArgs::new(input, weight, output);
    args.weight_layout = GemmWeightLayout::OutputMajor;
    gemm(ctx, args)
}
/// Router projection, top-k routing and explicit profile casts.
pub(super) fn prepare_inputs(
    ctx: &CudaContext,
    weights: &DenseWeights,
    buffers: &mut MoeBuffers,
) -> Result<()> {
    let input = &buffers.input;
    let dt = weights.validate()?;
    if input.dtype() != dt || input.shape().dims() != buffers.routed.shape().dims() {
        return Err(Error::Contract("invalid MoE input/profile"));
    }
    project(ctx, input, &weights.router, &mut buffers.logits)?;
    routed_moe_route_topk_source_order(
        ctx,
        RoutedMoeRouteTopkArgs {
            config: RoutedMoeConfig::new(256, 8),
            logits: &buffers.logits,
            expert_ids: &mut buffers.expert_ids,
            expert_weights: &mut buffers.route_f32,
        },
    )?;
    // Official router explicitly casts normalized FP32 top-k probabilities
    // back to logits dtype before applying them to the expert contribution.
    cast(ctx, &buffers.route_f32, &buffers.route_profile)?;
    cast(ctx, &buffers.route_profile, &buffers.expert_weights)?;
    Ok(())
}

/// Shared expert projections and its sigmoid output gate.
pub(super) fn prepare_shared(
    ctx: &CudaContext,
    weights: &DenseWeights,
    buffers: &mut MoeBuffers,
) -> Result<()> {
    let input = &buffers.input;
    let dt = weights.validate()?;
    if input.dtype() != dt || input.shape().dims() != buffers.routed.shape().dims() {
        return Err(Error::Contract("invalid MoE input/profile"));
    }
    project(ctx, input, &weights.shared_gate, &mut buffers.gate)?;
    project(ctx, input, &weights.shared_up, &mut buffers.up)?;
    grouped_mixer(
        ctx,
        GroupedMixerArgs::ScaledSiluMultiply {
            input: &buffers.gate,
            auxiliary: &buffers.up,
            groups: 1,
            output: &buffers.shared_intermediate,
        },
    )?;
    project(
        ctx,
        &buffers.shared_intermediate,
        &weights.shared_down,
        &mut buffers.shared,
    )?;
    project(
        ctx,
        input,
        &weights.shared_output_gate,
        &mut buffers.shared_gate,
    )?;
    Ok(())
}

/// Combine routed and shared expert outputs with the shared sigmoid gate.
pub(super) fn finish(ctx: &CudaContext, buffers: &mut MoeBuffers) -> Result<()> {
    grouped_mixer(
        ctx,
        GroupedMixerArgs::WriteWithSharedLogits {
            residual: &buffers.routed_bus,
            block: &buffers.shared,
            logits: &buffers.shared_gate,
            output: &buffers.output_bus,
        },
    )
}

/// Consume the input allocation bound by `MoeBuffers::new`. Callers update its
/// contents on the stream; a different allocation requires a new prepared phase.
pub fn forward(ctx: &CudaContext, weights: &DenseWeights, buffers: &mut MoeBuffers) -> Result<()> {
    let dt = weights.validate()?;
    if buffers.input.dtype() != dt
        || buffers.input.shape().dims() != buffers.routed.shape().dims()
    {
        return Err(Error::Contract("invalid MoE input/profile"));
    }
    // Single-row source-exact decode rounds the raw route logits inside the
    // combine kernel and fuses that combine with the shared-expert write, so
    // the shared projections are enqueued first and the fused experts call
    // writes `buffers.output` directly.
    if buffers.fused_route {
        // The router/route_topk chain plus the routed expert chain and the
        // shared-expert projections are independent given the same input and
        // write disjoint buffers; during graph capture fork them into parallel
        // branches (same host order, same arithmetic). The combine/shared write
        // then depends on both branches and is enqueued after the join.
        // Eager/preparation keeps the serial order.
        let captured = apxinf_cuda_new::capture_independent(
            ctx,
            buffers,
            |bufs| {
                apxinf_cuda_new::with_scratch_group(1, || {
                    project(ctx, &bufs.input, &weights.router, &mut bufs.logits)?;
                    routed_moe_route_topk_source_order(
                        ctx,
                        RoutedMoeRouteTopkArgs {
                            config: RoutedMoeConfig::new(256, 8),
                            logits: &bufs.logits,
                            expert_ids: &mut bufs.expert_ids,
                            expert_weights: &mut bufs.route_f32,
                        },
                    )?;
                    match &bufs.prepared {
                        PreparedExperts::Nvfp4(experts) => {
                            experts.enqueue_source_exact_decode_experts(ctx)
                        }
                        PreparedExperts::Dense(_) => Err(Error::Contract(
                            "fused MoE route requires source-exact NVFP4 experts",
                        )),
                    }
                })
            },
            |bufs| {
                apxinf_cuda_new::with_scratch_group(2, || {
                    project(ctx, &bufs.input, &weights.shared_gate, &mut bufs.gate)?;
                    project(ctx, &bufs.input, &weights.shared_up, &mut bufs.up)?;
                    grouped_mixer(
                        ctx,
                        GroupedMixerArgs::ScaledSiluMultiply {
                            input: &bufs.gate,
                            auxiliary: &bufs.up,
                            groups: 1,
                            output: &bufs.shared_intermediate,
                        },
                    )?;
                    project(
                        ctx,
                        &bufs.shared_intermediate,
                        &weights.shared_down,
                        &mut bufs.shared,
                    )?;
                    // The shared output gate only feeds the final combine, so
                    // keep it on the non-critical (shared-expert) branch.
                    project(
                        ctx,
                        &bufs.input,
                        &weights.shared_output_gate,
                        &mut bufs.shared_gate,
                    )?;
                    Ok::<(), Error>(())
                })
            },
        )?;
        if !captured {
            apxinf_cuda_new::with_scratch_group(1, || {
                project(ctx, &buffers.input, &weights.router, &mut buffers.logits)?;
                routed_moe_route_topk_source_order(
                    ctx,
                    RoutedMoeRouteTopkArgs {
                        config: RoutedMoeConfig::new(256, 8),
                        logits: &buffers.logits,
                        expert_ids: &mut buffers.expert_ids,
                        expert_weights: &mut buffers.route_f32,
                    },
                )?;
                match &buffers.prepared {
                    PreparedExperts::Nvfp4(experts) => {
                        experts.enqueue_source_exact_decode_experts(ctx)
                    }
                    PreparedExperts::Dense(_) => Err(Error::Contract(
                        "fused MoE route requires source-exact NVFP4 experts",
                    )),
                }
            })?;
            apxinf_cuda_new::with_scratch_group(2, || {
                project(ctx, &buffers.input, &weights.shared_gate, &mut buffers.gate)?;
                project(ctx, &buffers.input, &weights.shared_up, &mut buffers.up)?;
                grouped_mixer(
                    ctx,
                    GroupedMixerArgs::ScaledSiluMultiply {
                        input: &buffers.gate,
                        auxiliary: &buffers.up,
                        groups: 1,
                        output: &buffers.shared_intermediate,
                    },
                )?;
                project(
                    ctx,
                    &buffers.shared_intermediate,
                    &weights.shared_down,
                    &mut buffers.shared,
                )?;
                project(
                    ctx,
                    &buffers.input,
                    &weights.shared_output_gate,
                    &mut buffers.shared_gate,
                )?;
                Ok::<(), Error>(())
            })?;
        }
        return match &buffers.prepared {
            PreparedExperts::Nvfp4(experts) => {
                experts.enqueue_source_exact_decode_combine_shared_write(
                    ctx,
                    &buffers.shared,
                    &buffers.shared_gate,
                    &buffers.output,
                )
            }
            PreparedExperts::Dense(_) => Err(Error::Contract(
                "fused MoE route requires source-exact NVFP4 experts",
            )),
        };
    }
    prepare_inputs(ctx, weights, buffers)?;
    match &buffers.prepared {
        PreparedExperts::Nvfp4(experts) => experts.enqueue(ctx)?,
        PreparedExperts::Dense(experts) => experts.enqueue(ctx)?,
    }
    prepare_shared(ctx, weights, buffers)?;
    finish(ctx, buffers)
}

//! Text target connectivity. Runtime IO, position publication, Graph policy
//! and speculative snapshots belong to the family LLM runner.
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::ops::block_indexer::SourceBlockIndexerWorkspace;
use apxinf_cuda_new::ops::quantization::cast;
use apxinf_cuda_new::ops::{embedding_gather, gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{
    copy_cpu_to_cuda_on_stream, copy_cuda_columns, copy_cuda_to_cuda, matrix_rows,
    to_cuda_on_stream,
};
use apxinf_cuda_new::{CudaContext, SourceExactMoeWorkspace};

use super::{
    config::{PrecisionProfile, Qwen4Config},
    decoder::{LayerBindings, LayerPhase, LayerState},
    hyper_connection::{self, HyperConnectionBuffers},
    model_weights::TargetWeights,
    ple_lookup::PleLookupBuffers,
    state_checkpoint::StateCheckpoint,
};

struct TargetState {
    layers: Vec<Rc<LayerState>>,
    token_context: Tensor,
    initial_context: Tensor,
    flags: Tensor,
    zero_flag: Tensor,
}

pub struct Model {
    weights: Rc<TargetWeights>,
    state: Rc<TargetState>,
    profile: PrecisionProfile,
    capacity: usize,
    exact_moe_workspace: Option<SourceExactMoeWorkspace>,
    source_indexer: Option<Rc<SourceBlockIndexerWorkspace>>,
}

impl Model {
    pub(super) fn audit(
        &self,
        audit: &mut super::state_audit::StateAudit<'_>,
        position: usize,
    ) -> Result<()> {
        if position > self.capacity {
            return Err(Error::Contract(
                "Qwen4 audit position exceeds target capacity",
            ));
        }
        for (index, layer) in self.state.layers.iter().enumerate() {
            layer.audit(audit, &format!("target.layer{index}"), position)?;
        }
        audit.lexical("target.lexical", &self.state.token_context)?;
        audit.zero_flags("target.flags", &self.state.flags)
    }

    pub(super) fn enable_source_exact(&mut self, ctx: &CudaContext) -> Result<()> {
        self.exact_moe_workspace = Some(SourceExactMoeWorkspace::new(ctx)?);
        self.source_indexer = Some(Rc::new(SourceBlockIndexerWorkspace::new(ctx, self.capacity)?));
        Ok(())
    }

    pub fn new(
        ctx: &CudaContext,
        config: &Qwen4Config,
        weights: Rc<TargetWeights>,
        profile: PrecisionProfile,
        capacity: usize,
    ) -> Result<Self> {
        config.validate()?;
        let dt = profile.nonquantized_dtype();
        if !(1..=33792).contains(&capacity)
            || weights.layers.len() != 40
            || weights.embedding.shape().dims() != [248320, 2048]
            || weights.head.shape().dims() != [248320, 2048]
            || weights.embedding.dtype() != dt
            || weights.head.dtype() != dt
            || weights.head_int8.shape().dims() != [248320, 2048]
            || weights.head_int8.dtype() != DType::I8
            || weights.head_int8_scales.shape().dims() != [248320]
            || weights.head_int8_scales.dtype() != DType::F32
            || weights.final_mixer.validate()? != dt
        {
            return Err(Error::Contract(
                "invalid Qwen4 target weights/capacity/profile",
            ));
        }
        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            layers.push(LayerState::new(ctx, layer, capacity, profile)?);
        }
        // The official empty n-gram cache is EOS padded, not zero padded.
        let eos = config.text_config.eos_token_id as i32;
        let initial_context = to_cuda_on_stream(ctx, Tensor::from_i32(vec![2], &[eos, eos])?)?;
        let token_context = ctx.allocate_output(vec![2].into(), DType::I32)?;
        copy_cuda_to_cuda(ctx, &initial_context, &token_context)?;
        let zero_flag = to_cuda_on_stream(ctx, Tensor::from_i32(vec![1], &[0])?)?;
        let flags = ctx.allocate_output(vec![1].into(), DType::I32)?;
        copy_cuda_to_cuda(ctx, &zero_flag, &flags)?;
        Ok(Self {
            weights,
            state: Rc::new(TargetState {
                layers,
                token_context,
                initial_context,
                flags,
                zero_flag,
            }),
            profile,
            capacity,
            exact_moe_workspace: None,
            source_indexer: None,
        })
    }

    /// Invalidates old KV/index rows through the runner's separately reset
    /// position; recurrent state and both kinds of PLE history are reset here.
    pub fn reset(&self, ctx: &CudaContext) -> Result<()> {
        for layer in &self.state.layers {
            layer.reset(ctx)?;
        }
        copy_cuda_to_cuda(ctx, &self.state.initial_context, &self.state.token_context)?;
        copy_cuda_to_cuda(ctx, &self.state.zero_flag, &self.state.flags)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn prepare_prefix_checkpoint(&self, ctx: &CudaContext) -> Result<StateCheckpoint> {
        let mut tensors = vec![self.state.token_context.clone()];
        for layer in &self.state.layers {
            layer.checkpoint_tensors(&mut tensors);
        }
        StateCheckpoint::prepare(ctx, &tensors)
    }
}

/// Per-layer-independent storage for layer-major multi-tile prefill.
struct MultiTileBuffers {
    hidden: [Tensor; 2],
    tile_input: Tensor,
    tile_ids: Tensor,
    tile_weights: Tensor,
    tile_routed: Tensor,
    tile_shared: Tensor,
    tile_gate: Tensor,
    tile_emb: Tensor,
    after_attn: Tensor,
    inj: Tensor,
    positions: Tensor,
    /// Shared multi-tile attention input (attention HC read outputs) and the
    /// batched dense projection outputs (one layer runs at a time).
    attn_mixed: Tensor,
    attn_inj: Tensor,
    proj_qkv: Tensor,
    proj_key: Tensor,
    proj_val: Tensor,
    indexer_proj: Tensor,
}

impl MultiTileBuffers {
    fn new(
        ctx: &CudaContext,
        tiles: usize,
        rows: usize,
        dt: DType,
    ) -> Result<Self> {
        let total = tiles * rows;
        let alloc = |cols: usize, dtype: DType| {
            ctx.allocate_output(vec![total, cols].into(), dtype)
        };
        let hidden0 = alloc(8192, dt)?;
        let hidden1 = alloc(8192, dt)?;
        let position_host: Vec<i32> = (0..tiles).map(|t| (t * rows) as i32).collect();
        let positions = to_cuda_on_stream(
            ctx,
            Tensor::from_i32(vec![tiles, 1], &position_host)?,
        )?;
        Ok(Self {
            hidden: [hidden0, hidden1],
            tile_input: alloc(2048, dt)?,
            tile_ids: alloc(8, DType::I32)?,
            tile_weights: alloc(8, DType::F32)?,
            tile_routed: alloc(2048, dt)?,
            tile_shared: alloc(2048, dt)?,
            tile_gate: alloc(1, dt)?,
            tile_emb: alloc(2048, dt)?,
            after_attn: alloc(8192, dt)?,
            inj: alloc(4, dt)?,
            positions,
            attn_mixed: alloc(2048, dt)?,
            attn_inj: alloc(4, dt)?,
            proj_qkv: alloc(8192, dt)?,
            proj_key: alloc(512, dt)?,
            proj_val: alloc(512, dt)?,
            indexer_proj: alloc(640, dt)?,
        })
    }
}

/// Stable resources for one admitted row count. A runner may retain separate
/// one-token, chunk and verify phases over the same canonical state.
pub struct ModelPhase {
    weights: Rc<TargetWeights>,
    state: Rc<TargetState>,
    source_indexer: Option<Rc<SourceBlockIndexerWorkspace>>,
    /// Public input upload target, I32 `[rows]`.
    pub tokens: Tensor,
    /// Public position upload target, I32 `[1]`; never advanced by a layer.
    pub position: Tensor,
    embeddings: Tensor,
    bus_matrix: Tensor,
    ple: PleLookupBuffers,
    accepted_context: Tensor,
    prefix_contexts: Option<Vec<Tensor>>,
    layers: Vec<LayerPhase>,
    final_mixer: HyperConnectionBuffers,
    final_norm_prepared: bool,
    head_output: Tensor,
    /// F32 full logits, `[rows, vocab]`, without a host conversion or BF16 detour.
    pub logits: Tensor,
    /// Four-stream hidden before the final mixer, retained for MTP feedback.
    pub target_hidden: Tensor,
    multi: Option<MultiTileBuffers>,
}

impl ModelPhase {
    /// Explicit diagnostic views of completed prepared storage. The runner
    /// admits only phases executed by its current short diagnostic forward.
    /// This creates host descriptors, without transfers or inference work.
    pub(super) fn diagnostic_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = vec![
            ("embedding".to_owned(), self.embeddings.clone()),
            ("replicated_embedding".to_owned(), self.bus_matrix.clone()),
        ];
        tensors.extend(
            self.layers
                .iter()
                .enumerate()
                .map(|(index, layer)| (format!("decoder.{index}"), layer.output.clone())),
        );
        tensors.push(("final_mixed".to_owned(), self.final_mixer.mixed.clone()));
        tensors
    }

    pub(super) fn diagnostic_layer_tensors(&self, index: usize) -> Vec<(String, Tensor)> {
        let mut tensors = self.layers[index].diagnostic_details();
        if index == 1 {
            tensors.push(("lookup.indices".to_owned(), self.ple.diagnostic_indices()));
        }
        tensors
    }

    pub fn new(ctx: &CudaContext, model: &Model, cos_sin: &Tensor, rows: usize) -> Result<Self> {
        Self::prepare(ctx, model, cos_sin, rows, false)
    }
    /// Bounded target verification; publication may select any accepted prefix.
    pub fn new_verifier(
        ctx: &CudaContext,
        model: &Model,
        cos_sin: &Tensor,
        rows: usize,
    ) -> Result<Self> {
        Self::prepare(ctx, model, cos_sin, rows, true)
    }
    fn prepare(
        ctx: &CudaContext,
        model: &Model,
        cos_sin: &Tensor,
        rows: usize,
        verifier: bool,
    ) -> Result<Self> {
        if rows == 0
            || rows > 32768
            || (model.source_indexer.is_some() && rows > 128)
            || (verifier && rows > 8)
            || rows > model.capacity
            || cos_sin.shape().dims() != [model.capacity, 64]
            || cos_sin.dtype() != DType::F32
            || cos_sin.device() != Device::Cuda(ctx.device_id())
        {
            return Err(Error::Contract("invalid Qwen4 bound text phase"));
        }
        let dt = model.profile.nonquantized_dtype();
        let tokens = ctx.allocate_output(vec![rows].into(), DType::I32)?;
        let position = ctx.allocate_output(vec![1].into(), DType::I32)?;
        let embeddings = ctx.allocate_output(vec![rows, 2048].into(), dt)?;
        let bus_matrix = ctx.allocate_output(vec![rows, 8192].into(), dt)?;
        let bus = bus_matrix.reshape(vec![rows, 4, 2048])?;
        let ple = PleLookupBuffers::new(ctx, rows, model.profile)?;
        let accepted_context =
            matrix_rows(ctx, &ple.context_after, rows - 1, 1)?.reshape(vec![2])?;
        let prefix_contexts = if verifier {
            let mut contexts = Vec::with_capacity(rows - 1);
            for accepted in 1..rows {
                contexts
                    .push(matrix_rows(ctx, &ple.context_after, accepted - 1, 1)?.reshape(vec![2])?);
            }
            Some(contexts)
        } else {
            None
        };
        let mut previous = bus.clone();
        let mut pending_normalized: Option<Tensor> = None;
        let mut layers = Vec::with_capacity(model.weights.layers.len());
        for (index, (weights, state)) in model
            .weights
            .layers
            .iter()
            .zip(&model.state.layers)
            .enumerate()
        {
            let bindings = LayerBindings {
                input: &previous,
                cos_sin,
                position: &position,
                error_flags: &model.state.flags,
                ple_embeddings: if index == 1 { Some(&ple.embeddings) } else { None },
            };
            let weights = Rc::clone(weights);
            let state = Rc::clone(state);
            // The next layer's attention read consumes this layer's written
            // output, unless the next layer adds PLE to its input first. The
            // final layer feeds the final HC read mixer.
            let next_norm_gamma = if verifier {
                None
            } else if index + 1 == model.weights.layers.len() {
                Some(&model.weights.final_mixer.norm)
            } else {
                let next_layer = &model.weights.layers[index + 1];
                if next_layer.ple.is_some() {
                    None
                } else {
                    Some(&next_layer.attention_hc.norm)
                }
            };
            let layer = match &model.exact_moe_workspace {
                Some(workspace) if verifier => LayerPhase::new_source_exact(
                    ctx, weights, state, bindings, model.profile, verifier, workspace,
                )?,
                Some(workspace) => LayerPhase::new_fused(
                    ctx,
                    weights,
                    state,
                    bindings,
                    model.profile,
                    Some(workspace),
                    pending_normalized.as_ref(),
                    next_norm_gamma,
                )?,
                None if verifier => LayerPhase::new_verifier(ctx, weights, state, bindings, model.profile)?,
                None => LayerPhase::new_fused(
                    ctx,
                    weights,
                    state,
                    bindings,
                    model.profile,
                    None,
                    pending_normalized.as_ref(),
                    next_norm_gamma,
                )?,
            };
            pending_normalized = layer.output_norm().cloned();
            previous = layer.output.clone();
            layers.push(layer);
        }
        let final_norm_prepared = pending_normalized.is_some();
        let final_mixer = match pending_normalized.as_ref() {
            Some(normalized) => {
                HyperConnectionBuffers::prepare_adopting(ctx, rows, dt, normalized)?
            }
            None if verifier => HyperConnectionBuffers::new_verifier(ctx, rows, dt)?,
            None => HyperConnectionBuffers::new(ctx, rows, dt)?,
        };
        Ok(Self {
            weights: Rc::clone(&model.weights),
            state: Rc::clone(&model.state),
            source_indexer: model.source_indexer.clone(),
            tokens,
            position,
            embeddings,
            bus_matrix,
            ple,
            accepted_context,
            prefix_contexts,
            layers,
            final_mixer,
            final_norm_prepared,
            head_output: ctx.allocate_output(vec![rows, 248320].into(), dt)?,
            logits: ctx.allocate_output(vec![rows, 248320].into(), DType::F32)?,
            target_hidden: previous,
            multi: if rows == 128
                && model.exact_moe_workspace.is_some()
                && !verifier
                && model.source_indexer.is_some()
            {
                Some(MultiTileBuffers::new(ctx, 16, rows, dt)?)
            } else {
                None
            },
        })
    }

    /// No host tensor math or GPU allocations. Input and position have been
    /// uploaded/validated at the public boundary before this traversal.
    pub fn forward(&mut self, ctx: &CudaContext) -> Result<()> {
        self.forward_at(ctx, false, 0)
    }
    pub(super) fn forward_cached_scalar(&mut self, ctx: &CudaContext) -> Result<()> {
        self.forward_at(ctx, true, 0)
    }
    pub(super) fn forward_at(
        &mut self,
        ctx: &CudaContext,
        scalar_with_state: bool,
        position: usize,
    ) -> Result<()> {
        if scalar_with_state && self.tokens.shape().dims() != [1] {
            return Err(Error::Contract("cached scalar phase requires one row"));
        }
        embedding_gather(ctx, &self.weights.embedding, &self.tokens, &self.embeddings)?;
        for stream in 0..4 {
            copy_cuda_columns(ctx, &self.embeddings, &self.bus_matrix, stream * 2048)?;
        }
        self.weights
            .ple
            .lookup(ctx, &self.tokens, &self.state.token_context, &self.ple)?;
        let source_indexer = self.source_indexer.as_deref().map(|workspace| (workspace, position));
        for layer in &mut self.layers {
            layer.forward_with_scalar_state(ctx, scalar_with_state, source_indexer)?;
        }
        // The official target ends in the HC read mixer, with no additional RMSNorm.
        if self.final_norm_prepared {
            hyper_connection::read_prepared(
                ctx,
                &self.weights.final_mixer,
                &mut self.final_mixer,
            )?;
        } else {
            hyper_connection::read(
                ctx,
                &self.weights.final_mixer,
                &self.target_hidden,
                &mut self.final_mixer,
            )?;
        }
        if self.final_mixer.mixed.shape().numel() == 2048
            && self.weights.head.dtype() == DType::BF16
            && self.head_output.dtype() == DType::BF16
        {
            apxinf_cuda_new::ops::dense_gemv_int8_nk(
                ctx,
                &self.final_mixer.mixed,
                &self.weights.head_int8,
                &self.weights.head_int8_scales,
                &self.head_output,
            )?;
        } else {
            let mut head = GemmArgs::new(
                &self.final_mixer.mixed,
                &self.weights.head,
                &mut self.head_output,
            );
            head.weight_layout = GemmWeightLayout::OutputMajor;
            gemm(ctx, head)?;
        }
        cast(ctx, &self.head_output, &self.logits)
    }

    /// Layer-major multi-tile prefill: every chunk still executes the exact
    /// 128-row source-equivalent operations for each layer, but the routed MoE
    /// of one layer sees all tiles at once so each expert's NVFP4 weights are
    /// unpacked once instead of once per tile. `all_logits` (forward) receives
    /// every tile's f32 logits; `None` (prefill) computes only the final tile.
    pub(super) fn forward_multi_tile(
        &mut self,
        ctx: &CudaContext,
        model: &Model,
        tokens: &[u32],
        tiles: usize,
        all_logits: Option<&Tensor>,
    ) -> Result<()> {
        const ROWS: usize = 128;
        if tokens.len() != tiles * ROWS || tiles < 2 || tiles > 16 {
            return Err(Error::Contract("invalid multi-tile prefill token count"));
        }
        if self.multi.is_none()
            || self.layers.len() != model.weights.layers.len()
            || self.layers.is_empty()
        {
            return Err(Error::Contract("multi-tile prefill phase was not prepared"));
        }
        // Tiles of one layer run consecutively, so the per-tile inputs are read
        // directly instead of the adopted normalized buffers of the previous layer.
        // The fused next-layer norm is consequently unused (and skipped).
        for layer in &mut self.layers {
            layer.set_input_norm_prepared(false);
            layer.set_norm_fusion_suppressed(true);
        }
        let weights = &model.weights;
        let state = &model.state;
        let source_indexer = self.source_indexer.clone();
        // Pre-pass: embeddings, four-stream bus and PLE lookup per tile in order.
        for t in 0..tiles {
            let ids: Vec<i32> = tokens[t * ROWS..(t + 1) * ROWS]
                .iter()
                .map(|&x| x as i32)
                .collect();
            copy_cpu_to_cuda_on_stream(ctx, Tensor::from_i32(vec![ROWS], &ids)?, &self.tokens)?;
            embedding_gather(ctx, &weights.embedding, &self.tokens, &self.embeddings)?;
            for stream in 0..4 {
                copy_cuda_columns(ctx, &self.embeddings, &self.bus_matrix, stream * 2048)?;
            }
            weights.ple.lookup(ctx, &self.tokens, &state.token_context, &self.ple)?;
            let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
            let bus_dst = matrix_rows(ctx, &multi.hidden[0], t * ROWS, ROWS)?;
            copy_cuda_to_cuda(ctx, &self.bus_matrix, &bus_dst)?;
            let emb_dst = matrix_rows(ctx, &multi.tile_emb, t * ROWS, ROWS)?;
            copy_cuda_to_cuda(ctx, &self.ple.embeddings, &emb_dst)?;
            copy_cuda_to_cuda(ctx, &self.accepted_context, &state.token_context)?;
        }
        let layers = self.layers.len();
        struct SavedViews {
            input: Tensor,
            after: Tensor,
            output: Tensor,
            routed: Tensor,
            mixed: Tensor,
            inj: Tensor,
            moe_input: Tensor,
            ids: Tensor,
            weights: Tensor,
            shared: Tensor,
            shared_gate: Tensor,
            attn_mixed: Tensor,
            attn_inj: Tensor,
            gdn_qkv: Option<Tensor>,
            sparse_proj: Option<(Tensor, Tensor, Tensor)>,
            indexer_proj: Option<Tensor>,
        }
        let originals: Vec<SavedViews> = self
            .layers
            .iter()
            .map(|layer| SavedViews {
                input: layer.input_tensor().clone(),
                after: layer.after_attention_tensor().clone(),
                output: layer.output_tensor().clone(),
                routed: layer.moe_buffers().routed.clone(),
                mixed: layer.mlp_hc_buffers().mixed.clone(),
                inj: layer.mlp_hc_buffers().injection_logits_view().clone(),
                moe_input: layer.moe_buffers().input.clone(),
                ids: layer.moe_buffers().expert_ids.clone(),
                weights: layer.moe_buffers().expert_weights.clone(),
                shared: layer.moe_buffers().shared.clone(),
                shared_gate: layer.moe_buffers().shared_gate.clone(),
                attn_mixed: layer.attention_mixed_tensor(),
                attn_inj: layer.attention_injection_tensor(),
                gdn_qkv: layer.gdn_qkv_tensor(),
                sparse_proj: layer.sparse_projection_tensors(),
                indexer_proj: layer.indexer_projection_tensor(),
            })
            .collect();
        let mut cur = 0usize;
        for l in 0..layers {
            if self.layers[l].has_ple() {
                // PLE layers keep the sequential per-tile path: PLE history
                // chains across tiles and owns the attention HC residual bus.
                for t in 0..tiles {
                    let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
                    let in_hidden = &multi.hidden[cur];
                    let in_view = matrix_rows(ctx, in_hidden, t * ROWS, ROWS)?
                        .reshape(vec![ROWS, 4, 2048])?;
                    let after_view = matrix_rows(ctx, &multi.after_attn, t * ROWS, ROWS)?
                        .reshape(vec![ROWS, 4, 2048])?;
                    let position = matrix_rows(ctx, &multi.positions, t, 1)?.reshape(vec![1])?;
                    copy_cuda_to_cuda(ctx, &position, &self.position)?;
                    let layer = &mut self.layers[l];
                    if l == 1 {
                        let emb = matrix_rows(ctx, &multi.tile_emb, t * ROWS, ROWS)?;
                        layer.set_ple_embeddings(ctx, &emb)?;
                    }
                    layer.retarget_input(in_view)?;
                    layer.retarget_after_attention(after_view)?;
                    // Point the per-tile MoE/HC outputs directly at their multi-tile
                    // slices so the routed MoE reads them without staging copies.
                    let mixed_dst = matrix_rows(ctx, &multi.tile_input, t * ROWS, ROWS)?;
                    layer.mlp_hc_buffers_mut().retarget_mixed(mixed_dst.clone())?;
                    layer.moe_buffers_mut().retarget_input(mixed_dst)?;
                    let inj_dst = matrix_rows(ctx, &multi.inj, t * ROWS, ROWS)?;
                    layer
                        .mlp_hc_buffers_mut()
                        .retarget_injection_logits(inj_dst)?;
                    let ids_dst = matrix_rows(ctx, &multi.tile_ids, t * ROWS, ROWS)?;
                    let weight_dst = matrix_rows(ctx, &multi.tile_weights, t * ROWS, ROWS)?;
                    layer
                        .moe_buffers_mut()
                        .retarget_route_outputs(ids_dst, weight_dst)?;
                    let shared_dst = matrix_rows(ctx, &multi.tile_shared, t * ROWS, ROWS)?;
                    let gate_dst = matrix_rows(ctx, &multi.tile_gate, t * ROWS, ROWS)?;
                    layer
                        .moe_buffers_mut()
                        .retarget_shared(shared_dst, gate_dst)?;
                    let indexer = source_indexer.as_deref().map(|w| (w, t * ROWS));
                    layer.forward_pre_moe(ctx, false, indexer)?;
                    layer.moe_prepare_inputs(ctx)?;
                    layer.moe_prepare_shared(ctx)?;
                    // Publish GDN/PLE state for this tile before the next tile of
                    // the same layer reads the canonical state.
                    layer.commit_final(ctx, false)?;
                }
            } else {
                // Phase A: attention HC read for every tile into shared slices.
                // The HC read output feeds the dense projections below.
                for t in 0..tiles {
                    let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
                    let in_view = matrix_rows(ctx, &multi.hidden[cur], t * ROWS, ROWS)?
                        .reshape(vec![ROWS, 4, 2048])?;
                    let mixed_view = matrix_rows(ctx, &multi.attn_mixed, t * ROWS, ROWS)?;
                    let inj_view = matrix_rows(ctx, &multi.attn_inj, t * ROWS, ROWS)?;
                    let layer = &mut self.layers[l];
                    layer.retarget_input(in_view)?;
                    layer.multi_read_attention_hc(ctx, mixed_view, inj_view)?;
                }
                // Phase B: one batched dense projection over all tiles. The
                // plain bf16 cuBLAS GEMM is bitwise identical to the per-tile
                // calls while reading each weight matrix once instead of 16x.
                {
                    let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
                    let layer = &self.layers[l];
                    if layer.is_gdn() {
                        let mut out = multi.proj_qkv.clone();
                        layer.multi_project_gdn(ctx, &multi.attn_mixed, &mut out)?;
                    } else {
                        let mut q = multi.proj_qkv.clone();
                        let mut k = multi.proj_key.clone();
                        let mut v = multi.proj_val.clone();
                        let mut indexer = multi.indexer_proj.clone();
                        layer.multi_project_sparse(
                            ctx,
                            &multi.attn_mixed,
                            &mut q,
                            &mut k,
                            &mut v,
                            &mut indexer,
                        )?;
                    }
                }
                // Phase C: per-tile attention (reading the projected slices and
                // the sequential GDN/KV state) and MoE input preparation.
                for t in 0..tiles {
                    let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
                    let in_view = matrix_rows(ctx, &multi.hidden[cur], t * ROWS, ROWS)?
                        .reshape(vec![ROWS, 4, 2048])?;
                    let after_view = matrix_rows(ctx, &multi.after_attn, t * ROWS, ROWS)?
                        .reshape(vec![ROWS, 4, 2048])?;
                    let position = matrix_rows(ctx, &multi.positions, t, 1)?.reshape(vec![1])?;
                    copy_cuda_to_cuda(ctx, &position, &self.position)?;
                    let layer = &mut self.layers[l];
                    layer.retarget_input(in_view)?;
                    layer.retarget_after_attention(after_view)?;
                    let mixed_view = matrix_rows(ctx, &multi.attn_mixed, t * ROWS, ROWS)?;
                    let inj_view = matrix_rows(ctx, &multi.attn_inj, t * ROWS, ROWS)?;
                    layer.retarget_attention_views(mixed_view, inj_view)?;
                    if layer.is_gdn() {
                        let qkv_slice = matrix_rows(ctx, &multi.proj_qkv, t * ROWS, ROWS)?;
                        layer.retarget_gdn_qkv(qkv_slice)?;
                    } else {
                        let q = matrix_rows(ctx, &multi.proj_qkv, t * ROWS, ROWS)?;
                        let k = matrix_rows(ctx, &multi.proj_key, t * ROWS, ROWS)?;
                        let v = matrix_rows(ctx, &multi.proj_val, t * ROWS, ROWS)?;
                        layer.retarget_sparse_projections(q, k, v)?;
                        let idx = matrix_rows(ctx, &multi.indexer_proj, t * ROWS, ROWS)?;
                        layer.retarget_indexer_projection(idx)?;
                    }
                    let mixed_dst = matrix_rows(ctx, &multi.tile_input, t * ROWS, ROWS)?;
                    layer.mlp_hc_buffers_mut().retarget_mixed(mixed_dst.clone())?;
                    layer.moe_buffers_mut().retarget_input(mixed_dst)?;
                    let inj_dst = matrix_rows(ctx, &multi.inj, t * ROWS, ROWS)?;
                    layer
                        .mlp_hc_buffers_mut()
                        .retarget_injection_logits(inj_dst)?;
                    let ids_dst = matrix_rows(ctx, &multi.tile_ids, t * ROWS, ROWS)?;
                    let weight_dst = matrix_rows(ctx, &multi.tile_weights, t * ROWS, ROWS)?;
                    layer
                        .moe_buffers_mut()
                        .retarget_route_outputs(ids_dst, weight_dst)?;
                    let shared_dst = matrix_rows(ctx, &multi.tile_shared, t * ROWS, ROWS)?;
                    let gate_dst = matrix_rows(ctx, &multi.tile_gate, t * ROWS, ROWS)?;
                    layer
                        .moe_buffers_mut()
                        .retarget_shared(shared_dst, gate_dst)?;
                    let indexer = source_indexer.as_deref().map(|w| (w, t * ROWS));
                    layer.forward_attention_pre_moe(ctx, false, indexer)?;
                    layer.moe_prepare_inputs(ctx)?;
                    layer.moe_prepare_shared(ctx)?;
                    layer.commit_final(ctx, false)?;
                }
            }
            {
                let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
                let prepared = self.layers[l]
                    .moe_buffers()
                    .multi
                    .as_ref()
                    .ok_or(Error::Contract("missing multi-tile MoE"))?;
                prepared.enqueue(
                    ctx,
                    tiles,
                    ROWS,
                    &multi.tile_input,
                    &multi.tile_ids,
                    &multi.tile_weights,
                    &multi.tile_routed,
                )?;
            }
            for t in 0..tiles {
                let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
                let out_hidden = &multi.hidden[1 - cur];
                let after_src = matrix_rows(ctx, &multi.after_attn, t * ROWS, ROWS)?
                    .reshape(vec![ROWS, 4, 2048])?;
                let routed_src = matrix_rows(ctx, &multi.tile_routed, t * ROWS, ROWS)?;
                let out_view = matrix_rows(ctx, out_hidden, t * ROWS, ROWS)?
                    .reshape(vec![ROWS, 4, 2048])?;
                let layer = &mut self.layers[l];
                layer.retarget_after_attention(after_src)?;
                layer.moe_buffers_mut().retarget_routed(routed_src)?;
                layer.retarget_output(out_view)?;
                let inj_src = matrix_rows(ctx, &multi.inj, t * ROWS, ROWS)?;
                layer
                    .mlp_hc_buffers_mut()
                    .retarget_injection_logits(inj_src)?;
                let shared_src = matrix_rows(ctx, &multi.tile_shared, t * ROWS, ROWS)?;
                let gate_src = matrix_rows(ctx, &multi.tile_gate, t * ROWS, ROWS)?;
                layer
                    .moe_buffers_mut()
                    .retarget_shared(shared_src, gate_src)?;
                layer.forward_post_moe(ctx)?;
            }
            cur = 1 - cur;
        }
        for (layer, saved) in self.layers.iter_mut().zip(originals) {
            layer.retarget_input(saved.input)?;
            layer.retarget_after_attention(saved.after)?;
            layer.retarget_output(saved.output)?;
            layer.moe_buffers_mut().retarget_routed(saved.routed)?;
            layer.mlp_hc_buffers_mut().retarget_mixed(saved.mixed)?;
            layer
                .mlp_hc_buffers_mut()
                .retarget_injection_logits(saved.inj)?;
            layer.moe_buffers_mut().retarget_input(saved.moe_input)?;
            layer
                .moe_buffers_mut()
                .retarget_route_outputs(saved.ids, saved.weights)?;
            layer
                .moe_buffers_mut()
                .retarget_shared(saved.shared, saved.shared_gate)?;
            layer.restore_multi_attention_views(
                saved.attn_mixed,
                saved.attn_inj,
                saved.gdn_qkv,
                saved.sparse_proj,
                saved.indexer_proj,
            )?;
            layer.set_norm_fusion_suppressed(false);
        }
        for t in 0..tiles {
            let last = t + 1 == tiles;
            if all_logits.is_none() && !last {
                continue;
            }
            let multi = self.multi.as_ref().expect("multi-tile buffers were checked");
            let src = matrix_rows(ctx, &multi.hidden[cur], t * ROWS, ROWS)?;
            copy_cuda_to_cuda(
                ctx,
                &src,
                &self.target_hidden.reshape(vec![ROWS, 8192])?,
            )?;
            hyper_connection::read(
                ctx,
                &weights.final_mixer,
                &self.target_hidden,
                &mut self.final_mixer,
            )?;
            let mut head =
                GemmArgs::new(&self.final_mixer.mixed, &weights.head, &mut self.head_output);
            head.weight_layout = GemmWeightLayout::OutputMajor;
            gemm(ctx, head)?;
            cast(ctx, &self.head_output, &self.logits)?;
            if let Some(destination) = all_logits {
                let dst = matrix_rows(ctx, destination, t * ROWS, ROWS)?;
                copy_cuda_to_cuda(ctx, &self.logits, &dst)?;
            }
        }
        Ok(())
    }

    /// Inspect both sticky flag words at the public completion boundary before
    /// publishing any recurrent/history state. A failure invalidates the request.
    pub fn error_flags(&self) -> [&Tensor; 2] {
        [&self.state.flags, &self.ple.error_flags]
    }

    /// Call only after successful completion and flag validation. This accepts
    /// the entire phase; verifier profiles can also select a shorter prefix.
    pub fn commit_final(&self, ctx: &CudaContext, in_place_scalar: bool) -> Result<()> {
        for layer in &self.layers {
            layer.commit_final(ctx, in_place_scalar)?;
        }
        copy_cuda_to_cuda(ctx, &self.accepted_context, &self.state.token_context)
    }

    /// Publish only the verified prefix. KV and compressed index rows have no
    /// separate committed-length field: the runner must advance its position by
    /// exactly `accepted`, and must not expose rejected tail storage as valid.
    pub fn commit_prefix(&self, ctx: &CudaContext, accepted: usize) -> Result<()> {
        let contexts = self
            .prefix_contexts
            .as_ref()
            .ok_or(Error::Contract("target phase has no verifier proposals"))?;
        let rows = self.tokens.shape().dims()[0];
        if accepted > rows {
            return Err(Error::Contract(
                "target accepted prefix exceeds verifier rows",
            ));
        }
        if accepted == 0 {
            return Ok(());
        }
        for layer in &self.layers {
            layer.commit_prefix(ctx, accepted)?;
        }
        let context = if accepted == rows {
            &self.accepted_context
        } else {
            &contexts[accepted - 1]
        };
        copy_cuda_to_cuda(ctx, context, &self.state.token_context)
    }

    /// Once per request, alongside Model::reset. Never clear after a rejected
    /// speculative chunk or between append/chunk calls.
    pub fn reset_request_errors(&self, ctx: &CudaContext) -> Result<()> {
        self.ple.reset_request_errors(ctx)
    }
}

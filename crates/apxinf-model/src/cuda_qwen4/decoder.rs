//! Complete decoder-layer order and separately published state. PLE token
//! hashing/table lookup belongs to the model input pipeline; this layer binds
//! those GPU embeddings when its checkpoint declares a lexical injection.
use super::{
    attention::{self, AttentionBuffers, AttentionCache, AttentionWeights},
    config::{LayerType, PrecisionProfile, Qwen4Config},
    device_weights::load_hyper_connection,
    gdn::{self, GdnBuffers, GdnState, GdnWeights},
    hyper_connection::{self, HyperConnectionBuffers, HyperConnectionWeights},
    loader::CheckpointReader,
    moe::{self, DenseWeights, MoeBuffers},
    nvfp4_weights::Nvfp4Experts,
    ple_math::{self, PleBuffers, PleHistoryProposal, PleWeights},
    qsa_indexer::{self, IndexerBuffers, IndexerCache, IndexerWeights, SelectionBuffers},
};
use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::ops::block_indexer::SourceBlockIndexerWorkspace;
use apxinf_cuda_new::ops::{elementwise_add, gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{copy_cuda_to_cuda, matrix_rows, zero_cuda};
use apxinf_cuda_new::{SourceExactMoeWorkspace, CudaContext, PreparedPagedSparseAttention};
use std::rc::Rc;

pub enum AttentionKind {
    Gdn(GdnWeights),
    Sparse {
        main: AttentionWeights,
        indexer: IndexerWeights,
    },
}
pub struct LayerWeights {
    pub attention_hc: HyperConnectionWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub attention: AttentionKind,
    pub dense_moe: DenseWeights,
    pub experts: Nvfp4Experts,
    pub ple: Option<PleWeights>,
}
impl LayerWeights {
    pub fn load(
        ctx: &CudaContext,
        config: &Qwen4Config,
        reader: &mut CheckpointReader,
        layer: usize,
        profile: PrecisionProfile,
        source_exact: bool,
    ) -> Result<Self> {
        config.validate()?;
        let kind = *config
            .text_config
            .layer_types
            .get(layer)
            .ok_or(Error::Contract("decoder layer is outside checkpoint"))?;
        let prefix = format!("model.language_model.layers.{layer}");
        let attention = match kind {
            LayerType::LinearAttention => AttentionKind::Gdn(GdnWeights::load(
                ctx,
                reader,
                &format!("{prefix}.linear_attn"),
                profile,
            )?),
            LayerType::FullAttention => AttentionKind::Sparse {
                main: AttentionWeights::load(ctx, reader, &format!("{prefix}.self_attn"), profile)?,
                indexer: IndexerWeights::load(
                    ctx,
                    reader,
                    &format!("{prefix}.self_attn.indexer"),
                    profile,
                )?,
            },
        };
        Ok(Self {
            attention_hc: load_hyper_connection(
                ctx,
                reader,
                &format!("{prefix}.attn_hyper_connection"),
                true,
                profile,
            )?,
            mlp_hc: load_hyper_connection(
                ctx,
                reader,
                &format!("{prefix}.mlp_hyper_connection"),
                true,
                profile,
            )?,
            attention,
            dense_moe: DenseWeights::load(ctx, reader, &format!("{prefix}.mlp"), profile)?,
            experts: Nvfp4Experts::load(ctx, config, reader, layer, source_exact)?,
            // The strict pinned config admits only PLE layer number2.
            ple: if layer == 1 {
                Some(PleWeights::load(ctx, reader, profile)?)
            } else {
                None
            },
        })
    }
}
enum AttentionState {
    Gdn(GdnState),
    Sparse {
        main: AttentionCache,
        indexer: IndexerCache,
    },
}
pub struct LayerState {
    attention: AttentionState,
    ple_history: Option<Tensor>,
}
impl LayerState {
    pub(super) fn audit(
        &self,
        audit: &mut super::state_audit::StateAudit<'_>,
        name: &str,
        position: usize,
    ) -> Result<()> {
        match &self.attention {
            AttentionState::Gdn(state) => {
                if state.recurrent.dtype() != apxinf_core::DType::F32 {
                    return Err(Error::Contract("Qwen4 GDN state must remain FP32"));
                }
                audit.floating(&format!("{name}.gdn_history"), &state.history)?;
                audit.floating(&format!("{name}.gdn_recurrent"), &state.recurrent)?;
            }
            AttentionState::Sparse { main, indexer } => {
                audit.attention(name, main, indexer, position)?;
            }
        }
        if let Some(history) = &self.ple_history {
            audit.floating(&format!("{name}.ple_history"), history)?;
        }
        Ok(())
    }

    pub fn new(
        ctx: &CudaContext,
        weights: &LayerWeights,
        capacity: usize,
        profile: PrecisionProfile,
    ) -> Result<Rc<Self>> {
        let attention = match &weights.attention {
            AttentionKind::Gdn(_) => AttentionState::Gdn(GdnState::new(ctx, profile)?),
            AttentionKind::Sparse { .. } => AttentionState::Sparse {
                main: AttentionCache::new(ctx, capacity, profile)?,
                indexer: IndexerCache::new(ctx, capacity, profile)?,
            },
        };
        let ple_history = if weights.ple.is_some() {
            let history =
                ctx.allocate_output(vec![9, 8192].into(), profile.nonquantized_dtype())?;
            zero_cuda(ctx, &history)?;
            Some(history)
        } else {
            None
        };
        Ok(Rc::new(Self {
            attention,
            ple_history,
        }))
    }
    /// Reset this layer's recurrent/history state. The model separately resets
    /// global KV position and lexical token history; old QSA rows become invalid.
    pub fn reset(&self, ctx: &CudaContext) -> Result<()> {
        if let AttentionState::Gdn(state) = &self.attention {
            state.reset(ctx)?;
        }
        if let Some(history) = &self.ple_history {
            zero_cuda(ctx, history)?;
        }
        Ok(())
    }

    /// Copy only non-QSA state. The runner must preserve the exact KV prefix
    /// in place and invalidate its identity before any earlier-position write.
    pub fn checkpoint_tensors(&self, tensors: &mut Vec<Tensor>) {
        if let AttentionState::Gdn(state) = &self.attention {
            tensors.push(state.history.clone());
            tensors.push(state.recurrent.clone());
        }
        if let Some(history) = &self.ple_history {
            tensors.push(history.clone());
        }
    }
}
pub struct LayerBindings<'a> {
    pub input: &'a Tensor,
    pub cos_sin: &'a Tensor,
    pub position: &'a Tensor,
    pub error_flags: &'a Tensor,
    pub ple_embeddings: Option<&'a Tensor>,
}
struct SparseTile {
    query: Tensor,
    selection: SelectionBuffers,
    attention: PreparedPagedSparseAttention,
    offset: usize,
}
enum AttentionPhase {
    Gdn(GdnBuffers),
    Sparse {
        main: AttentionBuffers,
        indexer: IndexerBuffers,
        tiles: Vec<SparseTile>,
    },
}
struct PlePhase {
    embeddings: Tensor,
    math: PleBuffers,
    bus: Tensor,
    history: PleHistoryProposal,
}
pub struct LayerPhase {
    weights: Rc<LayerWeights>,
    state: Rc<LayerState>,
    input: Tensor,
    cos_sin: Tensor,
    position: Tensor,
    flags: Tensor,
    ple: Option<PlePhase>,
    attention_hc: HyperConnectionBuffers,
    attention: AttentionPhase,
    after_attention: Tensor,
    mlp_hc: HyperConnectionBuffers,
    moe: MoeBuffers,
    pub output: Tensor,
    verifier: bool,
    input_norm_prepared: bool,
    /// Multi-tile prefill never consumes the fused next-layer norm, so it is
    /// skipped there (same written output arithmetic, no dead norm pass).
    norm_fusion_suppressed: bool,
    output_norm: Option<Tensor>,
    next_norm_gamma: Option<Tensor>,
    next_norm_lanes: u32,
}
impl LayerPhase {
    /// Views of completed prepared storage for explicit diagnostics. Read them
    /// before replay/reset; this performs no GPU work or state publication.
    pub fn diagnostic_tensors(&self) -> Vec<(String, Tensor)> {
        let attention_output = match &self.attention {
            AttentionPhase::Gdn(buffers) => buffers.output.clone(),
            AttentionPhase::Sparse { main, .. } => main.output.clone(),
        };
        let mut tensors = vec![
            ("input".to_owned(), self.input.clone()),
            ("attention_output".to_owned(), attention_output),
            ("after_attention".to_owned(), self.after_attention.clone()),
            ("output".to_owned(), self.output.clone()),
        ];
        for (prefix, buffers) in [
            ("attention_hc", &self.attention_hc),
            ("mlp_hc", &self.mlp_hc),
        ] {
            tensors.extend(
                buffers
                    .diagnostic_tensors()
                    .into_iter()
                    .map(|(name, value)| (format!("{prefix}.{name}"), value)),
            );
        }
        tensors.extend(
            self.moe
                .diagnostic_tensors()
                .into_iter()
                .map(|(name, value)| (format!("moe.{name}"), value)),
        );
        tensors
    }

    /// Existing completed intermediates only; no execution or state publication.
    pub(super) fn diagnostic_details(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.diagnostic_tensors();
        if let Some(ple) = &self.ple {
            tensors.push(("ple.embeddings".to_owned(), ple.embeddings.clone()));
            tensors.push(("ple.bus".to_owned(), ple.bus.clone()));
            tensors.extend(
                ple.math
                    .diagnostic_tensors()
                    .into_iter()
                    .map(|(name, tensor)| (format!("ple.{name}"), tensor)),
            );
        }
        if let AttentionPhase::Gdn(buffers) = &self.attention {
            tensors.extend(
                buffers
                    .diagnostic_tensors()
                    .into_iter()
                    .map(|(name, tensor)| (format!("gdn.{name}"), tensor)),
            );
        }
        tensors
    }

    pub fn new(
        ctx: &CudaContext,
        weights: Rc<LayerWeights>,
        state: Rc<LayerState>,
        bindings: LayerBindings<'_>,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        Self::prepare(ctx, weights, state, bindings, profile, false, None, None, None)
    }
    /// Short verification keeps recurrent and PLE proposals for every prefix.
    /// KV/indexer rows beyond the published length remain uncommitted storage.
    pub fn new_verifier(
        ctx: &CudaContext,
        weights: Rc<LayerWeights>,
        state: Rc<LayerState>,
        bindings: LayerBindings<'_>,
        profile: PrecisionProfile,
    ) -> Result<Self> {
        Self::prepare(ctx, weights, state, bindings, profile, true, None, None, None)
    }
    pub(super) fn new_source_exact(
        ctx: &CudaContext,
        weights: Rc<LayerWeights>,
        state: Rc<LayerState>,
        bindings: LayerBindings<'_>,
        profile: PrecisionProfile,
        verifier: bool,
        workspace: &SourceExactMoeWorkspace,
    ) -> Result<Self> {
        Self::prepare(ctx, weights, state, bindings, profile, verifier, Some(workspace), None, None)
    }
    /// Non-verifier layer that adopts a preceding fused write's normalized
    /// input and optionally emits the next reader's normalized buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_fused(
        ctx: &CudaContext,
        weights: Rc<LayerWeights>,
        state: Rc<LayerState>,
        bindings: LayerBindings<'_>,
        profile: PrecisionProfile,
        exact_workspace: Option<&SourceExactMoeWorkspace>,
        adopt_normalized: Option<&Tensor>,
        next_norm_gamma: Option<&Tensor>,
    ) -> Result<Self> {
        Self::prepare(
            ctx,
            weights,
            state,
            bindings,
            profile,
            false,
            exact_workspace,
            adopt_normalized,
            next_norm_gamma,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        ctx: &CudaContext,
        weights: Rc<LayerWeights>,
        state: Rc<LayerState>,
        bindings: LayerBindings<'_>,
        profile: PrecisionProfile,
        verifier: bool,
        exact_workspace: Option<&SourceExactMoeWorkspace>,
        adopt_normalized: Option<&Tensor>,
        next_norm_gamma: Option<&Tensor>,
    ) -> Result<Self> {
        let shape = bindings.input.shape().dims();
        let dt = profile.nonquantized_dtype();
        if shape.len() != 3
            || shape[1..] != [4, 2048]
            || !(1..=32768).contains(&shape[0])
            || (verifier && shape[0] > 8)
            || bindings.input.dtype() != dt
            || weights.ple.is_some() != bindings.ple_embeddings.is_some()
            || weights.attention_hc.validate()? != dt
            || weights.mlp_hc.validate()? != dt
        {
            return Err(Error::Contract("invalid bound decoder phase"));
        }
        let rows = shape[0];
        let prepare_hc = if verifier {
            HyperConnectionBuffers::new_verifier
        } else {
            HyperConnectionBuffers::new
        };
        let attention_hc = match adopt_normalized {
            Some(existing) if !verifier => {
                HyperConnectionBuffers::prepare_adopting(ctx, rows, dt, existing)?
            }
            _ => prepare_hc(ctx, rows, dt)?,
        };
        let mlp_hc = prepare_hc(ctx, rows, dt)?;
        let next_norm_gamma = if verifier {
            None
        } else {
            next_norm_gamma.cloned()
        };
        let output_norm = match &next_norm_gamma {
            Some(_) => Some(ctx.allocate_output(vec![rows, 4, 2048].into(), dt)?),
            None => None,
        };
        let input_norm_prepared = adopt_normalized.is_some() && !verifier;
        let next_norm_lanes = super::config::grouped_rms_lanes(rows, 4);
        let attention = match (&weights.attention, &state.attention) {
            (AttentionKind::Gdn(_), AttentionState::Gdn(gdn_state)) => {
                let mut buffers = if verifier {
                    GdnBuffers::new_verifier(ctx, rows, profile)?
                } else {
                    GdnBuffers::new(ctx, rows, profile)?
                };
                if !verifier {
                    buffers.bind_chunk(ctx, gdn_state)?;
                }
                AttentionPhase::Gdn(buffers)
            }
            (
                AttentionKind::Sparse { .. },
                AttentionState::Sparse {
                    main: cache,
                    indexer: index_cache,
                },
            ) => {
                let main = AttentionBuffers::new(ctx, rows, profile)?;
                let indexer = IndexerBuffers::new(ctx, rows, profile)?;
                let selection = SelectionBuffers::new(ctx, rows.min(128), index_cache.capacity())?;
                let queries = indexer.query.reshape(vec![rows, 512])?;
                let mut tiles = Vec::with_capacity(rows.div_ceil(128));
                for offset in (0..rows).step_by(128) {
                    let count = (rows - offset).min(128);
                    let selected = SelectionBuffers {
                        scores: matrix_rows(ctx, &selection.scores, 0, count)?,
                        indices: matrix_rows(ctx, &selection.indices, 0, count)?,
                    };
                    let sparse = attention::prepare_sparse_tile(
                        ctx,
                        cache,
                        &main,
                        &selected.indices,
                        bindings.position,
                        bindings.error_flags,
                        offset,
                        count,
                        exact_workspace.is_some(),
                        verifier,
                    )?;
                    tiles.push(SparseTile {
                        query: matrix_rows(ctx, &queries, offset, count)?
                            .reshape(vec![count, 4, 128])?,
                        selection: selected,
                        attention: sparse,
                        offset,
                    });
                }
                AttentionPhase::Sparse {
                    main,
                    indexer,
                    tiles,
                }
            }
            _ => return Err(Error::Contract("decoder attention/state kind differs")),
        };
        let ple = match (bindings.ple_embeddings, &state.ple_history) {
            (Some(embeddings), Some(old_history)) => {
                let mut math = if verifier {
                    PleBuffers::new_verifier(ctx, rows, profile)?
                } else {
                    PleBuffers::new(ctx, rows, profile)?
                };
                if exact_workspace.is_some() {
                    math.use_source_gate_reduction();
                }
                let history = if verifier {
                    PleHistoryProposal::new_verifier(
                        ctx,
                        old_history,
                        &math.normalized_history_source,
                    )?
                } else {
                    PleHistoryProposal::new(ctx, old_history, &math.normalized_history_source)?
                };
                Some(PlePhase {
                    embeddings: embeddings.clone(),
                    math,
                    bus: ctx.allocate_output(shape.into(), dt)?,
                    history,
                })
            }
            (None, None) => None,
            _ => return Err(Error::Contract("decoder PLE history/binding differs")),
        };
        let moe = match exact_workspace {
            Some(workspace) => MoeBuffers::new_source_exact(ctx, &mlp_hc.mixed, weights.experts.weights(), workspace, verifier)?,
            None => MoeBuffers::new(ctx, &mlp_hc.mixed, weights.experts.weights())?,
        };
        Ok(Self {
            weights,
            state,
            input: bindings.input.clone(),
            cos_sin: bindings.cos_sin.clone(),
            position: bindings.position.clone(),
            flags: bindings.error_flags.clone(),
            ple,
            attention_hc,
            attention,
            after_attention: ctx.allocate_output(shape.into(), dt)?,
            mlp_hc,
            moe,
            output: ctx.allocate_output(shape.into(), dt)?,
            verifier,
            input_norm_prepared,
            norm_fusion_suppressed: false,
            output_norm,
            next_norm_gamma,
            next_norm_lanes,
        })
    }
    /// Execute complete original layer order. All allocations/views and native
    /// modules were prepared before traversal; canonical GDN/PLE state is read-only.
    pub fn forward(&mut self, ctx: &CudaContext) -> Result<()> {
        self.forward_with_scalar_state(ctx, false, None)
    }
    pub(super) fn forward_with_scalar_state(
        &mut self,
        ctx: &CudaContext,
        scalar_with_state: bool,
        source_indexer: Option<(&SourceBlockIndexerWorkspace, usize)>,
    ) -> Result<()> {
        self.forward_pre_moe(ctx, scalar_with_state, source_indexer)?;
        moe::forward(ctx, &self.weights.dense_moe, &mut self.moe)?;
        self.write_moe_output(ctx)
    }
    pub(super) fn input_tensor(&self) -> &Tensor {
        &self.input
    }
    /// Point a per-tile buffer at a multi-tile slice (host descriptor only).
    pub(super) fn retarget_input(&mut self, input: Tensor) -> Result<()> {
        if input.shape().dims() != self.input.shape().dims()
            || input.dtype() != self.input.dtype()
        {
            return Err(Error::Contract("retargeted layer input shape/dtype mismatch"));
        }
        self.input = input;
        Ok(())
    }
    pub(super) fn retarget_after_attention(&mut self, after: Tensor) -> Result<()> {
        if after.shape().dims() != self.after_attention.shape().dims()
            || after.dtype() != self.after_attention.dtype()
        {
            return Err(Error::Contract(
                "retargeted layer after-attention shape/dtype mismatch",
            ));
        }
        self.after_attention = after;
        Ok(())
    }
    pub(super) fn retarget_output(&mut self, output: Tensor) -> Result<()> {
        if output.shape().dims() != self.output.shape().dims()
            || output.dtype() != self.output.dtype()
        {
            return Err(Error::Contract("retargeted layer output shape/dtype mismatch"));
        }
        self.output = output;
        Ok(())
    }
    pub(super) fn output_tensor(&self) -> &Tensor {
        &self.output
    }
    pub(super) fn after_attention_tensor(&self) -> &Tensor {
        &self.after_attention
    }
    pub(super) fn mlp_hc_buffers(&self) -> &HyperConnectionBuffers {
        &self.mlp_hc
    }
    pub(super) fn mlp_hc_buffers_mut(&mut self) -> &mut HyperConnectionBuffers {
        &mut self.mlp_hc
    }
    pub(super) fn moe_buffers(&self) -> &MoeBuffers {
        &self.moe
    }
    pub(super) fn moe_buffers_mut(&mut self) -> &mut MoeBuffers {
        &mut self.moe
    }
    pub(super) fn moe_prepare_inputs(&mut self, ctx: &CudaContext) -> Result<()> {
        moe::prepare_inputs(ctx, &self.weights.dense_moe, &mut self.moe)
    }
    pub(super) fn moe_prepare_shared(&mut self, ctx: &CudaContext) -> Result<()> {
        moe::prepare_shared(ctx, &self.weights.dense_moe, &mut self.moe)
    }
    pub(super) fn set_ple_embeddings(&mut self, ctx: &CudaContext, source: &Tensor) -> Result<()> {
        let ple = self
            .ple
            .as_mut()
            .ok_or(Error::Contract("missing PLE phase"))?;
        copy_cuda_to_cuda(ctx, source, &ple.embeddings)
    }
    pub(super) fn has_ple(&self) -> bool {
        self.ple.is_some()
    }
    pub(super) fn is_gdn(&self) -> bool {
        matches!(self.weights.attention, AttentionKind::Gdn(_))
    }
    /// Multi-tile phase A: attention hyper-connection read for one tile whose
    /// `mixed`/injection outputs are slices of shared multi-tile storage.
    pub(super) fn multi_read_attention_hc(
        &mut self,
        ctx: &CudaContext,
        mixed: Tensor,
        injection_logits: Tensor,
    ) -> Result<()> {
        self.attention_hc.retarget_mixed(mixed)?;
        self.attention_hc.retarget_injection_logits(injection_logits)?;
        hyper_connection::read(
            ctx,
            &self.weights.attention_hc,
            &self.input,
            &mut self.attention_hc,
        )
    }
    /// Point the attention HC outputs at one tile's multi-tile slices.
    pub(super) fn retarget_attention_views(
        &mut self,
        mixed: Tensor,
        injection_logits: Tensor,
    ) -> Result<()> {
        self.attention_hc.retarget_mixed(mixed)?;
        self.attention_hc.retarget_injection_logits(injection_logits)?;
        Ok(())
    }
    pub(super) fn attention_mixed_tensor(&self) -> Tensor {
        self.attention_hc.mixed.clone()
    }
    pub(super) fn attention_injection_tensor(&self) -> Tensor {
        self.attention_hc.injection_logits_view().clone()
    }
    pub(super) fn retarget_gdn_qkv(&mut self, qkv: Tensor) -> Result<()> {
        match &mut self.attention {
            AttentionPhase::Gdn(buffers) => buffers.retarget_qkv(qkv),
            _ => Err(Error::Contract("multi-tile GDN qkv on sparse layer")),
        }
    }
    pub(super) fn retarget_sparse_projections(
        &mut self,
        query_gate: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Result<()> {
        match &mut self.attention {
            AttentionPhase::Sparse { main, .. } => {
                main.retarget_projections(query_gate, key, value)
            }
            _ => Err(Error::Contract(
                "multi-tile sparse projections on GDN layer",
            )),
        }
    }
    pub(super) fn retarget_indexer_projection(&mut self, projection: Tensor) -> Result<()> {
        match &mut self.attention {
            AttentionPhase::Sparse { indexer, .. } => indexer.retarget_projection(projection),
            _ => Err(Error::Contract(
                "multi-tile indexer projection on GDN layer",
            )),
        }
    }
    pub(super) fn gdn_qkv_tensor(&self) -> Option<Tensor> {
        match &self.attention {
            AttentionPhase::Gdn(buffers) => Some(buffers.qkv_tensor()),
            _ => None,
        }
    }
    pub(super) fn sparse_projection_tensors(&self) -> Option<(Tensor, Tensor, Tensor)> {
        match &self.attention {
            AttentionPhase::Sparse { main, .. } => Some(main.projection_tensors()),
            _ => None,
        }
    }
    pub(super) fn indexer_projection_tensor(&self) -> Option<Tensor> {
        match &self.attention {
            AttentionPhase::Sparse { indexer, .. } => Some(indexer.projection_tensor()),
            _ => None,
        }
    }
    /// Restore all attention buffers retargeted for multi-tile prefill.
    pub(super) fn restore_multi_attention_views(
        &mut self,
        mixed: Tensor,
        injection_logits: Tensor,
        gdn_qkv: Option<Tensor>,
        sparse_projections: Option<(Tensor, Tensor, Tensor)>,
        indexer_projection: Option<Tensor>,
    ) -> Result<()> {
        self.attention_hc.retarget_mixed(mixed)?;
        self.attention_hc.retarget_injection_logits(injection_logits)?;
        match (
            &mut self.attention,
            gdn_qkv,
            sparse_projections,
            indexer_projection,
        ) {
            (AttentionPhase::Gdn(buffers), Some(qkv), None, None) => buffers.restore_qkv(qkv),
            (
                AttentionPhase::Sparse { main, indexer, .. },
                None,
                Some((query_gate, key, value)),
                Some(projection),
            ) => {
                main.restore_projections(query_gate, key, value)?;
                indexer.restore_projection(projection)
            }
            _ => Err(Error::Contract(
                "multi-tile attention view restore mismatch",
            )),
        }
    }
    /// Multi-tile phase B: one batched GDN qkv projection over all tiles.
    pub(super) fn multi_project_gdn(
        &self,
        ctx: &CudaContext,
        hidden: &Tensor,
        qkv: &mut Tensor,
    ) -> Result<()> {
        match &self.weights.attention {
            AttentionKind::Gdn(weights) => {
                let mut args = GemmArgs::new(hidden, &weights.qkv, qkv);
                args.weight_layout = GemmWeightLayout::OutputMajor;
                gemm(ctx, args)
            }
            _ => Err(Error::Contract("multi-tile GDN projection on sparse layer")),
        }
    }
    /// Multi-tile phase B: batched sparse q/k/v and indexer projections.
    pub(super) fn multi_project_sparse(
        &self,
        ctx: &CudaContext,
        hidden: &Tensor,
        query_gate: &mut Tensor,
        key: &mut Tensor,
        value: &mut Tensor,
        indexer_projection: &mut Tensor,
    ) -> Result<()> {
        match &self.weights.attention {
            AttentionKind::Sparse { main, indexer } => {
                for (weight, out) in [
                    (&main.query_gate, query_gate),
                    (&main.key, key),
                    (&main.value, value),
                ] {
                    let mut args = GemmArgs::new(hidden, weight, out);
                    args.weight_layout = GemmWeightLayout::OutputMajor;
                    gemm(ctx, args)?;
                }
                let mut args = GemmArgs::new(hidden, &indexer.projection, indexer_projection);
                args.weight_layout = GemmWeightLayout::OutputMajor;
                gemm(ctx, args)
            }
            _ => Err(Error::Contract(
                "multi-tile sparse projection on GDN layer",
            )),
        }
    }

    /// PLE injection, attention/GDN contribution, HC read/write and the MLP
    /// hyper-connection read. Leaves the MoE input in `mlp_hc.mixed` and the
    /// attention residual in `after_attention`.
    pub(super) fn forward_pre_moe(
        &mut self,
        ctx: &CudaContext,
        scalar_with_state: bool,
        source_indexer: Option<(&SourceBlockIndexerWorkspace, usize)>,
    ) -> Result<()> {
        if let Some(ple) = &mut self.ple {
            let weights = self
                .weights
                .ple
                .as_ref()
                .ok_or(Error::Contract("missing PLE weights"))?;
            let history = self
                .state
                .ple_history
                .as_ref()
                .ok_or(Error::Contract("missing PLE history"))?;
            ple_math::forward(
                ctx,
                weights,
                &ple.embeddings,
                &self.input,
                history,
                &mut ple.math,
            )?;
            elementwise_add(ctx, &self.input, &ple.math.contribution, &ple.bus)?;
            ple.history.propose(ctx)?;
        }
        let input = match &self.ple {
            Some(ple) => &ple.bus,
            None => &self.input,
        };
        if self.input_norm_prepared {
            hyper_connection::read_prepared(
                ctx,
                &self.weights.attention_hc,
                &mut self.attention_hc,
            )?;
        } else {
            hyper_connection::read(
                ctx,
                &self.weights.attention_hc,
                input,
                &mut self.attention_hc,
            )?;
        }
        self.forward_attention_pre_moe(ctx, scalar_with_state, source_indexer)
    }

    /// Attention/GDN contribution, HC write and the MLP hyper-connection read,
    /// assuming `attention_hc.mixed` is already prepared for this tile.
    pub(super) fn forward_attention_pre_moe(
        &mut self,
        ctx: &CudaContext,
        scalar_with_state: bool,
        source_indexer: Option<(&SourceBlockIndexerWorkspace, usize)>,
    ) -> Result<()> {
        let input = match &self.ple {
            Some(ple) => &ple.bus,
            None => &self.input,
        };
        let contribution = match (
            &self.weights.attention,
            &self.state.attention,
            &mut self.attention,
        ) {
            (
                AttentionKind::Gdn(weights),
                AttentionState::Gdn(state),
                AttentionPhase::Gdn(buffers),
            ) => {
                gdn::forward_with_scalar_state(
                    ctx,
                    weights,
                    &self.attention_hc.mixed,
                    state,
                    buffers,
                    scalar_with_state,
                )?;
                &buffers.output
            }
            (
                AttentionKind::Sparse {
                    main: weights,
                    indexer: iw,
                },
                AttentionState::Sparse {
                    main: cache,
                    indexer: ic,
                },
                AttentionPhase::Sparse {
                    main,
                    indexer,
                    tiles,
                },
            ) => {
                attention::prepare(
                    ctx,
                    weights,
                    &self.attention_hc.mixed,
                    &self.cos_sin,
                    &self.position,
                    &self.flags,
                    cache,
                    main,
                )?;
                qsa_indexer::prepare(
                    ctx,
                    iw,
                    &self.attention_hc.mixed,
                    &self.cos_sin,
                    &self.position,
                    &self.flags,
                    ic,
                    indexer,
                )?;
                for tile in tiles {
                    qsa_indexer::select(
                        ctx,
                        &tile.query,
                        &self.position,
                        tile.offset,
                        &self.flags,
                        ic,
                        &tile.selection,
                        source_indexer,
                    )?;
                    tile.attention.enqueue()?;
                }
                attention::finish(ctx, weights, main)?;
                &main.output
            }
            _ => return Err(Error::Contract("decoder prepared attention kind differs")),
        };
        if self.verifier {
            hyper_connection::write(
                ctx,
                input,
                contribution,
                &self.attention_hc,
                &self.after_attention,
            )?;
            hyper_connection::read(
                ctx,
                &self.weights.mlp_hc,
                &self.after_attention,
                &mut self.mlp_hc,
            )
        } else {
            hyper_connection::write_with_norm(
                ctx,
                input,
                contribution,
                &self.attention_hc,
                &self.after_attention,
                &self.weights.mlp_hc.norm,
                self.mlp_hc.normalized(),
                hyper_connection::EPSILON,
                self.mlp_hc.rms_lanes(),
            )?;
            hyper_connection::read_prepared(
                ctx,
                &self.weights.mlp_hc,
                &mut self.mlp_hc,
            )
        }
    }
    /// Hyper-connection write of the MoE output into this layer output, fused
    /// with the next reader RMSNorm when prepared.
    fn write_moe_output(&self, ctx: &CudaContext) -> Result<()> {
        if self.norm_fusion_suppressed {
            return hyper_connection::write(
                ctx,
                &self.after_attention,
                &self.moe.output,
                &self.mlp_hc,
                &self.output,
            );
        }
        match (&self.next_norm_gamma, &self.output_norm) {
            (Some(gamma), Some(normalized_next)) => hyper_connection::write_with_norm(
                ctx,
                &self.after_attention,
                &self.moe.output,
                &self.mlp_hc,
                &self.output,
                gamma,
                normalized_next,
                hyper_connection::EPSILON,
                self.next_norm_lanes,
            ),
            _ => hyper_connection::write(
                ctx,
                &self.after_attention,
                &self.moe.output,
                &self.mlp_hc,
                &self.output,
            ),
        }
    }
    pub(super) fn forward_post_moe(&mut self, ctx: &CudaContext) -> Result<()> {
        moe::finish(ctx, &mut self.moe)?;
        self.write_moe_output(ctx)
    }

    pub(super) fn output_norm(&self) -> Option<&Tensor> {
        self.output_norm.as_ref()
    }
    pub(super) fn set_input_norm_prepared(&mut self, prepared: bool) {
        self.input_norm_prepared = prepared
    }
    pub(super) fn set_norm_fusion_suppressed(&mut self, suppressed: bool) {
        self.norm_fusion_suppressed = suppressed
    }
    /// Publish the whole accepted phase. The model publishes the shared position
    /// only after all layers/logits succeed.
    pub fn commit_final(&self, ctx: &CudaContext, in_place_scalar: bool) -> Result<()> {
        if let (AttentionState::Gdn(state), AttentionPhase::Gdn(buffers)) =
            (&self.state.attention, &self.attention)
        {
            state.commit_final(ctx, buffers, in_place_scalar)?;
        }
        if let Some(ple) = &self.ple {
            ple.history.commit_final(ctx)?;
        }
        Ok(())
    }
    /// Call after checking device flags. The caller alone publishes KV length;
    /// rejected QSA rows are excluded by that length and overwritten next phase.
    pub fn commit_prefix(&self, ctx: &CudaContext, accepted: usize) -> Result<()> {
        let rows = self.input.shape().dims()[0];
        if !self.verifier || accepted > rows {
            return Err(Error::Contract("invalid decoder verifier prefix"));
        }
        if accepted == 0 {
            return Ok(());
        }
        if let (AttentionState::Gdn(state), AttentionPhase::Gdn(buffers)) =
            (&self.state.attention, &self.attention)
        {
            state.commit_prefix(ctx, buffers, accepted)?;
        }
        if let Some(ple) = &self.ple {
            ple.history.commit_prefix(ctx, accepted)?;
        }
        Ok(())
    }
}

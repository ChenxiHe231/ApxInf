//! Native single-layer MTP computation. Proposal scheduling, accepted-span
//! alignment, position publication and rollback belong to the request runner.
//! This composition remains pending complete-draft/checkpoint acceptance.
use super::{
    attention::{self, AttentionBuffers, AttentionCache},
    config::PrecisionProfile,
    draft_weights::DraftWeights,
    hyper_connection::{self, HyperConnectionBuffers},
    moe::{self, MoeBuffers},
    mtp_input::{MtpInputPhase, MtpInputWeights},
    qsa_indexer::{self, IndexerBuffers, IndexerCache, SelectionBuffers},
};
use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::ops::quantization::cast;
use apxinf_cuda_new::ops::{embedding_gather, gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{matrix_rows, zero_cuda};
use apxinf_cuda_new::{CudaContext, PreparedPagedSparseAttention};
use std::rc::Rc;

pub struct DraftState {
    main: AttentionCache,
    indexer: IndexerCache,
    flags: Tensor,
}
impl DraftState {
    pub(super) fn audit(
        &self,
        audit: &mut super::state_audit::StateAudit<'_>,
        position: usize,
    ) -> Result<()> {
        audit.attention("draft", &self.main, &self.indexer, position)?;
        audit.zero_flags("draft.flags", &self.flags)
    }

    pub fn new(ctx: &CudaContext, capacity: usize, profile: PrecisionProfile) -> Result<Rc<Self>> {
        let state = Self {
            main: AttentionCache::new(ctx, capacity, profile)?,
            indexer: IndexerCache::new(ctx, capacity, profile)?,
            flags: ctx.allocate_output(vec![1].into(), DType::I32)?,
        };
        state.reset_request_flags(ctx)?;
        Ok(Rc::new(state))
    }
    /// Reset flags at a request boundary. A separately reset committed length
    /// invalidates cached rows; this method does not publish or advance length.
    pub fn reset_request_flags(&self, ctx: &CudaContext) -> Result<()> {
        zero_cuda(ctx, &self.flags)
    }
    pub fn capacity(&self) -> usize {
        self.main.capacity()
    }
}

#[derive(Clone, Copy)]
pub enum DraftHeadRows {
    /// Complete logits for teacher-forcing/reference comparisons.
    All,
    /// One selected row after teacher-forcing the accepted span/prefill chunk.
    Last,
}
pub struct DraftPhase {
    weights: Rc<DraftWeights>,
    state: Rc<DraftState>,
    embedding_table: Tensor,
    head: Tensor,
    cos_sin: Tensor,
    /// Canonical public input bindings, updated before prepared execution.
    pub tokens: Tensor,
    pub position: Tensor,
    pub base_feedback: Tensor,
    pub draft_feedback: Tensor,
    embeddings: Tensor,
    input: MtpInputPhase,
    attention_hc: HyperConnectionBuffers,
    attention: AttentionBuffers,
    indexer: IndexerBuffers,
    selection: SelectionBuffers,
    sparse: PreparedPagedSparseAttention,
    after_attention: Tensor,
    mlp_hc: HyperConnectionBuffers,
    moe: MoeBuffers,
    /// Post-layer four-stream bus, before the final HC mixer. It remains on
    /// the device for later draft feedback or accepted target-hidden transport.
    pub hidden: Tensor,
    selected_hidden: Tensor,
    final_mixer: HyperConnectionBuffers,
    head_output: Tensor,
    /// Unnormalized FP32 scores. Linear greedy proposal selection is invariant
    /// to Edge's final per-row log-softmax; no probability/tree API is implied.
    pub logits: Tensor,
}
impl DraftPhase {
    pub fn new(
        ctx: &CudaContext,
        weights: Rc<DraftWeights>,
        state: Rc<DraftState>,
        embedding_table: &Tensor,
        head: &Tensor,
        cos_sin: &Tensor,
        rows: usize,
        profile: PrecisionProfile,
        head_rows: DraftHeadRows,
    ) -> Result<Self> {
        let dt = profile.nonquantized_dtype();
        if !(1..=128).contains(&rows)
            || rows > state.capacity()
            || embedding_table.shape().dims() != [248320, 2048]
            || head.shape().dims() != [248320, 2048]
            || embedding_table.dtype() != dt
            || head.dtype() != dt
            || embedding_table.device() != Device::Cuda(ctx.device_id())
            || head.device() != embedding_table.device()
            || cos_sin.shape().dims() != [state.capacity(), 64]
            || cos_sin.dtype() != DType::F32
            || cos_sin.device() != embedding_table.device()
            || weights.attention_hc.injection.is_none()
            || weights.mlp_hc.injection.is_none()
            || weights.final_mixer.injection.is_some()
            || weights.attention_hc.validate()? != dt
            || weights.mlp_hc.validate()? != dt
            || weights.final_mixer.validate()? != dt
        {
            return Err(Error::Contract("invalid bound Qwen4 draft profile"));
        }
        let tokens = ctx.allocate_output(vec![rows].into(), DType::I32)?;
        let position = ctx.allocate_output(vec![1].into(), DType::I32)?;
        let embeddings = ctx.allocate_output(vec![rows, 2048].into(), dt)?;
        let base_feedback = ctx.allocate_output(vec![rows, 4, 2048].into(), dt)?;
        let draft_feedback = ctx.allocate_output(vec![rows, 4, 2048].into(), dt)?;
        let input = MtpInputPhase::new(
            ctx,
            MtpInputWeights {
                embedding_norm: &weights.embedding_norm,
                hidden_norm: &weights.hidden_norm,
                embedding_projection: &weights.embedding_projection,
                hidden_projection: &weights.hidden_projection,
            },
            &embeddings,
            &base_feedback,
            &draft_feedback,
        )?;
        let attention_hc = HyperConnectionBuffers::new(ctx, rows, dt)?;
        let attention = AttentionBuffers::new(ctx, rows, profile)?;
        let indexer = IndexerBuffers::new(ctx, rows, profile)?;
        let selection = SelectionBuffers::new(ctx, rows, state.capacity())?;
        let sparse = attention::prepare_sparse_tile(
            ctx,
            &state.main,
            &attention,
            &selection.indices,
            &position,
            &state.flags,
            0,
            rows,
            false,
            false,
        )?;
        let after_attention = ctx.allocate_output(vec![rows, 4, 2048].into(), dt)?;
        let mlp_hc = HyperConnectionBuffers::new(ctx, rows, dt)?;
        let moe = MoeBuffers::new_dense(
            ctx,
            &mlp_hc.mixed,
            &weights.expert_gate_up,
            &weights.expert_down,
            &state.flags,
        )?;
        let hidden = ctx.allocate_output(vec![rows, 4, 2048].into(), dt)?;
        let selected_rows = match head_rows {
            DraftHeadRows::All => rows,
            DraftHeadRows::Last => 1,
        };
        let selected_hidden = match head_rows {
            DraftHeadRows::All => hidden.clone(),
            DraftHeadRows::Last => {
                matrix_rows(ctx, &hidden.reshape(vec![rows, 8192])?, rows - 1, 1)?
                    .reshape(vec![1, 4, 2048])?
            }
        };
        let final_mixer = HyperConnectionBuffers::new(ctx, selected_rows, dt)?;
        let head_output = ctx.allocate_output(vec![selected_rows, 248320].into(), dt)?;
        let logits = ctx.allocate_output(vec![selected_rows, 248320].into(), DType::F32)?;
        Ok(Self {
            weights,
            state,
            embedding_table: embedding_table.clone(),
            head: head.clone(),
            cos_sin: cos_sin.clone(),
            tokens,
            position,
            base_feedback,
            draft_feedback,
            embeddings,
            input,
            attention_hc,
            attention,
            indexer,
            selection,
            sparse,
            after_attention,
            mlp_hc,
            moe,
            hidden,
            selected_hidden,
            final_mixer,
            head_output,
            logits,
        })
    }
    /// All device buffers/views and kernel modules were prepared previously.
    /// The caller supplies aligned token/feedback spans and clears the unused
    /// feedback source explicitly. No position or accepted state is published.
    pub fn forward(&mut self, ctx: &CudaContext) -> Result<()> {
        embedding_gather(ctx, &self.embedding_table, &self.tokens, &self.embeddings)?;
        self.input.forward(ctx)?;
        hyper_connection::read(
            ctx,
            &self.weights.attention_hc,
            &self.input.output,
            &mut self.attention_hc,
        )?;
        attention::prepare(
            ctx,
            &self.weights.attention,
            &self.attention_hc.mixed,
            &self.cos_sin,
            &self.position,
            &self.state.flags,
            &self.state.main,
            &mut self.attention,
        )?;
        qsa_indexer::prepare(
            ctx,
            &self.weights.indexer,
            &self.attention_hc.mixed,
            &self.cos_sin,
            &self.position,
            &self.state.flags,
            &self.state.indexer,
            &mut self.indexer,
        )?;
        qsa_indexer::select(
            ctx,
            &self.indexer.query,
            &self.position,
            0,
            &self.state.flags,
            &self.state.indexer,
            &self.selection,
            None,
        )?;
        self.sparse.enqueue()?;
        attention::finish(ctx, &self.weights.attention, &mut self.attention)?;
        hyper_connection::write(
            ctx,
            &self.input.output,
            &self.attention.output,
            &self.attention_hc,
            &self.after_attention,
        )?;
        hyper_connection::read(
            ctx,
            &self.weights.mlp_hc,
            &self.after_attention,
            &mut self.mlp_hc,
        )?;
        moe::forward(ctx, &self.weights.dense_moe, &mut self.moe)?;
        hyper_connection::write(
            ctx,
            &self.after_attention,
            &self.moe.output,
            &self.mlp_hc,
            &self.hidden,
        )?;
        hyper_connection::read(
            ctx,
            &self.weights.final_mixer,
            &self.selected_hidden,
            &mut self.final_mixer,
        )?;
        let mut head = GemmArgs::new(&self.final_mixer.mixed, &self.head, &mut self.head_output);
        head.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, head)?;
        cast(ctx, &self.head_output, &self.logits)
    }
    pub fn error_flags(&self) -> &Tensor {
        &self.state.flags
    }
}

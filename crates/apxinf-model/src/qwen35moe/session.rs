//! Transactional sequence ownership for the Qwen3.5 target decoder.
//!
//! Every mutable recurrent/KV state has committed and shadow storage. A call
//! prepares the shadow, runs all 40 layers, synchronizes the CUDA stream and
//! only then swaps storage and advances the visible position. This gives
//! prefill/decode a strong error guarantee without host snapshots.

use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::{capture, ops, transfers, CapturedGraph, CudaContext};

use super::architecture::MixerKind;
use super::decoder::{
    DecoderOutput, DecoderPhase, DecoderScratch, FullAttentionBackend, HiddenSelection,
    LogitsSelection, Qwen35DecodePhase, Qwen35Decoder, Qwen35VerifyPhase, VerifyPhaseMode,
};
use super::device_weights::{DeviceMixerWeights, Qwen35DeviceWeights};
use super::forward::{GdnState, GdnStateCheckpoints};
use super::mtp_schedule::{MtpCommit, TokenId, QWEN35_MTP_VERIFY_ROWS};

/// Device MTP execution boundary. The schedule already decides which rows are
/// accepted; this trait owns the complete BF16 fusion, attention/cache, and
/// MoE executor around the native primitives. A conforming implementation
/// must stage draft work
/// without changing committed visibility, finish every fallible operation in
/// `prepare_commit`, and make `publish_commit` an allocation-free state swap.
/// The coordinator must synchronize `ctx` after each successful `prepare_*`
/// call and before either target or MTP state is published.
pub trait MtpBackend {
    type State;
    type PreparedPrefill;
    type PreparedCommit;

    fn allocate_state(&mut self, ctx: &CudaContext, capacity: usize) -> Result<Self::State>;

    fn reset_state(&mut self, ctx: &CudaContext, state: &mut Self::State) -> Result<()>;

    fn copy_state(
        &mut self,
        ctx: &CudaContext,
        source: &Self::State,
        destination: &mut Self::State,
    ) -> Result<()>;

    /// Fill the MTP layer's own KV cache from a base prompt. `weights` includes
    /// the shared token embedding/lm_head and `weights.mtp`; `target_hidden`
    /// contains all post-final-norm target rows returned by
    /// [`Qwen35Session::prepare_target_prefill`]. The canonical alignment is
    /// embeddings from `prompt_tokens[1..]` with target hidden rows
    /// `[..prompt_tokens.len()-1]` at MTP cache positions starting at zero.
    fn prepare_prefill(
        &mut self,
        ctx: &CudaContext,
        weights: &Qwen35DeviceWeights,
        shadow: &mut Self::State,
        prompt_tokens: &[TokenId],
        target_hidden: &apxinf_core::Tensor,
    ) -> Result<Self::PreparedPrefill>;

    /// Extend an already committed MTP prompt state with a new target-prefill
    /// chunk. `previous_target_hidden` is the final target row before the
    /// chunk; `target_hidden` contains every target row produced by the new
    /// chunk. Together they preserve the shifted teacher-forcing alignment:
    /// chunk token `i` consumes the target hidden row immediately before it.
    fn prepare_append_prefill(
        &mut self,
        ctx: &CudaContext,
        weights: &Qwen35DeviceWeights,
        committed: &Self::State,
        shadow: &mut Self::State,
        chunk_tokens: &[TokenId],
        previous_target_hidden: &apxinf_core::Tensor,
        target_hidden: &apxinf_core::Tensor,
    ) -> Result<Self::PreparedPrefill>;

    /// Allocation-free publication after both target prefill and MTP prefill
    /// have succeeded. The resulting logical MTP position equals the base
    /// prompt length `P`; physical MTP KV rows are `P-1` because teacher
    /// forcing aligns `prompt[1..]` with target hidden `[..P-1]`.
    fn publish_prefill(
        &mut self,
        committed: &mut Self::State,
        shadow: &mut Self::State,
        prepared: Self::PreparedPrefill,
    );

    /// Produce a one-to-three-token chain. `weights` includes the shared token
    /// embedding/lm_head and `weights.mtp`; `target_hidden` is the last
    /// committed post-final-norm target hidden row with shape `[1, hidden]`.
    fn draft(
        &mut self,
        ctx: &CudaContext,
        weights: &Qwen35DeviceWeights,
        committed: &Self::State,
        shadow: &mut Self::State,
        pending: TokenId,
        start_position: usize,
        target_hidden: &apxinf_core::Tensor,
        draft_steps: usize,
    ) -> Result<MtpDraft>;

    /// Finish the MTP half of a speculative transaction. `weights` is needed
    /// when full acceptance plus a bonus requires materializing the final
    /// proposal's BF16 KV row without another lm_head projection.
    fn prepare_commit(
        &mut self,
        ctx: &CudaContext,
        weights: &Qwen35DeviceWeights,
        shadow: &mut Self::State,
        contract: MtpCommit,
    ) -> Result<Self::PreparedCommit>;

    fn publish_commit(
        &mut self,
        committed: &mut Self::State,
        shadow: &mut Self::State,
        prepared: Self::PreparedCommit,
    );
}

/// Device-resident output of one MTP draft chain.
///
/// `verification_inputs` is `[pending, d0, d1, ...]` and can be consumed by
/// the target verifier without synchronizing the stream or staging proposal
/// IDs through the host. The compact proposal IDs are read only after target
/// verification has completed, when the host schedule needs them.
pub struct MtpDraft {
    proposals: Tensor,
    verification_inputs: Tensor,
}

impl MtpDraft {
    pub fn new(proposals: Tensor, verification_inputs: Tensor) -> Result<Self> {
        let draft_steps = proposals.shape().dims();
        let verify_rows = verification_inputs.shape().dims();
        if proposals.dtype() != apxinf_core::DType::I32
            || verification_inputs.dtype() != apxinf_core::DType::I32
            || proposals.device() != verification_inputs.device()
            || draft_steps.len() != 1
            || verify_rows.len() != 1
            || verify_rows[0] != draft_steps[0] + 1
        {
            return Err(invalid(
                "Qwen3.5 MTP draft tensors do not satisfy the device verification contract",
            ));
        }
        Ok(Self {
            proposals,
            verification_inputs,
        })
    }

    pub fn draft_steps(&self) -> usize {
        self.proposals.shape().dims()[0]
    }

    pub fn verification_inputs(&self) -> &Tensor {
        &self.verification_inputs
    }

    fn proposals(&self) -> &Tensor {
        &self.proposals
    }

    pub fn read_proposals(&self) -> Result<Vec<TokenId>> {
        let host = transfers::to_cpu(&self.proposals)?;
        host.as_i32()?
            .iter()
            .map(|&token| {
                u32::try_from(token)
                    .map_err(|_| invalid(format!("Qwen3.5 MTP argmax returned {token}")))
            })
            .collect()
    }
}
/// Opaque evidence that the fixed target-verification rows were
/// evaluated against a particular committed session epoch. Dropping it aborts
/// the target half of the speculative transaction.
pub struct TargetVerification {
    epoch: u64,
    shadow_generation: u64,
    start_position: usize,
    input_rows: usize,
    predictions: Tensor,
    acceptance: Tensor,
    final_output: DecoderOutput,
}

impl TargetVerification {
    pub fn resolve(&self, ctx: &CudaContext, draft: &MtpDraft) -> Result<MtpResolution> {
        if draft.draft_steps() + 1 != self.input_rows {
            return Err(invalid(
                "Qwen3.5 draft and target verification row counts diverged",
            ));
        }
        ops::qwen35_mtp_accept(
            ctx,
            ops::Qwen35MtpAcceptArgs {
                proposals: draft.proposals(),
                target_predictions: &self.predictions,
                output: &self.acceptance,
            },
        )?;
        let host = transfers::to_cpu(&self.acceptance)?;
        MtpResolution::from_packed(host.as_i32()?, draft.draft_steps())
    }
}

pub struct MtpResolution {
    pub accepted_proposals: usize,
    pub proposals: Vec<TokenId>,
    pub predictions: Vec<TokenId>,
}

impl MtpResolution {
    fn from_packed(packed: &[i32], draft_steps: usize) -> Result<Self> {
        if packed.len() != ops::QWEN35_MTP_ACCEPT_OUTPUT_I32
            || !(1..=super::mtp_schedule::QWEN35_MTP_DRAFT_STEPS).contains(&draft_steps)
        {
            return Err(invalid("Qwen3.5 packed MTP acceptance shape is invalid"));
        }
        let accepted_proposals = usize::try_from(packed[0])
            .map_err(|_| invalid("Qwen3.5 packed MTP accepted count is negative"))?;
        if accepted_proposals > draft_steps {
            return Err(invalid("Qwen3.5 packed MTP accepted count is too large"));
        }
        let decode = |values: &[i32]| {
            values
                .iter()
                .map(|&token| {
                    u32::try_from(token).map_err(|_| {
                        invalid(format!("Qwen3.5 MTP argmax returned negative ID {token}"))
                    })
                })
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            accepted_proposals,
            proposals: decode(&packed[1..1 + draft_steps])?,
            predictions: decode(
                &packed[1 + super::mtp_schedule::QWEN35_MTP_DRAFT_STEPS
                    ..1 + super::mtp_schedule::QWEN35_MTP_DRAFT_STEPS + draft_steps + 1],
            )?,
        })
    }
}

/// Prepared target state whose fallible replay/synchronize work is complete.
/// A coordinator can now prepare the MTP commit and publish both shadows.
pub struct PreparedTargetCommit {
    epoch: u64,
    shadow_generation: u64,
    end_position: usize,
    output: DecoderOutput,
}

impl PreparedTargetCommit {
    pub fn output(&self) -> &DecoderOutput {
        &self.output
    }
}

/// Prepared target prompt whose kernels and synchronize have succeeded but
/// whose GDN/KV shadow is not visible yet. This lets an MTP coordinator prepare
/// its teacher-forcing prefill before atomically publishing both state trees.
pub struct PreparedTargetPrefill {
    epoch: u64,
    shadow_generation: u64,
    start_position: usize,
    end_position: usize,
    output: DecoderOutput,
}

/// Fixed-address verifier resources for one adaptive MTP depth. Draft depths
/// 1/2/3 require target verifier row counts 2/3/4 respectively; keeping an
/// independent scratch/checkpoint/graph set for each shape avoids padding a
/// shallow round up to the maximum and doing work that the policy rejected.
struct VerifyProfile {
    rows: usize,
    gdn_checkpoints: Vec<GdnStateCheckpoints>,
    scratch: DecoderScratch,
    committed_phases: Option<Vec<Qwen35VerifyPhase>>,
    shadow_phases: Option<Vec<Qwen35VerifyPhase>>,
    predictions: Tensor,
    acceptance: Tensor,
    // All phase graphs are declared first and drop before this storage.
    argmax_workspace: Option<ops::ArgmaxWorkspace>,
}

impl PreparedTargetPrefill {
    pub fn output(&self) -> &DecoderOutput {
        &self.output
    }
}

/// One independent text sequence. Sessions must not be shared by concurrent
/// requests; serving should allocate or pool one session per active sequence.
pub struct Qwen35Session<B: FullAttentionBackend> {
    // Destroy graphs before the fixed physical state banks they reference.
    to_shadow_verify_copy: Option<CapturedGraph>,
    to_committed_verify_copy: Option<CapturedGraph>,
    attention: B,
    committed_gdn: Vec<GdnState>,
    shadow_gdn: Vec<GdnState>,
    committed_attention: Vec<B::Cache>,
    shadow_attention: Vec<B::Cache>,
    /// Prefix of the inactive cache bank known to equal the committed bank.
    shadow_attention_valid: usize,
    /// Skip the per-step transactional shadow copy for non-speculative decode.
    /// Set by the coordinator: off while a speculative round can be rejected,
    /// on for plain scalar decode. See `decode`.
    decode_in_place: bool,
    /// Persistent one-row workspace for ordinary decode. Variable-size prefill
    /// deliberately keeps using call-sized temporary scratch.
    decode_scratch: DecoderScratch,
    /// Graph sets follow their physical GDN state banks when transactions
    /// publish by swapping committed and shadow storage.
    committed_decode_phases: Option<Vec<Qwen35DecodePhase>>,
    shadow_decode_phases: Option<Vec<Qwen35DecodePhase>>,
    /// One prepared target-verification profile for each draft depth 1/2/3.
    verify_profiles: Vec<VerifyProfile>,
    capacity: usize,
    position: usize,
    epoch: u64,
    shadow_generation: u64,
}

/// Device-resident checkpoint for one committed target prefix.
///
/// The checkpoint owns independent storage: later decode transactions may
/// freely swap and overwrite the session's committed/shadow banks without
/// invalidating a reusable prefix. Only rows before `position` are defined in
/// the attention caches.
pub struct Qwen35SessionSnapshot<C> {
    gdn: Vec<GdnState>,
    attention: Vec<C>,
    capacity: usize,
    position: usize,
}

impl<B: FullAttentionBackend> Qwen35Session<B> {
    pub fn new(
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        mut attention: B,
        capacity: usize,
    ) -> Result<Self> {
        decoder.validate_weights(weights)?;
        let architecture = decoder.architecture();
        if capacity == 0 || capacity > architecture.max_position_embeddings {
            return Err(invalid(format!(
                "Qwen3.5 session capacity must be in 1..={}, got {capacity}",
                architecture.max_position_embeddings
            )));
        }
        let mut committed_gdn = Vec::with_capacity(architecture.gdn_layers().count());
        let mut shadow_gdn = Vec::with_capacity(architecture.gdn_layers().count());
        let mut committed_attention =
            Vec::with_capacity(architecture.full_attention_layers().count());
        let mut shadow_attention = Vec::with_capacity(architecture.full_attention_layers().count());

        for (layer, resident) in architecture.layers.iter().zip(&weights.layers) {
            match (&layer.mixer, &resident.mixer) {
                (MixerKind::Gdn(_), DeviceMixerWeights::Gdn(_)) => {
                    committed_gdn.push(GdnState::with_storage(ctx, weights.embedding.dtype())?);
                    shadow_gdn.push(GdnState::with_storage(ctx, weights.embedding.dtype())?);
                }
                (
                    MixerKind::FullAttention(geometry),
                    DeviceMixerWeights::FullAttention(full_attention),
                ) => {
                    let scales = full_attention.kv_cache_scales;
                    let committed =
                        attention.allocate_cache(ctx, layer.index, *geometry, capacity, scales)?;
                    let shadow =
                        attention.allocate_cache(ctx, layer.index, *geometry, capacity, scales)?;
                    committed_attention.push(committed);
                    shadow_attention.push(shadow);
                }
                _ => {
                    return Err(invalid(format!(
                        "Qwen3.5 layer {} mixer changed after validation",
                        layer.index
                    )));
                }
            }
        }

        for (committed, shadow) in committed_gdn.iter_mut().zip(shadow_gdn.iter_mut()) {
            committed.bind_verify_source_from(shadow);
            shadow.bind_verify_source_from(committed);
        }

        let gdn_layers = architecture.gdn_layers().count();
        let mut verify_profiles = Vec::with_capacity(QWEN35_MTP_VERIFY_ROWS - 1);
        for rows in 2..=QWEN35_MTP_VERIFY_ROWS {
            let mut gdn_checkpoints = Vec::with_capacity(gdn_layers);
            for _ in 0..gdn_layers {
                gdn_checkpoints.push(GdnStateCheckpoints::with_storage(
                    ctx,
                    rows,
                    weights.embedding.dtype(),
                )?);
            }
            let prediction_zeros = vec![0i32; rows];
            let prediction_zeros = Tensor::from_i32(vec![rows], &prediction_zeros)?;
            let acceptance_zeros = vec![0i32; ops::QWEN35_MTP_ACCEPT_OUTPUT_I32];
            let acceptance_zeros =
                Tensor::from_i32(vec![ops::QWEN35_MTP_ACCEPT_OUTPUT_I32], &acceptance_zeros)?;
            verify_profiles.push(VerifyProfile {
                rows,
                gdn_checkpoints,
                scratch: decoder.allocate_verify_scratch(ctx, rows)?,
                committed_phases: None,
                shadow_phases: None,
                predictions: transfers::to_cuda_on_stream(ctx, prediction_zeros)?,
                acceptance: transfers::to_cuda_on_stream(ctx, acceptance_zeros)?,
                argmax_workspace: super::decoder::argmax_workspace(ctx, weights.embedding.dtype())?,
            });
        }
        let mut session = Self {
            to_shadow_verify_copy: None,
            to_committed_verify_copy: None,
            attention,
            committed_gdn,
            shadow_gdn,
            committed_attention,
            shadow_attention,
            shadow_attention_valid: 0,
            decode_in_place: false,
            decode_scratch: decoder.allocate_decode_scratch(ctx)?,
            committed_decode_phases: None,
            shadow_decode_phases: None,
            verify_profiles,
            capacity,
            position: 0,
            epoch: 0,
            shadow_generation: 0,
        };
        let cuda_graphs = decoder.thor_dynamic_fp8_decode()
            || decoder.thor_bf16_decode_graphs()
            || std::env::var("APXINF_QWEN35_CUDA_GRAPHS").as_deref() == Ok("1");
        let eager_verify_sessions = !cuda_graphs
            && std::env::var("APXINF_QWEN35_VERIFY_EXECUTION_SESSIONS").as_deref() == Ok("1");
        if cuda_graphs {
            session.committed_decode_phases = Some(decoder.capture_decode_phases(
                ctx,
                weights,
                &session.committed_gdn,
                &mut session.decode_scratch,
            )?);
            session.shadow_decode_phases = Some(decoder.capture_decode_phases(
                ctx,
                weights,
                &session.shadow_gdn,
                &mut session.decode_scratch,
            )?);
        }
        if let Some(mode) = VerifyPhaseMode::from_flags(cuda_graphs, eager_verify_sessions) {
            for profile in &mut session.verify_profiles {
                if session.attention.requires_rowwise_verification() {
                    continue;
                }
                profile.scratch.set_scalar_projection_order(
                    session.attention.uses_scalar_order_verification(),
                );
                profile.committed_phases = Some(decoder.prepare_verify_phases(
                    ctx,
                    weights,
                    &mut session.attention,
                    &mut session.committed_attention,
                    &session.committed_gdn,
                    &profile.gdn_checkpoints,
                    profile.rows,
                    0,
                    &mut profile.scratch,
                    mode,
                )?);
                profile.shadow_phases = Some(decoder.prepare_verify_phases(
                    ctx,
                    weights,
                    &mut session.attention,
                    &mut session.shadow_attention,
                    &session.shadow_gdn,
                    &profile.gdn_checkpoints,
                    profile.rows,
                    0,
                    &mut profile.scratch,
                    mode,
                )?);
            }
        }
        if cuda_graphs {
            if std::env::var("APXINF_QWEN35_VERIFY_GRAPHS").as_deref() == Ok("1") {
                decoder.verify_decode_phases(
                    ctx,
                    weights,
                    &session.committed_gdn,
                    session
                        .committed_decode_phases
                        .as_deref()
                        .expect("committed graphs were captured"),
                    &session.shadow_gdn,
                    session
                        .shadow_decode_phases
                        .as_deref()
                        .expect("shadow graphs were captured"),
                    &mut session.decode_scratch,
                )?;
            }
        }
        if cuda_graphs {
            ctx.synchronize().map_err(Error::Cuda)?;
            session.to_shadow_verify_copy = Some(capture(ctx, || {
                for (source, destination) in session.committed_gdn.iter().zip(&session.shadow_gdn) {
                    destination.copy_for_verify_from(ctx, source)?;
                }
                Ok(())
            })?);
            session.to_committed_verify_copy = Some(capture(ctx, || {
                for (source, destination) in session.shadow_gdn.iter().zip(&session.committed_gdn) {
                    destination.copy_for_verify_from(ctx, source)?;
                }
                Ok(())
            })?);
        }
        session.reset_all_storage(ctx)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(session)
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn attention_backend(&self) -> &B {
        &self.attention
    }

    /// Allocate one independent prefix checkpoint with the same geometry as
    /// this session. Allocation happens once when context reuse is enabled.
    pub fn allocate_snapshot(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        capacity: usize,
    ) -> Result<Qwen35SessionSnapshot<B::Cache>> {
        if capacity == 0 || capacity > self.capacity {
            return Err(invalid("Qwen3.5 target snapshot capacity is invalid"));
        }
        let architecture = decoder.architecture();
        let mut gdn = Vec::with_capacity(architecture.gdn_layers().count());
        let mut attention = Vec::with_capacity(architecture.full_attention_layers().count());
        for (layer, resident) in architecture.layers.iter().zip(&weights.layers) {
            match (&layer.mixer, &resident.mixer) {
                (MixerKind::Gdn(_), DeviceMixerWeights::Gdn(_)) => {
                    gdn.push(GdnState::with_storage(ctx, weights.embedding.dtype())?);
                }
                (
                    MixerKind::FullAttention(geometry),
                    DeviceMixerWeights::FullAttention(full_attention),
                ) => {
                    let scales = full_attention.kv_cache_scales;
                    attention.push(self.attention.allocate_cache(
                        ctx,
                        layer.index,
                        *geometry,
                        capacity,
                        scales,
                    )?);
                }
                _ => {
                    return Err(invalid(format!(
                        "Qwen3.5 layer {} mixer changed after validation",
                        layer.index
                    )));
                }
            }
        }
        Ok(Qwen35SessionSnapshot {
            gdn,
            attention,
            capacity,
            position: 0,
        })
    }

    /// Copy the currently committed target prefix into an independent
    /// checkpoint. The copy is ordered on `ctx`; callers synchronize before
    /// publishing the checkpoint's token identity.
    pub fn capture_snapshot(
        &mut self,
        ctx: &CudaContext,
        snapshot: &mut Qwen35SessionSnapshot<B::Cache>,
    ) -> Result<()> {
        if self.position > snapshot.capacity
            || snapshot.gdn.len() != self.committed_gdn.len()
            || snapshot.attention.len() != self.committed_attention.len()
        {
            return Err(invalid("Qwen3.5 target snapshot geometry mismatch"));
        }
        for (destination, source) in snapshot.gdn.iter().zip(&self.committed_gdn) {
            destination.copy_from(ctx, source)?;
        }
        for (source, destination) in self.committed_attention.iter().zip(&mut snapshot.attention) {
            self.attention
                .copy_cache_range(ctx, source, destination, 0..self.position)?;
        }
        ctx.synchronize().map_err(Error::Cuda)?;
        snapshot.position = self.position;
        Ok(())
    }

    /// Restore a committed target prefix from an independent checkpoint.
    /// Stale rows beyond the checkpoint position remain unreachable and are
    /// overwritten if the sequence later grows into them.
    pub fn restore_snapshot(
        &mut self,
        ctx: &CudaContext,
        snapshot: &Qwen35SessionSnapshot<B::Cache>,
    ) -> Result<()> {
        if snapshot.position == 0
            || snapshot.position > self.capacity
            || snapshot.position > snapshot.capacity
            || snapshot.gdn.len() != self.committed_gdn.len()
            || snapshot.attention.len() != self.committed_attention.len()
        {
            return Err(invalid("Qwen3.5 target snapshot is empty or incompatible"));
        }
        for (destination, source) in self.committed_gdn.iter().zip(&snapshot.gdn) {
            destination.copy_from(ctx, source)?;
        }
        for (source, destination) in snapshot.attention.iter().zip(&mut self.committed_attention) {
            self.attention
                .copy_cache_range(ctx, source, destination, 0..snapshot.position)?;
        }
        ctx.synchronize().map_err(Error::Cuda)?;
        self.position = snapshot.position;
        self.epoch = self
            .epoch
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 session epoch overflow"))?;
        // The inactive bank contains unrelated history. The next append will
        // copy the complete restored prefix before executing new rows.
        self.shadow_attention_valid = 0;
        Ok(())
    }

    /// Replace the current sequence with `token_ids`. Existing committed state
    /// remains visible if any allocation, kernel, backend call or synchronize
    /// fails.
    pub fn prefill(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
    ) -> Result<DecoderOutput> {
        self.validate_capacity(0, token_ids.len())?;
        self.bump_shadow_generation()?;
        self.prepare_empty_shadow(ctx)?;
        let output = self.run_shadow(
            ctx,
            decoder,
            weights,
            token_ids,
            0,
            DecoderPhase::Prefill,
            LogitsSelection::Last,
            HiddenSelection::Last,
        )?;
        self.publish_shadow(output.end_position, 0)?;
        Ok(output)
    }

    pub(super) fn attention_mut(&mut self) -> &mut B {
        &mut self.attention
    }

    /// Image prefill keeps the ordinary shadow-state publication contract.
    pub(super) fn prefill_image(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
        embeddings: &Tensor,
        start_position: usize,
    ) -> Result<DecoderOutput> {
        if start_position != 0 && start_position != self.position {
            return Err(invalid(
                "image append position differs from committed state",
            ));
        }
        self.validate_capacity(start_position, token_ids.len())?;
        self.bump_shadow_generation()?;
        if start_position == 0 {
            self.prepare_empty_shadow(ctx)?;
        } else {
            self.prepare_shadow_from_committed(ctx)?;
        }
        let output = decoder.run_image_prefill(
            ctx,
            weights,
            &mut self.attention,
            &mut self.shadow_attention,
            &self.shadow_gdn,
            token_ids,
            embeddings,
            start_position,
            HiddenSelection::Last,
        )?;
        ctx.synchronize().map_err(Error::Cuda)?;
        self.publish_shadow(output.end_position, start_position)?;
        Ok(output)
    }

    /// Append a multi-token prefill chunk to the committed sequence. Unlike
    /// `forward(start>0)`, this retains the batched prefill kernels instead of
    /// degrading the chunk into a scalar decode loop.
    pub fn append_prefill(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
    ) -> Result<DecoderOutput> {
        if self.position == 0 {
            return Err(invalid(
                "Qwen3.5 append prefill requires a committed prefix",
            ));
        }
        let start_position = self.position;
        self.validate_capacity(start_position, token_ids.len())?;
        self.bump_shadow_generation()?;
        self.prepare_shadow_from_committed(ctx)?;
        let output = self.run_shadow(
            ctx,
            decoder,
            weights,
            token_ids,
            start_position,
            DecoderPhase::Prefill,
            LogitsSelection::Last,
            HiddenSelection::Last,
        )?;
        self.publish_shadow(output.end_position, start_position)?;
        Ok(output)
    }

    /// Base `LlmTrait::forward(start=0)` compatibility path. Unlike serving
    /// prefill, this materializes one logit and hidden-state row per prompt
    /// token while keeping the same transactional state publication
    /// semantics. The decoder scratch contract requires hidden coverage for
    /// every selected logit row; callers may discard the extra hidden rows.
    pub fn prefill_all_logits(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
    ) -> Result<DecoderOutput> {
        self.validate_capacity(0, token_ids.len())?;
        self.bump_shadow_generation()?;
        self.prepare_empty_shadow(ctx)?;
        let output = self.run_shadow(
            ctx,
            decoder,
            weights,
            token_ids,
            0,
            DecoderPhase::Prefill,
            LogitsSelection::All,
            HiddenSelection::All,
        )?;
        self.publish_shadow(output.end_position, 0)?;
        Ok(output)
    }

    /// Prepare the target half of an MTP-enabled prompt transaction. It
    /// materializes every normalized target hidden row (needed to prefill the
    /// draft layer's own KV cache) while projecting only the final logit row.
    /// No target state or position becomes visible until
    /// [`Self::publish_target_prefill`] is called.
    pub fn prepare_target_prefill(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
    ) -> Result<PreparedTargetPrefill> {
        self.validate_capacity(0, token_ids.len())?;
        self.bump_shadow_generation()?;
        self.prepare_empty_shadow(ctx)?;
        let output = self.run_shadow(
            ctx,
            decoder,
            weights,
            token_ids,
            0,
            DecoderPhase::Prefill,
            LogitsSelection::Last,
            HiddenSelection::All,
        )?;
        self.epoch
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 session epoch overflow"))?;
        Ok(PreparedTargetPrefill {
            epoch: self.epoch,
            shadow_generation: self.shadow_generation,
            start_position: 0,
            end_position: output.end_position,
            output,
        })
    }

    /// Prepare image target state and all hidden rows for shifted MTP teacher forcing.
    pub(super) fn prepare_target_image_prefill(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
        embeddings: &Tensor,
        start_position: usize,
    ) -> Result<PreparedTargetPrefill> {
        if start_position != 0 && start_position != self.position {
            return Err(invalid(
                "image append position differs from committed state",
            ));
        }
        self.validate_capacity(start_position, token_ids.len())?;
        self.bump_shadow_generation()?;
        if start_position == 0 {
            self.prepare_empty_shadow(ctx)?;
        } else {
            self.prepare_shadow_from_committed(ctx)?;
        }
        let output = decoder.run_image_prefill(
            ctx,
            weights,
            &mut self.attention,
            &mut self.shadow_attention,
            &self.shadow_gdn,
            token_ids,
            embeddings,
            start_position,
            HiddenSelection::All,
        )?;
        self.epoch
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 session epoch overflow"))?;
        Ok(PreparedTargetPrefill {
            epoch: self.epoch,
            shadow_generation: self.shadow_generation,
            start_position,
            end_position: output.end_position,
            output,
        })
    }

    /// Prepare a target chunk on top of the committed prefix while retaining
    /// all new hidden rows needed to extend the MTP teacher-forcing cache.
    pub fn prepare_target_append_prefill(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
    ) -> Result<PreparedTargetPrefill> {
        if self.position == 0 {
            return Err(invalid(
                "Qwen3.5 target append prefill requires a committed prefix",
            ));
        }
        let start_position = self.position;
        self.validate_capacity(start_position, token_ids.len())?;
        self.bump_shadow_generation()?;
        self.prepare_shadow_from_committed(ctx)?;
        let output = self.run_shadow(
            ctx,
            decoder,
            weights,
            token_ids,
            start_position,
            DecoderPhase::Prefill,
            LogitsSelection::Last,
            HiddenSelection::All,
        )?;
        self.epoch
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 session epoch overflow"))?;
        Ok(PreparedTargetPrefill {
            epoch: self.epoch,
            shadow_generation: self.shadow_generation,
            start_position,
            end_position: output.end_position,
            output,
        })
    }

    /// Publish a prepared target prompt after MTP teacher-forcing prefill has
    /// also prepared successfully. Only state-vector swaps and scalar writes
    /// occur here.
    pub fn publish_target_prefill(
        &mut self,
        prepared: PreparedTargetPrefill,
    ) -> Result<DecoderOutput> {
        if prepared.epoch != self.epoch
            || prepared.shadow_generation != self.shadow_generation
            || prepared.end_position <= prepared.start_position
            || prepared.output.start_position != prepared.start_position
            || prepared.output.end_position != prepared.end_position
            || prepared.output.hidden_rows != prepared.end_position - prepared.start_position
        {
            return Err(invalid("stale Qwen3.5 prepared target prefill"));
        }
        self.publish_shadow(prepared.end_position, prepared.start_position)?;
        Ok(prepared.output)
    }

    /// Append exactly one autoregressive input token.
    pub fn decode(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_id: u32,
    ) -> Result<DecoderOutput> {
        if self.position == 0 {
            return Err(invalid("Qwen3.5 decode requires a committed prompt"));
        }
        let start_position = self.position;
        self.validate_capacity(start_position, 1)?;
        self.bump_shadow_generation()?;
        // APXINF_QWEN35_DECODE_TIMING=1 splits a decode step into the
        // transactional shadow copy and the forward itself. Each half is
        // bracketed by a synchronize, so the figures are attributable but the
        // total is inflated relative to real throughput.
        let timing = std::env::var_os("APXINF_QWEN35_DECODE_TIMING").is_some();
        if timing {
            ctx.synchronize().map_err(Error::Cuda)?;
        }
        let at = std::time::Instant::now();
        // Scalar decode commits unconditionally: there is no rejected-token
        // path, so the shadow bank it runs into is published every time. The
        // copy that seeds it therefore duplicates all thirty GDN recurrent
        // states on every token to produce a bank that is immediately made
        // committed. Measured at 0.844 ms of a 19.42 ms step, which is 4.3%
        // spent reproducing state the step already owns.
        //
        // `decode_in_place` instead runs on the committed banks and only
        // advances the position. The success path is identical. What it gives
        // up is the rollback guarantee: a failure mid-forward leaves the
        // committed GDN state partially advanced, so the session is finished
        // rather than merely erroring. The caller records that through
        // `reset_error`, which already exists for exactly this. Speculation
        // keeps the transactional path, because there a verified round can be
        // rejected and the pre-round state must survive.
        if self.decode_in_place {
            let output =
                self.run_committed_decode(ctx, decoder, weights, token_id, start_position)?;
            if timing {
                ctx.synchronize().map_err(Error::Cuda)?;
                eprintln!("[decode] shadow 0.000 ms (in place)");
                eprintln!(
                    "[decode] forward {:.3} ms",
                    at.elapsed().as_secs_f64() * 1e3
                );
            }
            self.position = output.end_position;
            self.shadow_attention_valid = self.shadow_attention_valid.min(self.position);
            return Ok(output);
        }
        self.prepare_shadow_from_committed(ctx)?;
        if timing {
            ctx.synchronize().map_err(Error::Cuda)?;
            eprintln!("[decode] shadow {:.3} ms", at.elapsed().as_secs_f64() * 1e3);
        }
        let at = std::time::Instant::now();
        let output = self.run_shadow(
            ctx,
            decoder,
            weights,
            &[token_id],
            start_position,
            DecoderPhase::Decode,
            LogitsSelection::Last,
            HiddenSelection::Last,
        )?;
        if timing {
            ctx.synchronize().map_err(Error::Cuda)?;
            eprintln!(
                "[decode] forward {:.3} ms",
                at.elapsed().as_secs_f64() * 1e3
            );
        }
        self.publish_shadow(output.end_position, start_position)?;
        Ok(output)
    }

    /// Evaluate all target-verification rows in one fixed-shape forward
    /// without changing committed state or position.
    ///
    /// This is the exact base-model half required by `mtp_schedule`: an MTP
    /// executor can draft two tokens, call this method with
    /// `[pending,d0,d1]`, and derive three target predictions. It is
    /// Each GDN layer records the state after every row, allowing partial
    /// acceptance to select the correct recurrent boundary without replaying
    /// the target model.
    pub fn verify_target_chunk_device(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &Tensor,
    ) -> Result<TargetVerification> {
        if self.position == 0 {
            return Err(invalid(
                "Qwen3.5 target verification requires a committed prompt",
            ));
        }
        let token_dims = token_ids.shape().dims();
        if token_ids.device() != apxinf_core::Device::Cuda(ctx.device_id())
            || token_ids.dtype() != apxinf_core::DType::I32
            || token_dims.len() != 1
        {
            return Err(invalid(
                "Qwen3.5 target verification token IDs must be a CUDA I32 vector",
            ));
        }
        let input_rows = token_dims[0];
        if !(2..=QWEN35_MTP_VERIFY_ROWS).contains(&input_rows) {
            return Err(invalid(format!(
                "Qwen3.5 MTP verification requires 2..={QWEN35_MTP_VERIFY_ROWS} rows, got {}",
                input_rows
            )));
        }
        let start_position = self.position;
        self.validate_capacity(start_position, input_rows)?;
        self.bump_shadow_generation()?;
        let rowwise = self.attention.requires_rowwise_verification();
        let scalar_order = self.attention.uses_scalar_order_verification();
        // Scalar decode updates the destination recurrent state in place. Only
        // the batched verifier can read it directly from the committed bank.
        self.prepare_shadow_from_committed_impl(ctx, !rowwise)?;
        let profile_index = input_rows - 2;
        let profile = self
            .verify_profiles
            .get_mut(profile_index)
            .ok_or_else(|| invalid("Qwen3.5 verifier profile is unavailable"))?;
        if profile.rows != input_rows {
            return Err(invalid("Qwen3.5 verifier profile row count changed"));
        }
        profile.scratch.set_scalar_projection_order(scalar_order);
        let final_output = if rowwise {
            decoder.run_verify_rows_device(
                ctx,
                weights,
                &mut self.attention,
                &mut self.shadow_attention,
                &self.shadow_gdn,
                &profile.gdn_checkpoints,
                token_ids,
                start_position,
                &mut profile.scratch,
                &mut self.decode_scratch,
                self.shadow_decode_phases.as_deref(),
            )?
        } else {
            decoder.run_verify_reusing_device(
                ctx,
                weights,
                &mut self.attention,
                &mut self.shadow_attention,
                &self.shadow_gdn,
                &profile.gdn_checkpoints,
                token_ids,
                start_position,
                &mut profile.scratch,
                profile.shadow_phases.as_deref(),
            )?
        };
        final_output.enqueue_greedy_token_ids_with_workspace(
            ctx,
            &profile.predictions,
            0,
            profile.argmax_workspace.as_ref(),
        )?;
        Ok(TargetVerification {
            epoch: self.epoch,
            shadow_generation: self.shadow_generation,
            start_position,
            input_rows,
            predictions: profile.predictions.clone(),
            acceptance: profile.acceptance.clone(),
            final_output,
        })
    }

    /// Complete all fallible target-side work for a speculative commit.
    /// Partial acceptance selects the saved GDN state after `committed_rows`
    /// and the matching hidden row. No target-model replay or committed-state
    /// mutation occurs here.
    pub fn prepare_target_commit(
        &mut self,
        ctx: &CudaContext,
        _decoder: &Qwen35Decoder,
        _weights: &Qwen35DeviceWeights,
        verification: TargetVerification,
        committed_rows: usize,
    ) -> Result<PreparedTargetCommit> {
        self.validate_verification(&verification)?;
        if committed_rows == 0 || committed_rows > verification.input_rows {
            return Err(invalid(format!(
                "Qwen3.5 target commit rows must be in 1..={}, got {committed_rows}",
                verification.input_rows
            )));
        }
        if committed_rows < verification.input_rows {
            let row = committed_rows - 1;
            let profile = self
                .verify_profiles
                .get(verification.input_rows - 2)
                .ok_or_else(|| invalid("Qwen3.5 verifier profile is unavailable"))?;
            for (checkpoint, shadow) in profile.gdn_checkpoints.iter().zip(&self.shadow_gdn) {
                checkpoint.copy_row_to(ctx, row, shadow)?;
            }
        }
        let output = verification.final_output.into_row(committed_rows - 1)?;
        let end_position = verification
            .start_position
            .checked_add(committed_rows)
            .ok_or_else(|| invalid("Qwen3.5 target commit position overflow"))?;
        self.epoch
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 session epoch overflow"))?;
        Ok(PreparedTargetCommit {
            epoch: verification.epoch,
            shadow_generation: verification.shadow_generation,
            end_position,
            output,
        })
    }

    /// Publish a target shadow after the coordinator has also prepared the MTP
    /// side. This performs only vector swaps and scalar assignments.
    pub fn publish_target_commit(
        &mut self,
        prepared: PreparedTargetCommit,
    ) -> Result<DecoderOutput> {
        let output_end = prepared.output.start_position.checked_add(1);
        if prepared.epoch != self.epoch
            || prepared.shadow_generation != self.shadow_generation
            || prepared.end_position <= self.position
            || prepared.output.rows != 1
            || prepared.output.hidden_rows != 1
            || prepared.output.end_position != prepared.end_position
            || output_end != Some(prepared.end_position)
        {
            return Err(invalid("stale Qwen3.5 prepared target commit"));
        }
        let preserved_prefix = self.position;
        self.publish_shadow(prepared.end_position, preserved_prefix)?;
        Ok(prepared.output)
    }

    /// Choose between in-place and transactional decode. Speculation must keep
    /// the transactional path so a rejected round can be rolled back.
    pub fn set_decode_in_place(&mut self, enabled: bool) {
        self.decode_in_place = enabled;
    }

    /// Clear the sequence. Reset is also transactional with respect to the
    /// visible position: only shadow storage is cleared, and it becomes
    /// committed after every reset and the stream synchronize succeeds.
    pub fn reset(&mut self, ctx: &CudaContext) -> Result<()> {
        self.bump_shadow_generation()?;
        self.prepare_empty_shadow(ctx)?;
        ctx.synchronize().map_err(Error::Cuda)?;
        self.publish_shadow(0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_shadow(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
        start_position: usize,
        phase: DecoderPhase,
        logits_selection: LogitsSelection,
        hidden_selection: HiddenSelection,
    ) -> Result<DecoderOutput> {
        let output = self.run_shadow_enqueued(
            ctx,
            decoder,
            weights,
            token_ids,
            start_position,
            phase,
            logits_selection,
            hidden_selection,
        )?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(output)
    }

    /// Run one decode row directly on the committed banks. See `decode`.
    fn run_committed_decode(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_id: u32,
        start_position: usize,
    ) -> Result<DecoderOutput> {
        let output = decoder.run_decode_reusing(
            ctx,
            weights,
            &mut self.attention,
            &mut self.committed_attention,
            &self.committed_gdn,
            &[token_id],
            start_position,
            &mut self.decode_scratch,
            self.committed_decode_phases.as_deref(),
        )?;
        ctx.synchronize().map_err(Error::Cuda)?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_shadow_enqueued(
        &mut self,
        ctx: &CudaContext,
        decoder: &Qwen35Decoder,
        weights: &Qwen35DeviceWeights,
        token_ids: &[u32],
        start_position: usize,
        phase: DecoderPhase,
        logits_selection: LogitsSelection,
        hidden_selection: HiddenSelection,
    ) -> Result<DecoderOutput> {
        let output = match phase {
            DecoderPhase::Decode => {
                if logits_selection != LogitsSelection::Last
                    || hidden_selection != HiddenSelection::Last
                {
                    return Err(invalid(
                        "Qwen3.5 reusable decode supports only last-row logits and hidden state",
                    ));
                }
                decoder.run_decode_reusing(
                    ctx,
                    weights,
                    &mut self.attention,
                    &mut self.shadow_attention,
                    &self.shadow_gdn,
                    token_ids,
                    start_position,
                    &mut self.decode_scratch,
                    self.shadow_decode_phases.as_deref(),
                )?
            }
            DecoderPhase::Prefill => decoder.run(
                ctx,
                weights,
                &mut self.attention,
                &mut self.shadow_attention,
                &self.shadow_gdn,
                token_ids,
                start_position,
                phase,
                logits_selection,
                hidden_selection,
            )?,
        };
        Ok(output)
    }

    fn prepare_empty_shadow(&mut self, ctx: &CudaContext) -> Result<()> {
        for state in &self.shadow_gdn {
            state.reset(ctx)?;
        }
        for cache in &mut self.shadow_attention {
            self.attention.reset_cache(ctx, cache)?;
        }
        self.shadow_attention_valid = 0;
        Ok(())
    }

    fn prepare_shadow_from_committed(&mut self, ctx: &CudaContext) -> Result<()> {
        self.prepare_shadow_from_committed_impl(ctx, false)
    }

    fn prepare_shadow_from_committed_impl(
        &mut self,
        ctx: &CudaContext,
        verifier: bool,
    ) -> Result<()> {
        if verifier {
            if let Some(copy) = &self.to_shadow_verify_copy {
                copy.replay()?;
            } else {
                for (committed, shadow) in self.committed_gdn.iter().zip(&self.shadow_gdn) {
                    shadow.copy_for_verify_from(ctx, committed)?;
                }
            }
        } else {
            for (committed, shadow) in self.committed_gdn.iter().zip(&self.shadow_gdn) {
                shadow.copy_from(ctx, committed)?;
            }
        }
        if self.shadow_attention_valid > self.position {
            return Err(invalid(
                "Qwen3.5 shadow KV prefix is ahead of committed position",
            ));
        }
        if self.shadow_attention_valid < self.position {
            let positions = self.shadow_attention_valid..self.position;
            for (committed, shadow) in self
                .committed_attention
                .iter()
                .zip(&mut self.shadow_attention)
            {
                self.attention
                    .copy_cache_range(ctx, committed, shadow, positions.clone())?;
            }
            self.shadow_attention_valid = self.position;
        }
        Ok(())
    }

    fn publish_shadow(&mut self, position: usize, preserved_prefix: usize) -> Result<()> {
        let next_epoch = self
            .epoch
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 session epoch overflow"))?;
        std::mem::swap(&mut self.committed_gdn, &mut self.shadow_gdn);
        std::mem::swap(
            &mut self.to_shadow_verify_copy,
            &mut self.to_committed_verify_copy,
        );
        std::mem::swap(&mut self.committed_attention, &mut self.shadow_attention);
        std::mem::swap(
            &mut self.committed_decode_phases,
            &mut self.shadow_decode_phases,
        );
        for profile in &mut self.verify_profiles {
            std::mem::swap(&mut profile.committed_phases, &mut profile.shadow_phases);
        }
        self.position = position;
        self.epoch = next_epoch;
        self.shadow_attention_valid = preserved_prefix;
        Ok(())
    }

    fn reset_all_storage(&mut self, ctx: &CudaContext) -> Result<()> {
        for state in &self.committed_gdn {
            state.reset(ctx)?;
        }
        for state in &self.shadow_gdn {
            state.reset(ctx)?;
        }
        for cache in &mut self.committed_attention {
            self.attention.reset_cache(ctx, cache)?;
        }
        for cache in &mut self.shadow_attention {
            self.attention.reset_cache(ctx, cache)?;
        }
        Ok(())
    }

    fn bump_shadow_generation(&mut self) -> Result<()> {
        self.shadow_generation = self
            .shadow_generation
            .checked_add(1)
            .ok_or_else(|| invalid("Qwen3.5 shadow generation overflow"))?;
        Ok(())
    }

    fn validate_verification(&self, verification: &TargetVerification) -> Result<()> {
        if verification.epoch != self.epoch
            || verification.shadow_generation != self.shadow_generation
            || verification.start_position != self.position
            || verification.predictions.shape().dims() != [verification.input_rows]
            || verification.acceptance.shape().dims()
                != [ops::QWEN35_MTP_ACCEPT_OUTPUT_I32]
            // The verification forward runs every row with
            // LogitsSelection::All / HiddenSelection::All, so it carries one
            // logit and hidden row per verified token. It is
            // `prepare_target_commit` that narrows it to the accepted row via
            // `into_row`, and `publish_target_commit` that then requires
            // rows == 1. Demanding a single row here described the old
            // pre-`into_row` shape and rejected every well-formed fixed-row
            // verification, which made --mode mtp unusable.
            || verification.final_output.rows != verification.input_rows
            || verification.final_output.hidden_rows != verification.input_rows
            || verification.final_output.start_position != self.position
            || verification.final_output.end_position
                != self
                    .position
                    .checked_add(verification.input_rows)
                    .unwrap_or(usize::MAX)
        {
            // One opaque message for eight different invariants made this
            // impossible to act on, so name the one that actually tripped.
            let expected_end = self
                .position
                .checked_add(verification.input_rows)
                .unwrap_or(usize::MAX);
            let which = if verification.epoch != self.epoch {
                format!("epoch {} != session {}", verification.epoch, self.epoch)
            } else if verification.shadow_generation != self.shadow_generation {
                format!(
                    "shadow_generation {} != session {}",
                    verification.shadow_generation, self.shadow_generation
                )
            } else if verification.start_position != self.position {
                format!(
                    "start_position {} != session position {}",
                    verification.start_position, self.position
                )
            } else if verification.predictions.shape().dims() != [verification.input_rows] {
                format!(
                    "prediction rows {:?} != inputs {}",
                    verification.predictions.shape().dims(),
                    verification.input_rows
                )
            } else if verification.acceptance.shape().dims() != [ops::QWEN35_MTP_ACCEPT_OUTPUT_I32]
            {
                format!(
                    "acceptance shape {:?} != [{}]",
                    verification.acceptance.shape().dims(),
                    ops::QWEN35_MTP_ACCEPT_OUTPUT_I32
                )
            } else if verification.final_output.rows != verification.input_rows {
                format!(
                    "final_output.rows {} != inputs {}",
                    verification.final_output.rows, verification.input_rows
                )
            } else if verification.final_output.hidden_rows != verification.input_rows {
                format!(
                    "final_output.hidden_rows {} != inputs {}",
                    verification.final_output.hidden_rows, verification.input_rows
                )
            } else if verification.final_output.start_position != self.position {
                format!(
                    "final_output.start_position {} != session position {}",
                    verification.final_output.start_position, self.position
                )
            } else {
                format!(
                    "final_output.end_position {} != expected {expected_end}",
                    verification.final_output.end_position
                )
            };
            return Err(invalid(format!(
                "stale or malformed Qwen3.5 target verification: {which}"
            )));
        }
        Ok(())
    }

    fn validate_capacity(&self, start: usize, rows: usize) -> Result<()> {
        let end = start
            .checked_add(rows)
            .ok_or_else(|| invalid("Qwen3.5 session position overflow"))?;
        if rows == 0 || end > self.capacity {
            return Err(invalid(format!(
                "Qwen3.5 session range [{start}, {end}) exceeds capacity {}",
                self.capacity
            )));
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_mtp_resolution_decodes_dynamic_depths() {
        let packed = [2, 11, 12, 13, 11, 12, 99, 100];
        let depth_three = MtpResolution::from_packed(&packed, 3).unwrap();
        assert_eq!(depth_three.accepted_proposals, 2);
        assert_eq!(depth_three.proposals, [11, 12, 13]);
        assert_eq!(depth_three.predictions, [11, 12, 99, 100]);

        let packed = [1, 21, -1, -1, 21, 22, -1, -1];
        let depth_one = MtpResolution::from_packed(&packed, 1).unwrap();
        assert_eq!(depth_one.accepted_proposals, 1);
        assert_eq!(depth_one.proposals, [21]);
        assert_eq!(depth_one.predictions, [21, 22]);
    }

    #[test]
    fn packed_mtp_resolution_rejects_invalid_counts_and_tokens() {
        assert!(MtpResolution::from_packed(&[4, 1, 2, 3, 1, 2, 3, 4], 3).is_err());
        assert!(MtpResolution::from_packed(&[0, -1, 2, 3, 4, 5, 6, 7], 3).is_err());
    }
}

#[cfg(test)]
pub(super) mod gpu_raw_protocol {
    use super::*;
    use crate::qwen35moe::attention_backend::{Qwen35AttentionCache, Qwen35Fp8AttentionBackend};
    use crate::qwen35moe::mtp_runtime::gpu_raw_protocol::{
        digest_images, exact, fill_rows, pointer, prefix_image, raw, Fixture,
    };
    use apxinf_cuda_new::CudaBuffer;
    type Pair = (Vec<u8>, Vec<u8>);
    fn gdn(states: &[GdnState]) -> Result<Vec<Pair>> {
        states
            .iter()
            .map(|x| {
                let (a, b) = x.gpu_test_tensors();
                Ok((raw(a)?, raw(b)?))
            })
            .collect()
    }
    fn caches(states: &[Qwen35AttentionCache]) -> Result<Vec<Pair>> {
        states
            .iter()
            .map(|x| {
                let rows = x.blocks() * x.block_tokens();
                let image = |data: &Tensor, scales: Option<&Tensor>| -> Result<Vec<u8>> {
                    let data = raw(data)?;
                    let Some(scales) = scales else { return Ok(data) };
                    // A lossless CPU row image lets the independent prefix
                    // ledger check scales as well as quantized K/V bytes.
                    let scales = raw(scales)?;
                    assert_eq!(data.len() % rows, 0);
                    assert_eq!(scales.len() % rows, 0);
                    Ok(data.chunks_exact(data.len() / rows)
                        .zip(scales.chunks_exact(scales.len() / rows))
                        .flat_map(|(data, scales)| data.iter().chain(scales).copied())
                        .collect())
                };
                Ok((image(x.key(), x.dynamic_key_scales())?,
                    image(x.value(), x.dynamic_value_scales())?))
            })
            .collect()
    }
    fn same(label: &str, a: &[Pair], b: &[Pair]) {
        assert_eq!(a.len(), b.len(), "{label}: layer count");
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            exact(&format!("{label} layer{i} first"), &a.0, &b.0);
            exact(&format!("{label} layer{i} second"), &a.1, &b.1);
        }
    }
    fn cache_ids(states: &[Qwen35AttentionCache]) -> Vec<(usize, usize)> {
        states
            .iter()
            .map(|x| (pointer(x.key()), pointer(x.value())))
            .collect()
    }
    fn gdn_ids(states: &[GdnState]) -> Vec<(usize, usize)> {
        states
            .iter()
            .map(|x| {
                let (a, b) = x.gpu_test_tensors();
                (pointer(a), pointer(b))
            })
            .collect()
    }
    fn prefix_expected(
        destination: &[Pair],
        source: &[Pair],
        states: &[Qwen35AttentionCache],
        count: usize,
    ) -> Vec<Pair> {
        assert_eq!(destination.len(), source.len());
        destination
            .iter()
            .zip(source)
            .zip(states)
            .map(|((d, s), cache)| {
                let physical = cache.blocks() * cache.block_tokens();
                assert_eq!(d.0.len() % physical, 0);
                let width = d.0.len() / physical;
                (
                    prefix_image(&d.0, &s.0, width, count),
                    prefix_image(&d.1, &s.1, width, count),
                )
            })
            .collect()
    }
    fn set_tail(
        f: &Fixture,
        states: &[Qwen35AttentionCache],
        start: usize,
        byte: u8,
    ) -> Result<()> {
        for cache in states {
            let physical = cache.blocks() * cache.block_tokens();
            fill_rows(&f.ctx, cache.key(), start, physical, physical, byte)?;
            fill_rows(&f.ctx, cache.value(), start, physical, physical, byte)?;
            for scales in [cache.dynamic_key_scales(), cache.dynamic_value_scales()].into_iter().flatten() {
                fill_rows(&f.ctx, scales, start, physical, physical, byte)?;
            }
        }
        Ok(())
    }
    fn future_unchanged(
        label: &str,
        after: &[Pair],
        before: &[Pair],
        states: &[Qwen35AttentionCache],
        first: usize,
    ) {
        for (i, ((a, b), cache)) in after.iter().zip(before).zip(states).enumerate() {
            let width = a.0.len() / (cache.blocks() * cache.block_tokens());
            exact(
                &format!("{label} layer{i} K"),
                &a.0[first * width..],
                &b.0[first * width..],
            );
            exact(
                &format!("{label} layer{i} V"),
                &a.1[first * width..],
                &b.1[first * width..],
            );
        }
    }

    fn checkpoint_row(bytes: &[u8], row_bytes: usize, rows: usize, keep: usize) -> Vec<u8> {
        assert_eq!(bytes.len(), rows * row_bytes);
        assert!((1..=rows).contains(&keep));
        bytes[(keep - 1) * row_bytes..keep * row_bytes].to_vec()
    }
    #[test]
    fn cpu_checkpoint_row_ledger_uses_keep_minus_one() {
        let distinct = [11u8, 12, 21, 22, 31, 32, 41, 42];
        for rows in 2..=4 {
            for keep in 1..=rows {
                assert_eq!(
                    checkpoint_row(&distinct[..rows * 2], 2, rows, keep),
                    [keep as u8 * 10 + 1, keep as u8 * 10 + 2]
                );
            }
        }
        assert!(std::panic::catch_unwind(|| checkpoint_row(&distinct, 2, 4, 0)).is_err());
        assert!(std::panic::catch_unwind(|| checkpoint_row(&distinct, 2, 4, 5)).is_err());
    }

    /// Diagnostic only: compare equal target inputs, independent of proposer decisions.
    pub(in crate::qwen35moe) fn fp16_batch_scalar_diagnostic(f: &Fixture) -> Result<()> {
        fn values(t: &Tensor) -> Result<Vec<f32>> {
            Ok(transfers::to_cpu(t)?
                .as_f16()?
                .iter()
                .map(|v| v.to_f32())
                .collect())
        }
        fn best(values: &[f32]) -> usize {
            values
                .iter()
                .enumerate()
                .max_by(|(ai, a), (bi, b)| a.total_cmp(b).then_with(|| bi.cmp(ai)))
                .unwrap()
                .0
        }
        let parameter = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        let prefix = parameter("APXINF_QWEN35_DIAGNOSTIC_PREFIX", 64);
        let append = parameter("APXINF_QWEN35_DIAGNOSTIC_INPUT", 64);
        let steps = parameter("APXINF_QWEN35_DIAGNOSTIC_STEPS", 16);
        assert!(prefix > 0 && append > 0 && steps > 0 && steps % 4 == 0);
        let mut seed = 0x35A3_BF04_4096_0001u64;
        let prompt: Vec<u32> = (0..prefix + append)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 17) as usize % (248320 - 1000)) as u32
            })
            .collect();
        let mut target = f.target()?;
        target.prefill(&f.ctx, &f.decoder, &f.weights, &prompt[..prefix])?;
        let output = target.append_prefill(&f.ctx, &f.decoder, &f.weights, &prompt[prefix..])?;
        let mut pending = output.greedy_token_ids(&f.ctx)?[0];
        let mut snapshot =
            target.allocate_snapshot(&f.ctx, &f.decoder, &f.weights, prefix + append)?;
        target.capture_snapshot(&f.ctx, &mut snapshot)?;
        target.set_decode_in_place(true);
        let mut inputs = Vec::new();
        let mut references = Vec::new();
        for step in 0..steps {
            eprintln!("DIAG_SCALAR_STEP {step}");
            inputs.push(pending);
            let output = target.decode(&f.ctx, &f.decoder, &f.weights, pending)?;
            let logits = values(&output.logits)?;
            assert!(logits.iter().all(|v| v.is_finite()));
            pending = best(&logits) as u32;
            references.push(logits);
        }
        target.restore_snapshot(&f.ctx, &snapshot)?;
        target.set_decode_in_place(false);
        for start in (0..steps).step_by(4) {
            eprintln!("DIAG_BATCH_START {start}");
            let ids = transfers::to_cuda_on_stream(
                &f.ctx,
                Tensor::from_i32(
                    vec![4],
                    &inputs[start..start + 4]
                        .iter()
                        .map(|v| *v as i32)
                        .collect::<Vec<_>>(),
                )?,
            )?;
            let verified =
                target.verify_target_chunk_device(&f.ctx, &f.decoder, &f.weights, &ids)?;
            let actual = values(&verified.final_output.logits)?;
            assert_eq!(actual.len(), 4 * 248320);
            assert!(actual.iter().all(|v| v.is_finite()));
            for row in 0..4 {
                let reference = &references[start + row];
                let candidate = &actual[row * 248320..(row + 1) * 248320];
                let mut ss = 0.0f64;
                let mut rr = 0.0f64;
                let mut max_abs = 0.0f32;
                for (&r, &a) in reference.iter().zip(candidate) {
                    let d = a as f64 - r as f64;
                    ss += d * d;
                    rr += (r as f64) * (r as f64);
                    max_abs = max_abs.max((a - r).abs());
                }
                let rbest = best(reference);
                let abest = best(candidate);
                let second = reference
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != rbest)
                    .map(|(_, v)| *v)
                    .fold(f32::NEG_INFINITY, f32::max);
                println!(
                    "{}",
                    serde_json::json!({"schema":"apxinf.qwen35.fp16_batch_scalar_difference.v1","input_step":start+row,"relative_l2":(ss/rr).sqrt(),"max_abs":max_abs,"scalar_top1":rbest,"batch_top1":abest,"scalar_margin":reference[rbest]-second,"candidate_advantage":candidate[abest]-candidate[rbest],"quality_accepted":false,"performance_accepted":false})
                );
            }
            let prepared =
                target.prepare_target_commit(&f.ctx, &f.decoder, &f.weights, verified, 4)?;
            target.publish_target_commit(prepared)?;
        }
        Ok(())
    }

    pub(in crate::qwen35moe) fn target_gate(f: &Fixture) -> Result<()> {
        target_gate_mode(f, false, crate::qwen35moe::Qwen35KvCacheDType::Bf16)
    }

    pub(in crate::qwen35moe) fn rowwise_target_gate(f: &Fixture) -> Result<()> {
        target_gate_mode(f, true, crate::qwen35moe::Qwen35KvCacheDType::Bf16)
    }

    pub(in crate::qwen35moe) fn dynamic_image_target_gate(f: &Fixture) -> Result<()> {
        target_gate_mode(f, true, crate::qwen35moe::Qwen35KvCacheDType::Fp8Dynamic)
    }

    fn target_gate_mode(f: &Fixture, rowwise: bool, dtype: crate::qwen35moe::Qwen35KvCacheDType) -> Result<()> {
        let mut target: Qwen35Session<Qwen35Fp8AttentionBackend> = f.target_with_kv(dtype)?;
        if rowwise {
            // Identity multimodal positions isolate the image-verification
            // transaction branch from visual encoding, tested separately.
            target.attention.set_image_positions(Some(std::rc::Rc::new(
                super::super::vision_input::ImagePositions {
                    prompt: (0..f.prompt.len()).map(|i| [i as u32; 3]).collect(),
                    delta: 0,
                },
            )));
            assert!(target.attention.uses_scalar_order_verification());
            assert!(!target.attention.requires_rowwise_verification());
        }

        let mut snapshot =
            target.allocate_snapshot(&f.ctx, &f.decoder, &f.weights, f.prompt.len())?;
        assert_eq!(target.committed_attention.len(), 10);
        assert_eq!(target.committed_gdn.len(), 30);
        for cache in target
            .committed_attention
            .iter()
            .chain(&target.shadow_attention)
        {
            assert_eq!(cache.capacity(), f.capacity);
            assert_eq!(cache.block_tokens(), 128);
            assert_eq!(
                cache.dtype(),
                if f.weights.embedding.dtype() == apxinf_core::DType::F16 {
                    crate::qwen35moe::Qwen35KvCacheDType::Fp16
                } else {
                    dtype
                }
            );
            assert_eq!(
                cache.key().shape().dims(),
                [
                    cache.blocks(),
                    128,
                    ops::QWEN35_ATTENTION_KV_HEADS,
                    ops::QWEN35_ATTENTION_HEAD_DIM
                ]
            );
        }
        let cpu_ids = [42i32, 1729, 19, 777];
        for depth in 1..=3usize {
            let input = transfers::to_cuda_on_stream(
                &f.ctx,
                Tensor::from_i32(vec![depth + 1], &cpu_ids[..depth + 1])?,
            )?;
            for keep in 1..=depth + 1 {
                target.reset(&f.ctx)?;
                target.prefill(&f.ctx, &f.decoder, &f.weights, &f.prompt)?;
                let p = f.prompt.len();
                let verified_end = p + depth + 1;
                assert_eq!(target.position, p);
                assert_eq!(target.shadow_attention_valid, 0);
                // Snapshot destination is physically separate and has a future
                // canary. Capture may write only its valid prefix and all GDN.
                set_tail(f, &snapshot.attention, 0, 0x4a)?;
                let snapshot_before = caches(&snapshot.attention)?;
                let prompt_kv = caches(&target.committed_attention)?;
                let prompt_gdn = gdn(&target.committed_gdn)?;
                assert_ne!(
                    cache_ids(&snapshot.attention),
                    cache_ids(&target.committed_attention)
                );
                assert_ne!(gdn_ids(&snapshot.gdn), gdn_ids(&target.committed_gdn));
                target.capture_snapshot(&f.ctx, &mut snapshot)?;
                same(
                    "snapshot captures CPU-ledger valid KV prefix",
                    &caches(&snapshot.attention)?,
                    &prefix_expected(&snapshot_before, &prompt_kv, &snapshot.attention, p),
                );
                same(
                    "snapshot captures full GDN",
                    &gdn(&snapshot.gdn)?,
                    &prompt_gdn,
                );
                drop(prompt_gdn);
                assert_eq!(snapshot.position, p);
                let frozen_snapshot_kv = caches(&snapshot.attention)?;
                let frozen_snapshot_gdn = gdn(&snapshot.gdn)?;
                // Each physical bank has its own write set. Committed A is
                // readonly during verify/prepare; shadow B may write0..end.
                set_tail(f, &target.committed_attention, p, 0x3a)?;
                set_tail(f, &target.shadow_attention, verified_end, 0x5a)?;
                let committed_kv = caches(&target.committed_attention)?;
                let committed_gdn = gdn(&target.committed_gdn)?;
                let old_committed_ids = cache_ids(&target.committed_attention);
                let old_committed_gdn_ids = gdn_ids(&target.committed_gdn);
                let old_shadow_ids = cache_ids(&target.shadow_attention);
                let old_shadow_gdn_ids = gdn_ids(&target.shadow_gdn);
                let shadow_before = caches(&target.shadow_attention)?;
                let epoch = target.epoch;
                let generation = target.shadow_generation;
                let verified =
                    target.verify_target_chunk_device(&f.ctx, &f.decoder, &f.weights, &input)?;
                f.ctx.synchronize().map_err(Error::Cuda)?;
                assert_eq!(
                    (target.position, target.epoch, target.shadow_generation),
                    (p, epoch, generation + 1)
                );
                same(
                    "verify committed physical KV readonly",
                    &caches(&target.committed_attention)?,
                    &committed_kv,
                );
                same(
                    "verify committed GDN readonly",
                    &gdn(&target.committed_gdn)?,
                    &committed_gdn,
                );
                let shadow_after_verify = caches(&target.shadow_attention)?;
                future_unchanged(
                    "verify B future canary",
                    &shadow_after_verify,
                    &shadow_before,
                    &target.shadow_attention,
                    verified_end,
                );
                // Old-prefix copy equality uses the frozen actual committed
                // source, not a second invocation of copy_cache_range.
                for (i, (a, b)) in shadow_after_verify.iter().zip(&committed_kv).enumerate() {
                    let physical = target.shadow_attention[i].blocks()
                        * target.shadow_attention[i].block_tokens();
                    let width = a.0.len() / physical;
                    exact(
                        "verify B old K prefix",
                        &a.0[..p * width],
                        &b.0[..p * width],
                    );
                    exact(
                        "verify B old V prefix",
                        &a.1[..p * width],
                        &b.1[..p * width],
                    );
                }
                // Freeze all real GPU checkpoint bytes, then independently
                // slice row keep-1 on CPU; do not call copy_row_to as oracle.
                let checkpoints = &target.verify_profiles[depth - 1].gdn_checkpoints;
                let checkpoint_bytes: Vec<Pair> = checkpoints
                    .iter()
                    .map(|x| {
                        let (a, b) = x.gpu_test_tensors();
                        Ok((raw(a)?, raw(b)?))
                    })
                    .collect::<Result<_>>()?;
                let verified_gdn = gdn(&target.shadow_gdn)?;
                let selected: Vec<Pair> = checkpoint_bytes
                    .iter()
                    .zip(&committed_gdn)
                    .zip(&verified_gdn)
                    .map(|((cp, state), live)| {
                        assert_eq!(cp.0.len(), (depth + 1) * state.0.len());
                        assert_eq!(cp.1.len(), (depth + 1) * state.1.len());
                        (
                            checkpoint_row(&cp.0, state.0.len(), depth + 1, keep),
                            if keep == depth + 1 {
                                live.1.clone()
                            } else {
                                checkpoint_row(&cp.1, state.1.len(), depth + 1, keep)
                            },
                        )
                    })
                    .collect();
                let prepared =
                    target.prepare_target_commit(&f.ctx, &f.decoder, &f.weights, verified, keep)?;
                f.ctx.synchronize().map_err(Error::Cuda)?;
                assert_eq!(
                    (target.position, target.epoch, target.shadow_generation),
                    (p, epoch, generation + 1)
                );
                same(
                    "prepare committed KV readonly",
                    &caches(&target.committed_attention)?,
                    &committed_kv,
                );
                same(
                    "prepare committed GDN readonly",
                    &gdn(&target.committed_gdn)?,
                    &committed_gdn,
                );
                same(
                    "prepare never rewrites KV",
                    &caches(&target.shadow_attention)?,
                    &shadow_after_verify,
                );
                same(
                    "selected checkpoint row CPU slicing",
                    &gdn(&target.shadow_gdn)?,
                    &selected,
                );
                for (i, checkpoint) in target.verify_profiles[depth - 1]
                    .gdn_checkpoints
                    .iter()
                    .enumerate()
                {
                    let (a, b) = checkpoint.gpu_test_tensors();
                    exact(
                        "checkpoint conv source readonly",
                        &raw(a)?,
                        &checkpoint_bytes[i].0,
                    );
                    exact(
                        "checkpoint recurrent source readonly",
                        &raw(b)?,
                        &checkpoint_bytes[i].1,
                    );
                }
                drop(checkpoint_bytes); // Bound host audit memory before restore/append.
                target.publish_target_commit(prepared)?;
                assert_eq!(
                    (target.position, target.epoch, target.shadow_attention_valid),
                    (p + keep, epoch + 1, p)
                );
                assert_eq!(cache_ids(&target.committed_attention), old_shadow_ids);
                assert_eq!(gdn_ids(&target.committed_gdn), old_shadow_gdn_ids);
                assert_eq!(cache_ids(&target.shadow_attention), old_committed_ids);
                assert_eq!(gdn_ids(&target.shadow_gdn), old_committed_gdn_ids);
                // Full physical equality is a swap assertion. Rejected verified
                // rows may remain populated; their logical visibility endsP+keep.
                same(
                    "commit physical KV swap",
                    &caches(&target.committed_attention)?,
                    &shadow_after_verify,
                );
                same(
                    "commit chosen GDN row",
                    &gdn(&target.committed_gdn)?,
                    &selected,
                );
                same(
                    "old A physical KV remains unchanged",
                    &caches(&target.shadow_attention)?,
                    &committed_kv,
                );
                same(
                    "old A GDN remains unchanged",
                    &gdn(&target.shadow_gdn)?,
                    &committed_gdn,
                );
                same(
                    "snapshot KV deepfreeze",
                    &caches(&snapshot.attention)?,
                    &frozen_snapshot_kv,
                );
                same(
                    "snapshot GDN deepfreeze",
                    &gdn(&snapshot.gdn)?,
                    &frozen_snapshot_gdn,
                );
                {
                    // A second round now writes the opposite physical bank and
                    // replays the other captured verifier graph set. The image
                    // gate changes position metadata without changing arithmetic,
                    // then switches back for the next reset/restore cycle.
                    let image_plan = if rowwise {
                        let previous = target.attention.replace_image_positions(None);
                        assert!(previous.is_some());
                        assert!(target.attention.uses_scalar_order_verification());
                        previous
                    } else {
                        None
                    };
                    let prior_gdn = gdn(&target.committed_gdn)?;
                    let next = target
                        .verify_target_chunk_device(&f.ctx, &f.decoder, &f.weights, &input)?;
                    f.ctx.synchronize().map_err(Error::Cuda)?;
                    same(
                        "second round committed GDN readonly",
                        &gdn(&target.committed_gdn)?,
                        &prior_gdn,
                    );
                    let cps = &target.verify_profiles[depth - 1].gdn_checkpoints;
                    let next_selected: Vec<Pair> = cps
                        .iter()
                        .zip(&prior_gdn)
                        .map(|(cp, old)| {
                            let (a, b) = cp.gpu_test_tensors();
                            Ok((
                                checkpoint_row(&raw(a)?, old.0.len(), depth + 1, 1),
                                checkpoint_row(&raw(b)?, old.1.len(), depth + 1, 1),
                            ))
                        })
                        .collect::<Result<_>>()?;
                    let prepared =
                        target.prepare_target_commit(&f.ctx, &f.decoder, &f.weights, next, 1)?;
                    f.ctx.synchronize().map_err(Error::Cuda)?;
                    same(
                        "second-bank partial accept GDN",
                        &gdn(&target.shadow_gdn)?,
                        &next_selected,
                    );
                    target.publish_target_commit(prepared)?;
                    same(
                        "second-bank published GDN",
                        &gdn(&target.committed_gdn)?,
                        &next_selected,
                    );
                    same(
                        "second-bank old committed GDN readonly",
                        &gdn(&target.shadow_gdn)?,
                        &prior_gdn,
                    );
                    if let Some(plan) = image_plan {
                        target.attention.set_image_positions(Some(plan));
                        assert!(target.attention.uses_scalar_order_verification());
                    }
                }
                // Destroy only destination-valid bytes before restore so an
                // accidental omitted copy cannot pass because prefix matched.
                for cache in &target.committed_attention {
                    let physical = cache.blocks() * cache.block_tokens();
                    fill_rows(&f.ctx, cache.key(), 0, p, physical, 0x6a)?;
                    fill_rows(&f.ctx, cache.value(), 0, p, physical, 0x6a)?;
                }
                for state in &target.committed_gdn {
                    let (a, b) = state.gpu_test_tensors();
                    for t in [a, b] {
                        CudaBuffer::from_tensor(t)
                            .map_err(Error::Cuda)?
                            .fill_async(0x6a, f.ctx.stream())
                            .map_err(Error::Cuda)?;
                    }
                }
                let before_restore = caches(&target.committed_attention)?;
                let shadow_before_restore = caches(&target.shadow_attention)?;
                let shadow_gdn_before_restore = gdn(&target.shadow_gdn)?;
                let epoch = target.epoch;
                target.restore_snapshot(&f.ctx, &snapshot)?;
                assert_eq!(
                    (target.position, target.epoch, target.shadow_attention_valid),
                    (p, epoch + 1, 0)
                );
                same(
                    "restore CPU prefix ledger preserving physical tail",
                    &caches(&target.committed_attention)?,
                    &prefix_expected(
                        &before_restore,
                        &frozen_snapshot_kv,
                        &target.committed_attention,
                        p,
                    ),
                );
                same(
                    "restore committed GDN",
                    &gdn(&target.committed_gdn)?,
                    &frozen_snapshot_gdn,
                );
                same(
                    "restore does not write shadow KV",
                    &caches(&target.shadow_attention)?,
                    &shadow_before_restore,
                );
                same(
                    "restore does not write shadow GDN",
                    &gdn(&target.shadow_gdn)?,
                    &shadow_gdn_before_restore,
                );
                let before_append_committed = caches(&target.committed_attention)?;
                let before_append_gdn = gdn(&target.committed_gdn)?;
                let before_append_shadow = caches(&target.shadow_attention)?;
                target.append_prefill(&f.ctx, &f.decoder, &f.weights, &[2345u32, 6789])?;
                assert_eq!(target.position, p + 2);
                future_unchanged(
                    "restored different suffix B nonwrite tail",
                    &caches(&target.committed_attention)?,
                    &before_append_shadow,
                    &target.committed_attention,
                    p + 2,
                );
                same(
                    "append old A readonly physical bank",
                    &caches(&target.shadow_attention)?,
                    &before_append_committed,
                );
                same(
                    "append old A GDN readonly",
                    &gdn(&target.shadow_gdn)?,
                    &before_append_gdn,
                );
                same(
                    "snapshot KV still immutable",
                    &caches(&snapshot.attention)?,
                    &frozen_snapshot_kv,
                );
                same(
                    "snapshot GDN still immutable",
                    &gdn(&snapshot.gdn)?,
                    &frozen_snapshot_gdn,
                );
                println!(
                    "{}",
                    serde_json::json!({"schema":"apxinf.qwen35.target_raw_bank.v1","depth":depth,"keep":keep,
                    "kv_cache":format!("{dtype:?}"),"image_profile":rowwise,
                    "verified_rows":depth+1,"committed_position":p+keep,"restored_position":p,"new_suffix_position":p+2,
                    "physical_write_ledger_exact":true,"selected_gdn_digest":digest_images(&selected),
                    "published_kv_source_digest":digest_images(&shadow_after_verify),"snapshot_kv_digest":digest_images(&frozen_snapshot_kv),
                    "gdn_reference":"same-round GPU checkpoint bytes independently sliced on CPU",
                    "independent_gdn_math_oracle":false,"logical_tail_zero_required":false,"performance_accepted":false})
                );
            }
        }
        Ok(())
    }

    /// Test-only policy adapter. All model math/cache operations delegate to the
    /// production backend; disabling the new capability is the original eager
    /// route, not a second implementation or a production optimization switch.
    struct PrefillSessionGateBackend {
        inner: Qwen35Fp8AttentionBackend,
        admit_session: bool,
        capacity_queries: std::cell::Cell<usize>,
        fail_after_attention: bool,
        minimum_observed_free: std::cell::Cell<usize>,
    }

    impl FullAttentionBackend for PrefillSessionGateBackend {
        type Cache = Qwen35AttentionCache;

        fn prefill_execution_session_capacity(&self) -> Option<usize> {
            self.capacity_queries.set(self.capacity_queries.get() + 1);
            self.admit_session
                .then(|| self.inner.prefill_execution_session_capacity())
                .flatten()
        }

        fn allocate_cache(
            &mut self,
            ctx: &CudaContext,
            layer_index: usize,
            geometry: super::super::architecture::AttentionGeometry,
            capacity: usize,
            scales: Option<super::super::runtime_weights::KvCacheScales>,
        ) -> Result<Self::Cache> {
            self.inner
                .allocate_cache(ctx, layer_index, geometry, capacity, scales)
        }

        fn reset_cache(&mut self, ctx: &CudaContext, cache: &mut Self::Cache) -> Result<()> {
            self.inner.reset_cache(ctx, cache)
        }

        fn copy_cache_range(
            &mut self,
            ctx: &CudaContext,
            source: &Self::Cache,
            destination: &mut Self::Cache,
            positions: std::ops::Range<usize>,
        ) -> Result<()> {
            self.inner
                .copy_cache_range(ctx, source, destination, positions)
        }

        fn run(
            &mut self,
            ctx: &CudaContext,
            request: super::super::decoder::FullAttentionRequest<'_>,
            cache: &mut Self::Cache,
        ) -> Result<()> {
            let long_prefill = request.phase == DecoderPhase::Prefill
                && request.normalized_hidden.shape().dims()[0] > 4;
            self.inner.run(ctx, request, cache)?;
            if long_prefill {
                let free = ctx.memory_info().map_err(Error::Cuda)?.0;
                self.minimum_observed_free
                    .set(self.minimum_observed_free.get().min(free));
                if self.fail_after_attention {
                    self.fail_after_attention = false;
                    // Real GDN/projection/cache work has already been enqueued.
                    // This is a recoverable backend error, not a CUDA fault.
                    return Err(invalid("injected prefill-session lifecycle error"));
                }
            }
            Ok(())
        }
    }

    type PrefillGateSession = Qwen35Session<PrefillSessionGateBackend>;

    fn prefill_gate_session(f: &Fixture, admit_session: bool) -> Result<PrefillGateSession> {
        Qwen35Session::new(
            &f.ctx,
            &f.decoder,
            &f.weights,
            PrefillSessionGateBackend {
                inner: Qwen35Fp8AttentionBackend::with_kv_cache(
                    &f.config,
                    super::super::Qwen35KvCacheDType::Fp8Dynamic,
                    None,
                )?,
                admit_session,
                capacity_queries: std::cell::Cell::new(0),
                fail_after_attention: false,
                minimum_observed_free: std::cell::Cell::new(usize::MAX),
            },
            f.capacity,
        )
    }

    fn prefill_cache_images(states: &[Qwen35AttentionCache]) -> Result<Vec<Vec<u8>>> {
        let mut images = Vec::new();
        for cache in states {
            images.push(raw(cache.key())?);
            images.push(raw(cache.value())?);
            images.push(raw(cache.dynamic_key_scales().expect("dynamic K scales"))?);
            images.push(raw(cache
                .dynamic_value_scales()
                .expect("dynamic V scales"))?);
        }
        Ok(images)
    }

    fn prefill_same_images(label: &str, actual: &[Vec<u8>], expected: &[Vec<u8>]) {
        assert_eq!(actual.len(), expected.len(), "{label}: tensor count");
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            exact(&format!("{label} tensor{i}"), a, b);
        }
    }

    fn prefill_same_output(
        label: &str,
        actual: &DecoderOutput,
        expected: &DecoderOutput,
    ) -> Result<()> {
        assert_eq!(actual.start_position, expected.start_position, "{label}");
        assert_eq!(actual.end_position, expected.end_position, "{label}");
        exact(
            &format!("{label} logits"),
            &raw(&actual.logits)?,
            &raw(&expected.logits)?,
        );
        exact(
            &format!("{label} hidden"),
            &raw(&actual.hidden_states)?,
            &raw(&expected.hidden_states)?,
        );
        Ok(())
    }

    fn prefill_same_committed(
        label: &str,
        actual: &PrefillGateSession,
        expected: &PrefillGateSession,
    ) -> Result<()> {
        assert_eq!(actual.position, expected.position, "{label}");
        prefill_same_images(
            label,
            &prefill_cache_images(&actual.committed_attention)?,
            &prefill_cache_images(&expected.committed_attention)?,
        );
        same(
            label,
            &gdn(&actual.committed_gdn)?,
            &gdn(&expected.committed_gdn)?,
        );
        Ok(())
    }

    fn prefill_gate_prefix(
        session: &mut PrefillGateSession,
        f: &Fixture,
        tokens: &[u32],
        all_hidden: bool,
    ) -> Result<DecoderOutput> {
        if all_hidden {
            let prepared =
                session.prepare_target_prefill(&f.ctx, &f.decoder, &f.weights, tokens)?;
            session.publish_target_prefill(prepared)
        } else {
            session.prefill(&f.ctx, &f.decoder, &f.weights, tokens)
        }
    }

    fn prefill_gate_append(
        session: &mut PrefillGateSession,
        f: &Fixture,
        tokens: &[u32],
        all_hidden: bool,
    ) -> Result<DecoderOutput> {
        if all_hidden {
            let prepared =
                session.prepare_target_append_prefill(&f.ctx, &f.decoder, &f.weights, tokens)?;
            session.publish_target_prefill(prepared)
        } else {
            session.append_prefill(&f.ctx, &f.decoder, &f.weights, tokens)
        }
    }

    pub(in crate::qwen35moe) fn prefill_session_lifecycle_gate(f: &Fixture) -> Result<()> {
        // Keep the original real16-token fixture and its full scope checks.
        assert_eq!(f.prompt.len(), 16);
        let (prefix, append) = f.prompt.split_at(8);
        prefill_session_lifecycle_gate_case(f, prefix, append, true)
    }

    pub(in crate::qwen35moe) fn prefill_session_lifecycle_gate_case(
        f: &Fixture,
        prefix: &[u32],
        append: &[u32],
        check_small_scopes: bool,
    ) -> Result<()> {
        use apxinf_cuda_new::ExecutionSession;
        assert!(prefix.len() > 4 && append.len() > 4);
        assert!(prefix.len() + append.len() + 4 <= f.capacity);
        let all_hidden = !check_small_scopes;
        let mut reference = prefill_gate_session(f, false)?;
        let mut candidate = prefill_gate_session(f, true)?;
        let reference_prefix = prefill_gate_prefix(&mut reference, f, prefix, all_hidden)?;
        let candidate_prefix = prefill_gate_prefix(&mut candidate, f, prefix, all_hidden)?;
        assert_eq!(
            reference_prefix.hidden_rows,
            if all_hidden { prefix.len() } else { 1 }
        );
        assert_eq!(candidate_prefix.hidden_rows, reference_prefix.hidden_rows);
        prefill_same_output("prefix eager/session", &candidate_prefix, &reference_prefix)?;
        prefill_same_committed("prefix state eager/session", &candidate, &reference)?;
        assert_eq!(candidate.attention.capacity_queries.get(), 1);

        let old_kv = prefill_cache_images(&candidate.committed_attention)?;
        let old_gdn = gdn(&candidate.committed_gdn)?;
        let old_prefix_last_hidden = raw(&candidate_prefix.last_hidden_state()?)?;
        let old_position = candidate.position;
        let old_epoch = candidate.epoch;
        candidate.attention.fail_after_attention = true;
        let error = prefill_gate_append(&mut candidate, f, append, all_hidden)
            .expect_err("backend error must escape, not be silently retried");
        assert!(error
            .to_string()
            .contains("injected prefill-session lifecycle error"));
        assert!(
            ExecutionSession::can_start(),
            "error must restore thread-local scope"
        );
        assert_eq!(
            (candidate.position, candidate.epoch),
            (old_position, old_epoch)
        );
        prefill_same_images(
            "failed append committed KV/scales readonly",
            &prefill_cache_images(&candidate.committed_attention)?,
            &old_kv,
        );
        same(
            "failed append committed GDN readonly",
            &gdn(&candidate.committed_gdn)?,
            &old_gdn,
        );
        exact(
            "failed append previous target hidden readonly",
            &raw(&candidate_prefix.last_hidden_state()?)?,
            &old_prefix_last_hidden,
        );

        let reference_append = prefill_gate_append(&mut reference, f, append, all_hidden)?;
        let candidate_append = prefill_gate_append(&mut candidate, f, append, all_hidden)?;
        assert_eq!(
            reference_append.hidden_rows,
            if all_hidden { append.len() } else { 1 }
        );
        assert_eq!(candidate_append.hidden_rows, reference_append.hidden_rows);
        prefill_same_output(
            "retry append eager/session",
            &candidate_append,
            &reference_append,
        )?;
        prefill_same_committed("retry append state eager/session", &candidate, &reference)?;
        exact(
            "retry append previous target hidden readonly",
            &raw(&candidate_prefix.last_hidden_state()?)?,
            &old_prefix_last_hidden,
        );
        prefill_same_images(
            "successful append old physical KV/scales bank readonly",
            &prefill_cache_images(&candidate.shadow_attention)?,
            &old_kv,
        );
        same(
            "successful append old physical GDN bank readonly",
            &gdn(&candidate.shadow_gdn)?,
            &old_gdn,
        );
        // Release full physical CPU snapshots before the decode observations.
        drop(old_kv);
        drop(old_gdn);
        // Keep the original8+8 teacher-token check. Long cases additionally use
        // real greedy continuation from the appended target logits.
        let mut next = reference_append.greedy_token_ids(&f.ctx)?[0];
        for step in 0..4 {
            let token = if check_small_scopes {
                f.prompt[step]
            } else {
                next
            };
            let expected = reference.decode(&f.ctx, &f.decoder, &f.weights, token)?;
            let actual = candidate.decode(&f.ctx, &f.decoder, &f.weights, token)?;
            prefill_same_output(&format!("next decode{step}"), &actual, &expected)?;
            prefill_same_committed(&format!("next decode{step} state"), &candidate, &reference)?;
            if !check_small_scopes {
                next = expected.greedy_token_ids(&f.ctx)?[0];
            }
        }

        if check_small_scopes {
            let mut nested = prefill_gate_session(f, true)?;
            let outer = ExecutionSession::with_capacity(4 * 1024 * 1024, f.ctx.device_id())?;
            let nested_output = outer.prepare(|| {
                assert!(!ExecutionSession::can_start());
                nested.prefill(&f.ctx, &f.decoder, &f.weights, prefix)
            })?;
            f.ctx.synchronize().map_err(Error::Cuda)?;
            assert_eq!(
                nested.attention.capacity_queries.get(),
                0,
                "caller session must bypass the new capability and scope"
            );
            prefill_same_output("outer session prefix", &nested_output, &reference_prefix)?;
            assert!(ExecutionSession::can_start());
            drop(outer);

            // Exercise the actual capture query and cleanup with caller-owned
            // storage. Generic allocating decoder.run is not a supported captured
            // entry; the guard must leave prepared/captured callers in charge.
            let source = &reference_prefix.hidden_states;
            let capture_destination = CudaBuffer::alloc_zeros_async(
                source.size_in_bytes(),
                f.ctx.device_id(),
                f.ctx.stream(),
            )
            .map_err(Error::Cuda)?
            .as_tensor(source.shape().clone(), source.dtype())
            .map_err(Error::Cuda)?;
            let graph = capture(&f.ctx, || {
                assert!(
                    !ExecutionSession::can_start(),
                    "capture must not open a local session"
                );
                ops::copy_tensor(&f.ctx, source, &capture_destination)
            })?;
            graph.replay()?;
            f.ctx.synchronize().map_err(Error::Cuda)?;
            exact(
                "capture preserved copy",
                &raw(&capture_destination)?,
                &raw(source)?,
            );
            assert!(
                ExecutionSession::can_start(),
                "capture must restore thread-local scope"
            );
        }

        println!(
            "{}",
            serde_json::json!({
                "schema": "apxinf.qwen35.prefill_session_lifecycle.v1",
                "prefix_rows": prefix.len(), "append_rows": append.len(),
                "target_kv": "fp8_dynamic", "next_decode_steps": 4,
                "exact_logits_hidden_gdn_kv_scales": true,
                "failed_after_real_attention_enqueue": true,
                "failed_retry_committed_readonly": true,
                "all_target_hidden_rows_checked": all_hidden,
                "previous_target_hidden_readonly": true,
                "greedy_continuation_checked": !check_small_scopes,
                "outer_session_capability_bypassed": check_small_scopes,
                "capture_admission_and_copy_checked": check_small_scopes,
                "sampled_reference_min_free_bytes": reference.attention.minimum_observed_free.get(),
                "sampled_candidate_min_free_bytes": candidate.attention.minimum_observed_free.get(),
                "memory_samples_are_not_native_peak": true,
                "memory_samples_are_not_paired_footprint_comparison": true,
                "performance_accepted": false
            })
        );
        Ok(())
    }
}

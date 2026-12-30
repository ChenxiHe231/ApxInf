//! Public text IO and single-sequence state publication. The initial execution
//! schedule uses bounded fixed whole-target and draft phases. Linear MTP is
//! implemented but still needs complete-checkpoint/state acceptance; reusable
//! input-prefix snapshots are bounded to one caller-permitted chronological
//! lineage. Complete-checkpoint acceptance of these compositions is pending.
use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{
    Backend, DType, Device, Error, NextTokenLogits, Result, Tensor, TokenSampler,
    TokenSamplingInit, TokenSamplingParams, TokenSamplingSpec, TokenSelection,
};
use apxinf_cuda_new::ops::GraphWorkspace;
use apxinf_cuda_new::transfers::{
    copy_cpu_to_cuda_on_stream, copy_cuda_to_cuda, matrix_rows, to_cpu,
};
use apxinf_cuda_new::{CudaContext, CudaNewBackend, ExecutionSession, PreparedPhase, ProviderWorkspace};
use apxinf_loader::ModelConfig;

use crate::llm_trait::{
    GeneratedToken, GenerationOutput, GenerationRequest, LlmInput, LlmTrait,
    SpeculativeGenerationStats, TextCompilationScope, TextPreparationState, TextPreparationStatus,
};
use crate::profiling::GenerationProfile;

use super::{
    config::{PrecisionProfile, Qwen4Config},
    draft_runtime::DraftRuntime,
    model::{Model, ModelPhase},
    model_weights::ModelWeights,
    mtp_schedule::{round_depth, Verification},
    prefix_cache::{next_prefill_span, prefill_rows, PrefixKey},
    rotary::text_rotary_table_cuda,
    sampling_resources::SamplingResources,
    state_checkpoint::StateCheckpoint,
};

pub const DEFAULT_KV_CAPACITY: usize = 33792;

/// Explicit short-forward diagnostic views. Copy these tensors before another
/// forward or reset: they alias the runner's existing prepared phase storage.
pub struct DiagnosticPhase {
    pub token_offset: usize,
    pub rows: usize,
    pub tensors: Vec<(String, Tensor)>,
}

struct TextPhase {
    // Destroy the graph before the fixed bindings it addresses.
    prepared: PreparedPhase,
    cached_scalar: Option<PreparedPhase>,
    phase: ModelPhase,
    last_logits: Tensor,
    rows: usize,
}

struct ExactPrefill {
    tail: Option<TextPhase>,
    rotary: Tensor,
    workspace: ProviderWorkspace,
}

struct InputPrefix {
    key: PrefixKey,
    state: StateCheckpoint,
    logits: Tensor,
    last_hidden: Tensor,
}

pub struct Qwen4 {
    sampling: SamplingResources,
    verifiers: Vec<TextPhase>,
    draft: Option<DraftRuntime>,
    mtp_depth: usize,
    last_speculative: Option<SpeculativeGenerationStats>,
    prefix: Option<InputPrefix>,
    reuse_enabled: bool,
    reused_tokens: usize,
    last_hidden: Tensor,
    phases: Vec<TextPhase>,
    model: Model,
    weights: ModelWeights,
    position: usize,
    error: Option<String>,
    graph_enabled: bool,
    exact_prefill: Option<ExactPrefill>,
    /// Prepared traversal of the layer-major multi-tile prefill path. Its
    /// session caches every native GEMM/attention execution so timed prefill
    /// requests reuse prepared plans instead of rebuilding them per call.
    multi_prefill_session: Option<ExecutionSession>,
    prefill_chunk_limit: usize,
    backend: CudaNewBackend,
}

fn prepare_text_phase(
    ctx: &CudaContext,
    session: ExecutionSession,
    source_exact: bool,
    operation: impl FnMut() -> Result<()>,
) -> Result<PreparedPhase> {
    if source_exact {
        PreparedPhase::prepare_eager(ctx, session, operation)
    } else {
        PreparedPhase::prepare_and_capture(ctx, session, operation)
    }
}

impl Qwen4 {
    /// Execute the ordinary full-logit forward, then expose its completed layer
    /// outputs for an explicit diagnostic transfer outside inference timing.
    /// A fresh <=128-token scalar request with the default chunk limit uses
    /// every selected phase bank once, so no returned row was overwritten.
    /// Normal forward, generation, preparation and capture do not call this.
    pub fn diagnostic_forward(
        &mut self,
        token_ids: &[u32],
    ) -> Result<(Tensor, Vec<DiagnosticPhase>)> {
        self.diagnostic_forward_impl(token_ids, None)
    }

    /// Run the same bounded diagnostic forward and expose one decoder's
    /// completed PLE, HC, attention and MoE storage. Integer indices retain
    /// their original dtype. Copy views before replay or sequence reset.
    pub fn diagnostic_forward_layer(
        &mut self,
        token_ids: &[u32],
        layer: usize,
    ) -> Result<(Tensor, Vec<DiagnosticPhase>)> {
        self.diagnostic_forward_impl(token_ids, Some(layer))
    }

    fn diagnostic_forward_impl(
        &mut self,
        token_ids: &[u32],
        layer: Option<usize>,
    ) -> Result<(Tensor, Vec<DiagnosticPhase>)> {
        if self.position != 0
            || token_ids.is_empty()
            || token_ids.len() > 128
            || self.prefill_chunk_limit != 128
            || self.mtp_depth != 0
            || layer.is_some_and(|index| index >= 40)
        {
            return Err(Error::Contract(
                "Qwen4 layer diagnostics require a fresh short scalar request and chunk limit128",
            ));
        }
        self.validate_input(token_ids, 0)?;
        let mut selected = Vec::new();
        let mut offset = 0;
        while offset < token_ids.len() {
            let rows = self.prefill_rows(token_ids.len() - offset);
            selected.push((offset, rows));
            offset += rows;
        }
        let logits = self.forward(token_ids, 0)?;
        let phases = selected
            .into_iter()
            .map(|(token_offset, rows)| {
                let phase = &self.prefill_phase(rows)?.phase;
                Ok(DiagnosticPhase {
                    token_offset,
                    rows,
                    tensors: match layer {
                        Some(layer) => phase.diagnostic_layer_tensors(layer),
                        None => phase.diagnostic_tensors(),
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((logits, phases))
    }

    /// Explicit diagnostics after a serialized model operation. This performs
    /// device-to-host reads and is outside request/performance timing. It does
    /// not establish numerical parity, rollback or whole-model acceptance.
    pub fn audit_effective_state(&self) -> Result<super::state_audit::StateAuditReport> {
        if let Some(error) = &self.error {
            return Err(Error::Other(format!(
                "cannot audit an invalidated Qwen4 request: {error}"
            )));
        }
        let mut audit = super::state_audit::StateAudit::new(self.backend.context())?;
        self.model.audit(&mut audit, self.position)?;
        if let Some(draft) = &self.draft {
            draft.audit(&mut audit)?;
        }
        if let Some(prefix) = &self.prefix {
            if prefix.key.valid_length().is_some() {
                for (index, saved) in prefix.state.saved_tensors().enumerate() {
                    let name = format!("prefix.saved{index}");
                    if index == 0 {
                        audit.lexical(&name, saved)?;
                    } else {
                        audit.floating(&name, saved)?;
                    }
                }
                audit.floating("prefix.logits", &prefix.logits)?;
                audit.floating("prefix.last_hidden", &prefix.last_hidden)?;
            }
        }
        Ok(audit.finish())
    }

    pub fn from_checkpoint_path(
        config: Qwen4Config,
        path: &Path,
        device_id: usize,
        profile: PrecisionProfile,
        capacity: usize,
        allow_online_tune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        Self::load_checkpoint(config, path, device_id, profile, capacity, allow_online_tune, recipe_cache_dir, false)
    }

    /// Prepare an eager phase using the checkpoint's exact activation and weight QDQ math.
    pub fn from_checkpoint_path_source_exact(
        config: Qwen4Config,
        path: &Path,
        device_id: usize,
        profile: PrecisionProfile,
        capacity: usize,
        allow_online_tune: bool,
        recipe_cache_dir: Option<String>,
    ) -> Result<Self> {
        Self::load_checkpoint(config, path, device_id, profile, capacity, allow_online_tune, recipe_cache_dir, true)
    }

    fn load_checkpoint(
        config: Qwen4Config,
        path: &Path,
        device_id: usize,
        profile: PrecisionProfile,
        capacity: usize,
        allow_online_tune: bool,
        recipe_cache_dir: Option<String>,
        source_exact: bool,
    ) -> Result<Self> {
        config.validate()?;
        if capacity == 0 || capacity > DEFAULT_KV_CAPACITY {
            return Err(Error::Contract("Qwen4 KV capacity must be in 1..=33792"));
        }
        let backend = CudaNewBackend::new_with_recipe_options(
            device_id,
            allow_online_tune,
            recipe_cache_dir,
        )?;
        let ctx = backend.context();
        if ctx.caps().sm != 110 {
            return Err(Error::Other(format!(
                "Qwen4's current sparse AOT requires SM110, found SM{}",
                ctx.caps().sm
            )));
        }
        if !apxinf_cuda_new::PreparedRoutedMoe::source_activation_available() {
            return Err(Error::UnsupportedOp(
                "Qwen4 requires the source-profile NVFP4 activation AOT artifacts",
            ));
        }
        let weights = ModelWeights::load(ctx, &config, path, profile, source_exact)?;
        let mut model = Model::new(
            ctx,
            &config,
            std::rc::Rc::clone(&weights.target),
            profile,
            capacity,
        )?;
        if source_exact {
            model.enable_source_exact(ctx)?;
        }
        let cos_sin = text_rotary_table_cuda(ctx, capacity)?;
        let scratch = ProviderWorkspace::default();
        let mut phases = Vec::new();
        for rows in [1, 2, 4, 8, 16, 32, 64, 128] {
            if rows > capacity {
                break;
            }
            let mut phase = ModelPhase::new(ctx, &model, &cos_sin, rows)?;
            copy_cpu_to_cuda_on_stream(
                ctx,
                Tensor::from_i32(vec![rows], &vec![0; rows])?,
                &phase.tokens,
            )?;
            copy_cpu_to_cuda_on_stream(ctx, Tensor::from_i32(vec![1], &[0])?, &phase.position)?;
            // Profiles execute serially on one stream. Each execution retains
            // its selected scratch block; growth cannot invalidate older graphs.
            let session = ExecutionSession::with_provider_workspace(
                GraphWorkspace::new(64 * 1024 * 1024, device_id)?,
                scratch.clone(),
            );
            let prepared = prepare_text_phase(ctx, session, source_exact, || phase.forward(ctx))?;
            prepared.synchronize()?;
            Self::check_flags(&phase)?;
            let last_logits = matrix_rows(ctx, &phase.logits, rows - 1, 1)?;
            // Shared fixed bindings, separate immutable traversal/Graph roles.
            let cached_scalar = if rows == 1 {
                let session = ExecutionSession::with_provider_workspace(
                    GraphWorkspace::new(64 * 1024 * 1024, device_id)?,
                    scratch.clone(),
                );
                // The scalar decode traversal is fully device-driven on every
                // profile (including source-exact), so capture it for replay.
                let step = PreparedPhase::prepare_and_capture(ctx, session, || {
                    phase.forward_cached_scalar(ctx)
                })?;
                step.synchronize()?;
                Self::check_flags(&phase)?;
                Some(step)
            } else {
                None
            };
            phases.push(TextPhase {
                prepared,
                cached_scalar,
                phase,
                last_logits,
                rows,
            });
        }
        model.reset(ctx)?;
        for bound in &phases {
            bound.phase.reset_request_errors(ctx)?;
        }
        let multi_prefill_session = if source_exact {
            if let Some(index) = phases.iter().position(|phase| phase.rows == 128) {
                let session = ExecutionSession::with_provider_workspace(
                    GraphWorkspace::new(128 * 1024 * 1024, device_id)?,
                    scratch.clone(),
                );
                let tokens = vec![0u32; 16 * 128];
                {
                    let bound = &mut phases[index].phase;
                    session.prepare(|| {
                        bound.forward_multi_tile(ctx, &model, &tokens, 16, None)
                    })?;
                }
                Self::check_flags(&phases[index].phase)?;
                model.reset(ctx)?;
                for bound in &phases {
                    bound.phase.reset_request_errors(ctx)?;
                }
                Some(session)
            } else {
                None
            }
        } else {
            None
        };
        backend.synchronize()?;
        let last_hidden =
            ctx.allocate_output(vec![1, 8192].into(), profile.nonquantized_dtype())?;
        let sampling = SamplingResources::prepare(ctx, capacity)?;
        Ok(Self {
            sampling,
            verifiers: Vec::new(),
            draft: None,
            mtp_depth: 0,
            last_speculative: None,
            prefix: None,
            reuse_enabled: false,
            reused_tokens: 0,
            last_hidden,
            phases,
            model,
            weights,
            position: 0,
            error: None,
            graph_enabled: !source_exact,
            exact_prefill: source_exact.then_some(ExactPrefill {
                tail: None,
                rotary: cos_sin,
                workspace: scratch,
            }),
            multi_prefill_session,
            prefill_chunk_limit: 128,
            backend,
        })
    }

    fn validate_input(&self, tokens: &[u32], start: u32) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(Error::Other(format!(
                "Qwen4 request is invalidated; reset before reuse: {error}"
            )));
        }
        if tokens.is_empty() || tokens.iter().any(|&id| id >= 248320) {
            return Err(Error::Contract(
                "Qwen4 requires nonempty in-vocabulary input",
            ));
        }
        if start as usize != self.position {
            return Err(Error::Contract(
                "Qwen4 start_pos must equal the committed position",
            ));
        }
        if tokens.len() > self.model.capacity().saturating_sub(self.position) {
            return Err(Error::Contract(
                "Qwen4 request exceeds its prepared KV capacity",
            ));
        }
        Ok(())
    }

    fn check_flags(phase: &ModelPhase) -> Result<()> {
        for flags in phase.error_flags() {
            let host = to_cpu(flags)?;
            if host.as_i32()?[0] != 0 {
                return Err(Error::Other(format!(
                    "Qwen4 device error flags: {}",
                    host.as_i32()?[0]
                )));
            }
        }
        Ok(())
    }

    fn prefill_rows(&self, remaining: usize) -> usize {
        prefill_rows(remaining, self.prefill_chunk_limit, self.exact_prefill.is_some())
    }

    fn prefill_phase(&self, rows: usize) -> Result<&TextPhase> {
        self.phases
            .iter()
            .find(|phase| phase.rows == rows)
            .or_else(|| {
                self.exact_prefill
                    .as_ref()
                    .and_then(|exact| exact.tail.as_ref())
                    .filter(|phase| phase.rows == rows)
            })
            .ok_or(Error::Contract("Qwen4 prefill phase was not prepared"))
    }

    /// Layer-major multi-tile prefill is available for exact eager phases on
    /// fresh requests whose length is a multiple of the 128-row chunk.
    fn multi_tile_tiles(&self, rows: usize) -> Option<usize> {
        if self.exact_prefill.is_some()
            && self.prefill_chunk_limit == 128
            && !self.reuse_enabled
            && self.position == 0
            && rows >= 256
            && rows % 128 == 0
            && rows / 128 <= 16
            && self.phases.iter().any(|p| p.rows == 128)
        {
            Some(rows / 128)
        } else {
            None
        }
    }

    fn run_multi_prefill(
        &mut self,
        tokens: &[u32],
        tiles: usize,
        all_logits: Option<&Tensor>,
    ) -> Result<()> {
        self.before_target_write();
        let result = (|| {
            let index = self
                .phases
                .iter()
                .position(|p| p.rows == 128)
                .ok_or(Error::Contract("Qwen4 128-row phase was not prepared"))?;
            let session = if all_logits.is_none() && tiles == 16 {
                self.multi_prefill_session.clone()
            } else {
                None
            };
            let ctx = self.backend.context();
            let model = &self.model;
            let bound = &mut self.phases[index];
            match session {
                Some(session) => session.run(|| {
                    bound
                        .phase
                        .forward_multi_tile(ctx, model, tokens, tiles, all_logits)
                })?,
                None => {
                    bound
                        .phase
                        .forward_multi_tile(ctx, model, tokens, tiles, all_logits)?
                }
            }
            Self::check_flags(&bound.phase)?;
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(())
        })();
        self.finish_target_write(result, tokens.len())
    }

    fn upload_phase_input(
        ctx: &CudaContext,
        phase: &ModelPhase,
        tokens: &[u32],
        position: usize,
    ) -> Result<()> {
        let ids = tokens.iter().map(|&id| id as i32).collect::<Vec<_>>();
        copy_cpu_to_cuda_on_stream(
            ctx,
            Tensor::from_i32(vec![tokens.len()], &ids)?,
            &phase.tokens,
        )?;
        copy_cpu_to_cuda_on_stream(ctx, Tensor::from_i32(vec![1], &[position as i32])?, &phase.position)
    }

    fn execute_phase(
        ctx: &CudaContext,
        bound: &mut TextPhase,
        tokens: &[u32],
        position: usize,
        graph_enabled: bool,
    ) -> Result<()> {
        if tokens.len() != bound.rows {
            return Err(Error::Contract(
                "Qwen4 token count differs from its prepared phase",
            ));
        }
        Self::upload_phase_input(ctx, &bound.phase, tokens, position)?;
        let cached = bound.rows == 1 && position > 0;
        let prepared = if cached {
            bound
                .cached_scalar
                .as_ref()
                .ok_or(Error::Contract("cached scalar traversal was not prepared"))?
        } else {
            &bound.prepared
        };
        // Source-exact scalar decode captures the same traversal; its
        // source-ordered indexer fast path is valid while the position stays
        // inside the captured branch (complete <= 512 groups).
        let replay = graph_enabled || (cached && prepared.is_captured() && position <= 2047);
        if replay {
            prepared.replay()?;
        } else {
            prepared.run(|| bound.phase.forward_at(ctx, cached, position))?;
        }
        prepared.synchronize()?;
        Self::check_flags(&bound.phase)?;
        bound.phase.commit_final(ctx, cached)?;
        ctx.synchronize().map_err(Error::Cuda)
    }

    fn run_phase(&mut self, index: usize, tokens: &[u32]) -> Result<()> {
        self.before_target_write();
        let result = Self::execute_phase(
            self.backend.context(),
            &mut self.phases[index],
            tokens,
            self.position,
            self.graph_enabled,
        );
        self.finish_target_write(result, tokens.len())
    }

    fn run_prefill_phase(&mut self, tokens: &[u32]) -> Result<()> {
        let rows = tokens.len();
        if let Some(index) = self.phases.iter().position(|phase| phase.rows == rows) {
            return self.run_phase(index, tokens);
        }
        if self.exact_prefill.is_none() || rows < 2 || rows > self.prefill_chunk_limit {
            return Err(Error::Contract("unsupported Qwen4 prefill row count"));
        }
        self.before_target_write();
        let ctx = self.backend.context();
        let exact = self.exact_prefill.as_mut().expect("exact prefill was checked");
        let result = (|| {
            if let Some(bound) = exact.tail.as_mut().filter(|phase| phase.rows == rows) {
                return Self::execute_phase(ctx, bound, tokens, self.position, false);
            }
            // A different tail width replaces the single eager slot. Drain
            // any consumer of its old logits before releasing its bindings.
            if exact.tail.is_some() {
                ctx.synchronize().map_err(Error::Cuda)?;
                exact.tail = None;
            }
            let mut phase = ModelPhase::new(ctx, &self.model, &exact.rotary, rows)?;
            let last_logits = matrix_rows(ctx, &phase.logits, rows - 1, 1)?;
            let session = ExecutionSession::with_provider_workspace(
                GraphWorkspace::new(64 * 1024 * 1024, ctx.device_id())?,
                exact.workspace.clone(),
            );
            let prepared: Result<PreparedPhase> = (|| {
                Self::upload_phase_input(ctx, &phase, tokens, self.position)?;
                // Preparation executes this phase. Bind the real tokens and
                // position first so this is the only forward and cache write.
                let prepared = PreparedPhase::prepare_eager(ctx, session, || {
                    phase.forward_at(ctx, false, self.position)
                })?;
                Self::check_flags(&phase)?;
                phase.commit_final(ctx, false)?;
                ctx.synchronize().map_err(Error::Cuda)?;
                Ok(prepared)
            })();
            if prepared.is_err() {
                let _ = ctx.synchronize();
            }
            exact.tail = Some(TextPhase {
                prepared: prepared?,
                cached_scalar: None,
                phase,
                last_logits,
                rows,
            });
            Ok(())
        })();
        self.finish_target_write(result, rows)
    }

    fn finish_target_write(&mut self, result: Result<()>, rows: usize) -> Result<()> {
        if let Err(error) = result {
            self.invalidate_prefix();
            self.error = Some(error.to_string());
            return Err(error);
        }
        self.position += rows;
        Ok(())
    }

    /// Eager uses the same already prepared resources/recipes as Graph. This
    /// toggle does not prepare, tune or allocate a different inference path.
    pub fn set_graph_enabled(&mut self, enabled: bool) {
        self.graph_enabled = enabled && self.exact_prefill.is_none();
    }

    /// Select an already prepared maximum chunk size for state/parity checks.
    /// The default is128. This never creates request-dependent graph profiles.
    pub fn set_prefill_chunk_limit(&mut self, limit: usize) -> Result<()> {
        if !self.phases.iter().any(|p| p.rows == limit) {
            return Err(Error::Contract(
                "Qwen4 chunk limit must name an existing prepared row count",
            ));
        }
        if self.prefill_chunk_limit != limit {
            self.invalidate_prefix();
        }
        self.prefill_chunk_limit = limit;
        Ok(())
    }

    pub fn committed_position(&self) -> usize {
        self.position
    }
    pub fn source_payload_bytes(&self) -> usize {
        self.weights.source_payload_bytes
    }

    pub fn reset_sequence(&mut self) -> Result<()> {
        let result = (|| {
            self.backend.synchronize()?;
            self.model.reset(self.backend.context())?;
            for bound in &self.phases {
                bound.phase.reset_request_errors(self.backend.context())?;
            }
            if let Some(tail) = self.exact_prefill.as_ref().and_then(|exact| exact.tail.as_ref()) {
                tail.phase.reset_request_errors(self.backend.context())?;
            }
            for bound in &self.verifiers {
                bound.phase.reset_request_errors(self.backend.context())?;
            }
            if let Some(draft) = &mut self.draft {
                draft.reset(self.backend.context())?;
            }
            self.backend.synchronize()
        })();
        match result {
            Ok(()) => {
                self.position = 0;
                self.error = None;
                self.last_speculative = None;
                self.reused_tokens = 0;
                Ok(())
            }
            Err(error) => {
                self.invalidate_prefix();
                self.error = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// Load-time preparation only, never called by generation. Switching to a
    /// prepared depth does not allocate or capture during a request.
    pub fn prepare_mtp(&mut self, depth: usize) -> Result<()> {
        if !matches!(depth, 0 | 1 | 3) || (depth != 0 && self.model.capacity() < 4) {
            return Err(Error::Contract(
                "Qwen4 MTP needs depth 1/3 and capacity at least 4",
            ));
        }
        if self.position != 0 || self.error.is_some() {
            return Err(Error::Contract(
                "prepare Qwen4 MTP before starting a request",
            ));
        }
        if self.mtp_depth != depth {
            self.invalidate_prefix();
        }
        if depth == 0 {
            self.mtp_depth = 0;
            return Ok(());
        }
        if self.draft.is_none() {
            let result: Result<(DraftRuntime, Vec<TextPhase>)> = (|| {
                let ctx = self.backend.context();
                let cos_sin = text_rotary_table_cuda(ctx, self.model.capacity())?;
                let scratch = ProviderWorkspace::default();
                let draft = DraftRuntime::prepare(
                    ctx,
                    std::rc::Rc::clone(&self.weights.draft),
                    &self.weights.target.embedding,
                    &self.weights.target.head,
                    &cos_sin,
                    self.model.capacity(),
                    self.weights.profile,
                    scratch.clone(),
                )?;
                let mut verifiers = Vec::new();
                for rows in [2, 4] {
                    let mut phase = ModelPhase::new_verifier(ctx, &self.model, &cos_sin, rows)?;
                    apxinf_cuda_new::transfers::zero_cuda(ctx, &phase.tokens)?;
                    apxinf_cuda_new::transfers::zero_cuda(ctx, &phase.position)?;
                    let session = ExecutionSession::with_provider_workspace(
                        GraphWorkspace::new(64 * 1024 * 1024, ctx.device_id())?,
                        scratch.clone(),
                    );
                    let prepared =
                        prepare_text_phase(ctx, session, self.exact_prefill.is_some(), || phase.forward(ctx))?;
                    prepared.synchronize()?;
                    Self::check_flags(&phase)?;
                    let last_logits = matrix_rows(ctx, &phase.logits, rows - 1, 1)?;
                    verifiers.push(TextPhase {
                        prepared,
                        cached_scalar: None,
                        phase,
                        last_logits,
                        rows,
                    });
                }
                self.model.reset(ctx)?;
                self.backend.synchronize()?;
                Ok((draft, verifiers))
            })();
            match result {
                Ok((draft, verifiers)) => {
                    self.draft = Some(draft);
                    self.verifiers = verifiers;
                }
                Err(error) => {
                    self.error = Some(error.to_string());
                    return Err(error);
                }
            }
        }
        self.mtp_depth = depth;
        Ok(())
    }

    fn verify_target(&mut self, inputs: &[u32]) -> Result<usize> {
        self.validate_input(inputs, self.position as u32)?;
        self.before_target_write();
        let index = self
            .verifiers
            .iter()
            .position(|p| p.rows == inputs.len())
            .ok_or(Error::Contract("Qwen4 verifier row count was not prepared"))?;
        let ctx = self.backend.context();
        let bound = &mut self.verifiers[index];
        let ids: Vec<i32> = inputs.iter().map(|&id| id as i32).collect();
        copy_cpu_to_cuda_on_stream(
            ctx,
            Tensor::from_i32(vec![inputs.len()], &ids)?,
            &bound.phase.tokens,
        )?;
        copy_cpu_to_cuda_on_stream(
            ctx,
            Tensor::from_i32(vec![1], &[self.position as i32])?,
            &bound.phase.position,
        )?;
        if self.graph_enabled {
            bound.prepared.replay()?;
        } else {
            bound
                .prepared
                .run(|| bound.phase.forward_at(ctx, false, self.position))?;
        }
        bound.prepared.synchronize()?;
        Self::check_flags(&bound.phase)?;
        // State remains tentative until the reached sampler results decide the
        // accepted prefix, including any early EOS or output-budget boundary.
        Ok(index)
    }

    fn invalidate_prefix(&mut self) {
        if let Some(prefix) = &mut self.prefix {
            prefix.key.invalidate();
        }
    }

    fn before_target_write(&mut self) {
        if let Some(prefix) = &mut self.prefix {
            prefix.key.before_write(self.position);
        }
    }

    fn save_prefix(&mut self, tokens: &[u32], draft: bool, logits: &Tensor) -> Result<()> {
        let Some(prefix) = &mut self.prefix else {
            return Ok(());
        };
        // Invalidate before overwriting the saved buffers; a failed copy must
        // never leave an older key pointing at a partially replaced snapshot.
        prefix.key.invalidate();
        if draft && self.draft.as_ref().unwrap().position() + 1 != self.position {
            return Err(Error::Contract(
                "input prefix must hold back the final draft pair",
            ));
        }
        let ctx = self.backend.context();
        prefix.state.save(ctx)?;
        copy_cuda_to_cuda(ctx, logits, &prefix.logits)?;
        copy_cuda_to_cuda(ctx, &self.last_hidden, &prefix.last_hidden)?;
        self.backend.synchronize()?;
        prefix.key.publish(tokens, draft)
    }

    /// One prefill owner for scalar and MTP requests. A restored MTP prefix of
    /// length P has P-1 teacher pairs and h[P-1] for the first suffix/root pair.
    fn prefill_native(&mut self, input: LlmInput<'_>, draft: bool) -> Result<Tensor> {
        if input.image.is_some() || input.reusable_prefix_tokens > input.token_ids.len() {
            return Err(Error::Contract("invalid Qwen4 text/prefix input"));
        }
        self.validate_input(input.token_ids, 0)?;
        self.reused_tokens = 0;
        let tokens = input.token_ids;
        let boundary = if self.reuse_enabled {
            input.reusable_prefix_tokens
        } else {
            0
        };
        let count = self
            .prefix
            .as_ref()
            .map_or(0, |p| p.key.reusable(tokens, boundary, draft));
        if !draft && count == 0 && boundary == 0 {
            if let Some(tiles) = self.multi_tile_tiles(tokens.len()) {
                self.run_multi_prefill(tokens, tiles, None)?;
                let ctx = self.backend.context();
                let phase = self.prefill_phase(128)?;
                let target_hidden = phase.phase.target_hidden.clone().reshape(vec![128, 8192])?;
                let logits = phase.last_logits.clone();
                let hidden = matrix_rows(ctx, &target_hidden, 127, 1)?;
                if let Err(error) = copy_cuda_to_cuda(ctx, &hidden, &self.last_hidden) {
                    self.invalidate_prefix();
                    self.error = Some(error.to_string());
                    return Err(error);
                }
                if let Err(error) = self.backend.synchronize() {
                    self.invalidate_prefix();
                    self.error = Some(error.to_string());
                    return Err(error);
                }
                return Ok(logits);
            }
        }
        let mut last_logits = None;
        if self.reuse_enabled && count != 0 {
            let prefix = self.prefix.as_ref().unwrap();
            prefix.state.restore(self.backend.context())?;
            copy_cuda_to_cuda(
                self.backend.context(),
                &prefix.last_hidden,
                &self.last_hidden,
            )?;
            if draft {
                self.draft
                    .as_mut()
                    .unwrap()
                    .restore_teacher_prefix(count - 1)?;
            }
            self.backend.synchronize()?;
            self.position = count;
            self.reused_tokens = count;
            last_logits = Some(prefix.logits.clone());
        }
        let mut offset = count;
        while offset < tokens.len() {
            if draft {
                let position = self.draft.as_ref().unwrap().position();
                if offset != 0 && position + 1 == offset {
                    self.draft.as_mut().unwrap().teacher(
                        self.backend.context(),
                        &[tokens[offset]],
                        &self.last_hidden,
                        self.graph_enabled,
                    )?;
                } else if position != offset {
                    return Err(Error::Contract("draft/input prefix alignment was lost"));
                }
            }
            let span = next_prefill_span(
                offset,
                tokens.len(),
                boundary,
                self.prefill_chunk_limit,
                self.exact_prefill.is_some(),
            )?;
            let rows = span.rows;
            self.run_prefill_phase(&tokens[offset..offset + rows])?;
            let phase = self.prefill_phase(rows)?;
            let target_hidden = phase.phase.target_hidden.clone().reshape(vec![rows, 8192])?;
            let logits = phase.last_logits.clone();
            if draft {
                let pairs = span.teacher_pairs;
                if pairs != 0 {
                    let hidden = matrix_rows(
                        self.backend.context(),
                        &target_hidden,
                        0,
                        pairs,
                    )?;
                    self.draft.as_mut().unwrap().teacher(
                        self.backend.context(),
                        &tokens[offset + 1..offset + pairs + 1],
                        &hidden,
                        self.graph_enabled,
                    )?;
                }
            }
            let hidden = matrix_rows(
                self.backend.context(),
                &target_hidden,
                rows - 1,
                1,
            )?;
            copy_cuda_to_cuda(self.backend.context(), &hidden, &self.last_hidden)?;
            offset += rows;
            if span.save_prefix {
                self.save_prefix(&tokens[..boundary], draft, &logits)?;
            }
            last_logits = Some(logits);
        }
        self.backend.synchronize()?;
        last_logits.ok_or(Error::Contract("Qwen4 prefill produced no logits"))
    }

    fn generate_mtp(
        &mut self,
        request: GenerationRequest<'_>,
        on_token: &mut dyn FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        let options = request.options.resolve()?;
        let prompt = request.input.token_ids;
        if prompt.is_empty() || request.input.image.is_some() {
            return Err(Error::Contract("Qwen4 MTP requires a nonempty text prompt"));
        }
        let mut profile = GenerationProfile::new();
        if options.max_new_tokens == 0 {
            self.last_speculative = None;
            profile.finalize(prompt.len(), 0);
            return Ok(GenerationOutput {
                tokens: Vec::new(),
                profile,
            });
        }
        let capacity = prompt
            .len()
            .checked_add(options.max_new_tokens)
            .filter(|&n| n <= self.model.capacity())
            .ok_or(Error::Contract(
                "Qwen4 prompt plus output exceeds prepared capacity",
            ))?;
        let spec = TokenSamplingSpec {
            vocab_size: 248320,
            max_sequence_len: capacity,
        };
        let mut sampler = self.create_token_sampler(spec)?;
        sampler.begin(TokenSamplingInit {
            prompt_token_ids: prompt,
            params: &options.sampling,
            rng: options.rng,
        })?;
        let draft_params = TokenSamplingParams::greedy();
        let mut proposal_sampler = self.create_token_sampler(TokenSamplingSpec {
            vocab_size: 248320,
            max_sequence_len: options
                .max_new_tokens
                .checked_mul(3)
                .ok_or(Error::Contract("draft sampler capacity overflow"))?,
        })?;
        proposal_sampler.begin(TokenSamplingInit {
            prompt_token_ids: &[],
            params: &draft_params,
            rng: options.rng,
        })?;
        self.reset_sequence()?;
        let logits = self.prefill_native(request.input, true)?;
        let first = sampler.sample(NextTokenLogits::last(&logits, 248320)?)?;
        let mut tokens = Vec::with_capacity(options.max_new_tokens);
        let mut current = GeneratedToken {
            token_id: first.token_id,
            logprob: first.logprob,
        };
        tokens.push(current);
        profile.record_first_token();
        profile.run_unprofiled(|| on_token(current));
        let mut stats = new_speculative_stats(self.mtp_depth);
        // h[P-1] + x0 is the held-back true pair, never proposal feedback.
        let mut draft_logits = None;
        if tokens.len() < options.max_new_tokens
            && !options.eos_token_ids.contains(&current.token_id)
        {
            draft_logits = Some(self.draft.as_mut().unwrap().teacher(
                self.backend.context(),
                &[current.token_id],
                &self.last_hidden,
                self.graph_enabled,
            )?);
        }
        while tokens.len() < options.max_new_tokens
            && !options.eos_token_ids.contains(&current.token_id)
        {
            let depth = round_depth(self.mtp_depth, options.max_new_tokens - tokens.len());
            if depth == 0 {
                self.run_phase(0, &[current.token_id])?;
                let sample =
                    sampler.sample(NextTokenLogits::last(&self.phases[0].last_logits, 248320)?)?;
                current = GeneratedToken {
                    token_id: sample.token_id,
                    logprob: sample.logprob,
                };
                tokens.push(current);
                profile.run_unprofiled(|| on_token(current));
                break;
            }
            let base_position = self.position;
            if self.draft.as_ref().unwrap().position() != base_position {
                return Err(Error::Contract(
                    "Qwen4 target/draft teacher positions diverged",
                ));
            }
            let mut proposals = Vec::with_capacity(depth);
            let mut scores = draft_logits
                .take()
                .ok_or(Error::Contract("missing teacher-forced draft scores"))?;
            for i in 0..depth {
                let proposed = proposal_sampler
                    .sample(NextTokenLogits::last(&scores, 248320)?)?
                    .token_id;
                proposals.push(proposed);
                if i + 1 < depth {
                    scores = self.draft.as_mut().unwrap().proposal(
                        self.backend.context(),
                        proposed,
                        self.graph_enabled,
                    )?;
                }
            }
            let mut inputs = Vec::with_capacity(depth + 1);
            inputs.push(current.token_id);
            inputs.extend_from_slice(&proposals);
            let index = self.verify_target(&inputs)?;
            let mut round = Verification::new(
                &proposals,
                options.max_new_tokens - tokens.len(),
                &options.eos_token_ids,
            )?;
            let mut emitted = Vec::with_capacity(depth + 1);
            for row in 0..=depth {
                let sample = sampler.sample(NextTokenLogits::row(
                    &self.verifiers[index].phase.logits,
                    row,
                    248320,
                )?)?;
                current = GeneratedToken {
                    token_id: sample.token_id,
                    logprob: sample.logprob,
                };
                emitted.push(current.token_id);
                tokens.push(current);
                let more = round.observe(current.token_id)?;
                profile.run_unprofiled(|| on_token(current));
                if !more {
                    break;
                }
            }
            self.verifiers[index]
                .phase
                .commit_prefix(self.backend.context(), round.emitted)?;
            self.backend.synchronize()?;
            self.position += round.emitted;
            stats.rounds += 1;
            stats.proposed_tokens += depth;
            stats.verified_accepted_tokens += round.matches;
            stats.committed_accepted_tokens += round.matches;
            stats.target_verified_rows += depth + 1;
            stats.target_committed_rows += round.emitted;
            stats.target_rolled_back_rows += depth + 1 - round.emitted;
            stats.correction_tokens += usize::from(round.correction);
            stats.bonus_tokens += usize::from(round.bonus);
            if round.matches == 0 {
                stats.zero_accept_rounds += 1;
            } else if round.matches == depth {
                stats.full_accept_rounds += 1;
            } else {
                stats.partial_accept_rounds += 1;
            }
            for d in 0..depth {
                stats.proposed_by_depth[d] += 1;
                if d < round.matches {
                    stats.matched_by_depth[d] += 1;
                    stats.accepted_prefix_by_depth[d] += 1;
                }
            }
            self.draft.as_mut().unwrap().truncate(base_position)?;
            if tokens.len() < options.max_new_tokens
                && !options.eos_token_ids.contains(&current.token_id)
            {
                let hidden = matrix_rows(
                    self.backend.context(),
                    &self.verifiers[index]
                        .phase
                        .target_hidden
                        .reshape(vec![depth + 1, 8192])?,
                    0,
                    round.emitted,
                )?;
                draft_logits = Some(self.draft.as_mut().unwrap().teacher(
                    self.backend.context(),
                    &emitted,
                    &hidden,
                    self.graph_enabled,
                )?);
            }
        }
        self.backend.synchronize()?;
        stats.emitted_tokens = tokens.len();
        self.last_speculative = Some(stats);
        profile.record_decode_end();
        profile.finalize_with_reuse(prompt.len(), tokens.len(), self.reused_tokens);
        Ok(GenerationOutput { tokens, profile })
    }
}

fn new_speculative_stats(depth: usize) -> SpeculativeGenerationStats {
    SpeculativeGenerationStats {
        implementation: "cuda_qwen4_linear_mtp",
        draft_steps: depth,
        rounds: 0,
        zero_accept_rounds: 0,
        partial_accept_rounds: 0,
        full_accept_rounds: 0,
        proposed_tokens: 0,
        verified_accepted_tokens: 0,
        committed_accepted_tokens: 0,
        correction_tokens: 0,
        bonus_tokens: 0,
        emitted_tokens: 0,
        target_verified_rows: 0,
        target_committed_rows: 0,
        target_rolled_back_rows: 0,
        proposed_by_depth: vec![0; depth],
        matched_by_depth: vec![0; depth],
        accepted_prefix_by_depth: vec![0; depth],
    }
}

impl Drop for Qwen4 {
    fn drop(&mut self) {
        let _ = self.backend.synchronize();
    }
}

impl LlmTrait for Qwen4 {
    fn load(
        _config: ModelConfig,
        _weights: HashMap<String, Tensor>,
        _device: Device,
    ) -> Result<Self> {
        Err(Error::Contract(
            "load Qwen4 through AutoModel with its nested config and original shards",
        ))
    }

    fn forward(&mut self, token_ids: &[u32], start_pos: u32) -> Result<Tensor> {
        self.validate_input(token_ids, start_pos)?;
        if token_ids.len() == 1 {
            self.run_phase(0, token_ids)?;
            return Ok(self.phases[0].phase.logits.clone());
        }
        // Full-forward keeps every requested logit row. Generation-oriented
        // prefill below reuses only the final row of its last executed phase.
        let output = self
            .backend
            .context()
            .allocate_output(vec![token_ids.len(), 248320].into(), DType::F32)?;
        if let Some(tiles) = self.multi_tile_tiles(token_ids.len()) {
            if let Err(error) = self.run_multi_prefill(token_ids, tiles, Some(&output)) {
                self.invalidate_prefix();
                self.error = Some(error.to_string());
                return Err(error);
            }
            if let Err(error) = self.backend.synchronize() {
                self.invalidate_prefix();
                self.error = Some(error.to_string());
                return Err(error);
            }
            return Ok(output);
        }
        let mut offset = 0;
        let mut schedule = Vec::new();
        while offset < token_ids.len() {
            let rows = self.prefill_rows(token_ids.len() - offset);
            schedule.push((
                offset,
                rows,
                matrix_rows(self.backend.context(), &output, offset, rows)?,
            ));
            offset += rows;
        }
        for (offset, rows, destination) in schedule {
            self.run_prefill_phase(&token_ids[offset..offset + rows])?;
            if let Err(error) = copy_cuda_to_cuda(
                self.backend.context(),
                &self.prefill_phase(rows)?.phase.logits,
                &destination,
            ) {
                self.invalidate_prefix();
                self.error = Some(error.to_string());
                return Err(error);
            }
        }
        if let Err(error) = self.backend.synchronize() {
            self.invalidate_prefix();
            self.error = Some(error.to_string());
            return Err(error);
        }
        Ok(output)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        let result = self.prefill_native(input, false);
        if let Err(error) = &result {
            self.invalidate_prefix();
            self.error = Some(error.to_string());
        }
        result
    }

    fn set_context_reuse(&mut self, enabled: bool) -> Result<()> {
        if enabled && self.prefix.is_none() {
            if self.position != 0 || self.error.is_some() {
                return Err(Error::Contract(
                    "prepare prefix reuse at a clean request boundary",
                ));
            }
            let ctx = self.backend.context();
            self.prefix = Some(InputPrefix {
                key: PrefixKey::default(),
                state: self.model.prepare_prefix_checkpoint(ctx)?,
                logits: ctx.allocate_output(vec![1, 248320].into(), DType::F32)?,
                last_hidden: ctx.allocate_output(
                    vec![1, 8192].into(),
                    self.weights.profile.nonquantized_dtype(),
                )?,
            });
        }
        if !enabled {
            self.invalidate_prefix();
        }
        self.reuse_enabled = enabled;
        self.reused_tokens = 0;
        Ok(())
    }

    fn reused_input_tokens(&self) -> usize {
        self.reused_tokens
    }

    fn backend(&self) -> &dyn Backend {
        &self.backend
    }
    fn create_token_sampler(&self, spec: TokenSamplingSpec) -> Result<Box<dyn TokenSampler>> {
        self.sampling.lease(spec)
    }
    fn generate_streaming_with_options_dyn(
        &mut self,
        request: GenerationRequest<'_>,
        on_token: &mut dyn FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        let options = request.options.resolve()?;
        self.last_speculative = None;
        let result = if self.mtp_depth == 0
            || request.options.speculative_decoding == Some(false)
            || !matches!(options.sampling.selection, TokenSelection::Greedy)
        {
            crate::llm_trait::generate_streaming_with_options(self, request, on_token)
        } else {
            self.generate_mtp(request, on_token)
        };
        if let Err(error) = &result {
            self.invalidate_prefix();
            self.error = Some(error.to_string());
        }
        result
    }

    fn generate_streaming_with_options(
        &mut self,
        request: GenerationRequest<'_>,
        mut on_token: impl FnMut(GeneratedToken),
    ) -> Result<GenerationOutput> {
        self.generate_streaming_with_options_dyn(request, &mut on_token)
    }

    fn generate_streaming(
        &mut self,
        input: LlmInput<'_>,
        max_new_tokens: usize,
        mut on_token: impl FnMut(u32),
        eos_token_id: Option<u32>,
    ) -> Result<(Vec<u32>, GenerationProfile)> {
        self.generate_streaming_dyn(input, max_new_tokens, &mut on_token, eos_token_id)
    }

    fn generate_streaming_dyn(
        &mut self,
        input: LlmInput<'_>,
        max_new_tokens: usize,
        on_token: &mut dyn FnMut(u32),
        eos_token_id: Option<u32>,
    ) -> Result<(Vec<u32>, GenerationProfile)> {
        let options =
            crate::generation_config::GenerationOptions::greedy(max_new_tokens, eos_token_id);
        let output = self.generate_streaming_with_options_dyn(
            GenerationRequest {
                input,
                options: &options,
            },
            &mut |t| on_token(t.token_id),
        )?;
        Ok((output.token_ids(), output.profile))
    }

    fn speculative_generation_stats(&self) -> Option<SpeculativeGenerationStats> {
        self.last_speculative.clone()
    }
    fn reset(&mut self) {
        let _ = self.reset_sequence();
    }
    fn vocab_size(&self) -> usize {
        248320
    }

    fn prewarm_decode(&mut self, prompt_len: usize, max_new_tokens: usize) {
        // The shared request hook cannot return Result. Retain admission
        // failure so prefill rejects it before uploading/evaluating any token.
        if prompt_len
            .checked_add(max_new_tokens)
            .is_none_or(|n| n > self.model.capacity())
        {
            self.error = Some("prompt plus generation budget exceeds Qwen4 KV capacity".into());
        }
    }

    fn preparation_status(&self) -> TextPreparationStatus {
        TextPreparationStatus {
            state: if self.error.is_some() {
                TextPreparationState::Invalidated
            } else {
                TextPreparationState::Ready
            },
            implementation: "cuda_qwen4",
            variant: Some(match (
                self.weights.profile,
                self.exact_prefill.is_some(),
                self.mtp_depth,
            ) {
                (PrecisionProfile::Bf16, true, 1) => "bf16-exact-mtp1",
                (PrecisionProfile::Bf16, true, 3) => "bf16-exact-mtp3",
                (PrecisionProfile::Fp16, true, 1) => "fp16-exact-mtp1",
                (PrecisionProfile::Fp16, true, 3) => "fp16-exact-mtp3",
                (PrecisionProfile::Bf16, true, _) => "bf16-exact",
                (PrecisionProfile::Fp16, true, _) => "fp16-exact",
                (PrecisionProfile::Bf16, false, _) => "bf16",
                (PrecisionProfile::Fp16, false, _) => "fp16",
            }),
            compiled_scopes: if self.exact_prefill.is_some() {
                Vec::new()
            } else if self.draft.is_some() {
                vec![
                    TextCompilationScope::DecodeStep,
                    TextCompilationScope::DraftProposal,
                ]
            } else {
                vec![TextCompilationScope::DecodeStep]
            },
            prepared_prompt_tokens: None,
            prepared_sequence_lengths: self.phases.iter().map(|p| p.rows).collect(),
            kv_capacity: Some(self.model.capacity()),
            max_decode_rows: Some(if self.mtp_depth == 0 {
                1
            } else {
                self.mtp_depth + 1
            }),
            error: self.error.clone(),
        }
    }
}

//! Prepared linear-MTP draft execution. Cached rows at or after `position`
//! are tentative: only teacher forcing with true target hidden publishes them.
use std::rc::Rc;

use apxinf_core::{Error, Result, Tensor};
use apxinf_cuda_new::ops::GraphWorkspace;
use apxinf_cuda_new::transfers::{
    copy_cpu_to_cuda_on_stream, copy_cuda_to_cuda, matrix_rows, to_cpu, zero_cuda,
};
use apxinf_cuda_new::{CudaContext, ExecutionSession, PreparedPhase, ProviderWorkspace};

use super::{
    config::PrecisionProfile,
    draft::{DraftHeadRows, DraftPhase, DraftState},
    draft_weights::DraftWeights,
};

struct BoundDraft {
    prepared: PreparedPhase,
    phase: DraftPhase,
    last_hidden: Tensor,
    rows: usize,
}

pub(super) struct DraftRuntime {
    phases: Vec<BoundDraft>,
    state: Rc<DraftState>,
    /// Last materialized hidden, copied before a reused phase can overwrite it.
    feedback: Tensor,
    position: usize,
    feedback_ready: bool,
}

impl DraftRuntime {
    pub(super) fn audit(&self, audit: &mut super::state_audit::StateAudit<'_>) -> Result<()> {
        self.state.audit(audit, self.position)?;
        if self.feedback_ready {
            audit.floating("draft.feedback", &self.feedback)?;
        }
        Ok(())
    }

    pub fn prepare(
        ctx: &CudaContext,
        weights: Rc<DraftWeights>,
        embedding: &Tensor,
        head: &Tensor,
        cos_sin: &Tensor,
        capacity: usize,
        profile: PrecisionProfile,
        scratch: ProviderWorkspace,
    ) -> Result<Self> {
        let state = DraftState::new(ctx, capacity, profile)?;
        let mut phases = Vec::new();
        for rows in [1, 2, 4, 8, 16, 32, 64, 128] {
            if rows > capacity {
                break;
            }
            let mut phase = DraftPhase::new(
                ctx,
                Rc::clone(&weights),
                Rc::clone(&state),
                embedding,
                head,
                cos_sin,
                rows,
                profile,
                DraftHeadRows::Last,
            )?;
            zero_cuda(ctx, &phase.tokens)?;
            zero_cuda(ctx, &phase.position)?;
            zero_cuda(ctx, &phase.base_feedback)?;
            zero_cuda(ctx, &phase.draft_feedback)?;
            let session = ExecutionSession::with_provider_workspace(
                GraphWorkspace::new(64 * 1024 * 1024, ctx.device_id())?,
                scratch.clone(),
            );
            let prepared = PreparedPhase::prepare_and_capture(ctx, session, || phase.forward(ctx))?;
            prepared.synchronize()?;
            Self::check_flags(&phase)?;
            let last_hidden =
                matrix_rows(ctx, &phase.hidden.reshape(vec![rows, 8192])?, rows - 1, 1)?;
            phases.push(BoundDraft {
                prepared,
                phase,
                last_hidden,
                rows,
            });
        }
        let feedback = ctx.allocate_output(vec![1, 8192].into(), profile.nonquantized_dtype())?;
        let mut result = Self {
            phases,
            state,
            feedback,
            position: 0,
            feedback_ready: false,
        };
        result.reset(ctx)?;
        Ok(result)
    }

    fn check_flags(phase: &DraftPhase) -> Result<()> {
        let flags = to_cpu(phase.error_flags())?;
        if flags.as_i32()?[0] != 0 {
            return Err(Error::Other(format!(
                "Qwen4 draft flags: {}",
                flags.as_i32()?[0]
            )));
        }
        Ok(())
    }

    pub fn reset(&mut self, ctx: &CudaContext) -> Result<()> {
        self.state.reset_request_flags(ctx)?;
        zero_cuda(ctx, &self.feedback)?;
        self.position = 0;
        self.feedback_ready = false;
        Ok(())
    }

    /// Exclude proposal-only rows. QSA's causal range excludes future raw keys
    /// and recomputes an incomplete compressed group when the tail is replaced.
    pub fn truncate(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(Error::Contract("cannot advance draft by truncation"));
        }
        self.position = position;
        // Feedback still contains the speculative tail. A true teacher span
        // must replace it before the next proposal.
        self.feedback_ready = false;
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Restore only a caller-proven append-only teacher prefix. Its raw KV and
    /// completed index groups must still be present. The held-back true pair
    /// replaces feedback before proposals, so no speculative hidden is reused.
    pub fn restore_teacher_prefix(&mut self, position: usize) -> Result<()> {
        if position > self.state.capacity() {
            return Err(Error::Contract("draft prefix exceeds its bound capacity"));
        }
        self.position = position;
        self.feedback_ready = false;
        Ok(())
    }

    fn run(
        &mut self,
        ctx: &CudaContext,
        index: usize,
        tokens: &[u32],
        target_hidden: Option<&Tensor>,
        graph: bool,
    ) -> Result<Tensor> {
        let bound = &mut self.phases[index];
        if tokens.len() != bound.rows
            || tokens.iter().any(|&id| id >= 248320)
            || self.position + tokens.len() > self.state.capacity()
            || (target_hidden.is_none() && tokens.len() != 1)
        {
            return Err(Error::Contract("invalid prepared Qwen4 draft span"));
        }
        if let Some(hidden) = target_hidden {
            if hidden.shape().dims() != [tokens.len(), 8192]
                || hidden.dtype() != bound.phase.base_feedback.dtype()
                || hidden.device() != bound.phase.base_feedback.device()
            {
                return Err(Error::Contract(
                    "draft teacher hidden must match the shifted token span",
                ));
            }
            copy_cuda_to_cuda(
                ctx,
                hidden,
                &bound
                    .phase
                    .base_feedback
                    .reshape(vec![tokens.len(), 8192])?,
            )?;
            zero_cuda(ctx, &bound.phase.draft_feedback)?;
        } else {
            zero_cuda(ctx, &bound.phase.base_feedback)?;
            copy_cuda_to_cuda(
                ctx,
                &self.feedback,
                &bound.phase.draft_feedback.reshape(vec![1, 8192])?,
            )?;
        }
        let ids: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        copy_cpu_to_cuda_on_stream(
            ctx,
            Tensor::from_i32(vec![tokens.len()], &ids)?,
            &bound.phase.tokens,
        )?;
        copy_cpu_to_cuda_on_stream(
            ctx,
            Tensor::from_i32(vec![1], &[self.position as i32])?,
            &bound.phase.position,
        )?;
        if graph {
            bound.prepared.replay()?;
        } else {
            bound.prepared.run(|| bound.phase.forward(ctx))?;
        }
        bound.prepared.synchronize()?;
        Self::check_flags(&bound.phase)?;
        copy_cuda_to_cuda(ctx, &bound.last_hidden, &self.feedback)?;
        self.position += tokens.len();
        self.feedback_ready = true;
        Ok(bound.phase.logits.clone())
    }

    /// `hidden[i]` follows consuming target token i, while `tokens[i]` is the
    /// next token i+1. Teacher forcing overwrites any logically discarded tail.
    pub fn teacher(
        &mut self,
        ctx: &CudaContext,
        tokens: &[u32],
        hidden: &Tensor,
        graph: bool,
    ) -> Result<Tensor> {
        if tokens.is_empty() || hidden.shape().dims() != [tokens.len(), 8192] {
            return Err(Error::Contract("empty or misaligned draft teacher span"));
        }
        let mut offset = 0;
        let mut logits = None;
        while offset < tokens.len() {
            let index = self
                .phases
                .iter()
                .rposition(|p| p.rows <= tokens.len() - offset)
                .unwrap();
            let rows = self.phases[index].rows;
            let source = matrix_rows(ctx, hidden, offset, rows)?;
            logits = Some(self.run(
                ctx,
                index,
                &tokens[offset..offset + rows],
                Some(&source),
                graph,
            )?);
            offset += rows;
        }
        Ok(logits.unwrap())
    }

    pub fn proposal(&mut self, ctx: &CudaContext, token: u32, graph: bool) -> Result<Tensor> {
        if !self.feedback_ready {
            return Err(Error::Contract(
                "teacher-force the accepted draft prefix before proposing",
            ));
        }
        self.run(ctx, 0, &[token], None, graph)
    }
}

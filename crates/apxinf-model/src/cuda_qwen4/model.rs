//! Text target connectivity. Runtime IO, position publication, Graph policy
//! and speculative snapshots belong to the family LLM runner.
use std::rc::Rc;

use apxinf_core::{DType, Device, Error, Result, Tensor};
use apxinf_cuda_new::ops::block_indexer::SourceBlockIndexerWorkspace;
use apxinf_cuda_new::ops::quantization::cast;
use apxinf_cuda_new::ops::{embedding_gather, gemm, GemmArgs, GemmWeightLayout};
use apxinf_cuda_new::transfers::{
    copy_cuda_columns, copy_cuda_to_cuda, matrix_rows, to_cuda_on_stream,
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
    head_output: Tensor,
    /// F32 full logits, `[rows, vocab]`, without a host conversion or BF16 detour.
    pub logits: Tensor,
    /// Four-stream hidden before the final mixer, retained for MTP feedback.
    pub target_hidden: Tensor,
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
            let layer = match &model.exact_moe_workspace {
                Some(workspace) => LayerPhase::new_source_exact(
                    ctx, weights, state, bindings, model.profile, verifier, workspace,
                )?,
                None if verifier => LayerPhase::new_verifier(ctx, weights, state, bindings, model.profile)?,
                None => LayerPhase::new(ctx, weights, state, bindings, model.profile)?,
            };
            previous = layer.output.clone();
            layers.push(layer);
        }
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
            final_mixer: if verifier {
                HyperConnectionBuffers::new_verifier(ctx, rows, dt)?
            } else {
                HyperConnectionBuffers::new(ctx, rows, dt)?
            },
            head_output: ctx.allocate_output(vec![rows, 248320].into(), dt)?,
            logits: ctx.allocate_output(vec![rows, 248320].into(), DType::F32)?,
            target_hidden: previous,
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
        hyper_connection::read(
            ctx,
            &self.weights.final_mixer,
            &self.target_hidden,
            &mut self.final_mixer,
        )?;
        let mut head = GemmArgs::new(
            &self.final_mixer.mixed,
            &self.weights.head,
            &mut self.head_output,
        );
        head.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, head)?;
        cast(ctx, &self.head_output, &self.logits)
    }

    /// Inspect both sticky flag words at the public completion boundary before
    /// publishing any recurrent/history state. A failure invalidates the request.
    pub fn error_flags(&self) -> [&Tensor; 2] {
        [&self.state.flags, &self.ple.error_flags]
    }

    /// Call only after successful completion and flag validation. This accepts
    /// the entire phase; verifier profiles can also select a shorter prefix.
    pub fn commit_final(&self, ctx: &CudaContext) -> Result<()> {
        for layer in &self.layers {
            layer.commit_final(ctx)?;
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

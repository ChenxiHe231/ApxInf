//! MTP input prefix from pinned Edge e8a6f4b8, modeling_qwen4_exp_mtp.py.
//! Feedback is normalized over the entire8192-wide bus. The hidden projection
//! is shared across its four2048-wide streams; embedding enters each with unit
//! weight. This prefix is not an MTP decoder/proposer or rollback controller.
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::ops::{
    elementwise_add, gemm, grouped_mixer, GemmArgs, GemmWeightLayout, GroupedMixerArgs,
};
use apxinf_cuda_new::transfers::copy_cuda_columns;
use apxinf_cuda_new::CudaContext;

pub struct MtpInputWeights<'a> {
    pub embedding_norm: &'a Tensor,
    pub hidden_norm: &'a Tensor,
    pub embedding_projection: &'a Tensor,
    pub hidden_projection: &'a Tensor,
}

pub struct MtpInputPhase {
    embedding_groups: Tensor,
    embedding_rms_lanes: u32,
    base_feedback: Tensor,
    draft_feedback: Tensor,
    feedback_sum: Tensor,
    feedback_groups: Tensor,
    embedding_gamma: Tensor,
    hidden_gamma: Tensor,
    embedding_weight: Tensor,
    hidden_weight: Tensor,
    normalized_embedding: Tensor,
    normalized_embedding_groups: Tensor,
    normalized_hidden_groups: Tensor,
    normalized_hidden_matrix: Tensor,
    projected_embedding: Tensor,
    projected_hidden_matrix: Tensor,
    projected_hidden: Tensor,
    repeated_embedding: Tensor,
    output_matrix: Tensor,
    pub output: Tensor,
}

impl MtpInputPhase {
    /// Bind all input/weight addresses and views before preparation/capture.
    /// The caller zeroes the unused feedback source on the owning stream.
    pub fn new(
        ctx: &CudaContext,
        weights: MtpInputWeights<'_>,
        embedding: &Tensor,
        base_feedback: &Tensor,
        draft_feedback: &Tensor,
    ) -> Result<Self> {
        let shape = embedding.shape().dims();
        let dt = embedding.dtype();
        if shape.len() != 2
            || shape[1] != 2048
            || !(1..=32768).contains(&shape[0])
            || !matches!(dt, DType::BF16 | DType::F16)
        {
            return Err(Error::Contract(
                "invalid MTP input embedding geometry/profile",
            ));
        }
        let rows = shape[0];
        for (tensor, expected) in [
            (base_feedback, &[rows, 4, 2048][..]),
            (draft_feedback, &[rows, 4, 2048][..]),
            (weights.embedding_norm, &[2048][..]),
            (weights.hidden_norm, &[8192][..]),
            (weights.embedding_projection, &[2048, 2048][..]),
            (weights.hidden_projection, &[2048, 2048][..]),
        ] {
            if tensor.shape().dims() != expected
                || tensor.dtype() != dt
                || tensor.device() != embedding.device()
            {
                return Err(Error::Contract("invalid MTP input weight/feedback binding"));
            }
        }
        let allocate = |cols| ctx.allocate_output(vec![rows, cols].into(), dt);
        let feedback_sum = ctx.allocate_output(vec![rows, 4, 2048].into(), dt)?;
        let normalized_embedding = allocate(2048)?;
        let normalized_hidden = allocate(8192)?;
        let projected_hidden = allocate(8192)?;
        let output_matrix = allocate(8192)?;
        Ok(Self {
            embedding_groups: embedding.reshape(vec![rows, 1, 2048])?,
            embedding_rms_lanes: super::config::grouped_rms_lanes(rows, 1),
            base_feedback: base_feedback.clone(),
            draft_feedback: draft_feedback.clone(),
            feedback_groups: feedback_sum.reshape(vec![rows, 1, 8192])?,
            feedback_sum,
            embedding_gamma: weights.embedding_norm.reshape(vec![1, 2048])?,
            hidden_gamma: weights.hidden_norm.reshape(vec![1, 8192])?,
            embedding_weight: weights.embedding_projection.clone(),
            hidden_weight: weights.hidden_projection.clone(),
            normalized_embedding_groups: normalized_embedding.reshape(vec![rows, 1, 2048])?,
            normalized_embedding,
            normalized_hidden_groups: normalized_hidden.reshape(vec![rows, 1, 8192])?,
            normalized_hidden_matrix: normalized_hidden.reshape(vec![rows * 4, 2048])?,
            projected_embedding: allocate(2048)?,
            projected_hidden_matrix: projected_hidden.reshape(vec![rows * 4, 2048])?,
            projected_hidden,
            repeated_embedding: allocate(8192)?,
            output: output_matrix.reshape(vec![rows, 4, 2048])?,
            output_matrix,
        })
    }

    /// Two source-profile projections and independent2048/8192-wide norms.
    /// No input upload, allocation, position update or state commit occurs here.
    pub fn forward(&mut self, ctx: &CudaContext) -> Result<()> {
        grouped_mixer(
            ctx,
            GroupedMixerArgs::RmsNormOrderedWithLanes {
                input: &self.embedding_groups,
                gamma: &self.embedding_gamma,
                output: &self.normalized_embedding_groups,
                epsilon: 1e-6,
                lanes: self.embedding_rms_lanes,
            },
        )?;
        let mut projection = GemmArgs::new(
            &self.normalized_embedding,
            &self.embedding_weight,
            &mut self.projected_embedding,
        );
        projection.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, projection)?;
        elementwise_add(
            ctx,
            &self.base_feedback,
            &self.draft_feedback,
            &self.feedback_sum,
        )?;
        grouped_mixer(
            ctx,
            GroupedMixerArgs::RmsNorm {
                input: &self.feedback_groups,
                gamma: &self.hidden_gamma,
                output: &self.normalized_hidden_groups,
                epsilon: 1e-6,
            },
        )?;
        let mut projection = GemmArgs::new(
            &self.normalized_hidden_matrix,
            &self.hidden_weight,
            &mut self.projected_hidden_matrix,
        );
        projection.weight_layout = GemmWeightLayout::OutputMajor;
        gemm(ctx, projection)?;
        for stream in 0..4 {
            copy_cuda_columns(
                ctx,
                &self.projected_embedding,
                &self.repeated_embedding,
                stream * 2048,
            )?;
        }
        elementwise_add(
            ctx,
            &self.projected_hidden,
            &self.repeated_embedding,
            &self.output_matrix,
        )
    }
}

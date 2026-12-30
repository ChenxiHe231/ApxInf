//! Two load-time samplers with independent request leases. The backend keeps
//! its existing categorical math; this owner only bounds resources and history.
use apxinf_core::{
    Error, NextTokenLogits, Result, TokenSample, TokenSampler, TokenSamplingInit, TokenSamplingSpec,
};
use std::{cell::RefCell, rc::Rc};

type Slots = Rc<RefCell<[Option<Box<dyn TokenSampler>>; 2]>>;
pub(super) struct SamplingResources {
    slots: Slots,
    prepared: TokenSamplingSpec,
}

impl SamplingResources {
    #[cfg(feature = "cuda")]
    pub fn prepare(ctx: &apxinf_cuda_new::CudaContext, capacity: usize) -> Result<Self> {
        use apxinf_core::{RngKey, Tensor, TokenPenalties, TokenSamplingParams, TokenSelection};
        use apxinf_cuda_new::{sampling::create_token_sampler, transfers::to_cuda_on_stream};
        if !(1..=33792).contains(&capacity) {
            return Err(Error::Contract("invalid Qwen4 sampling capacity"));
        }
        let spec = TokenSamplingSpec {
            vocab_size: 248320,
            max_sequence_len: capacity * 3,
        };
        let mut slots = [
            create_token_sampler(ctx, spec)?,
            create_token_sampler(ctx, spec)?,
        ];
        let logits = to_cuda_on_stream(
            ctx,
            Tensor::from_f32(vec![1, spec.vocab_size], &vec![0.; spec.vocab_size])?,
        )?;
        // Warm greedy, penalty/logprob and random sort/scan branches before
        // inference. Both target profiles publish FP32 categorical scores.
        let mut policies = vec![TokenSamplingParams::greedy()];
        for selection in [
            TokenSelection::Greedy,
            TokenSelection::Random {
                temperature: 0.7,
                top_k: Some(20),
                top_p: 0.95,
            },
            TokenSelection::Random {
                temperature: 1.,
                top_k: None,
                top_p: 1.,
            },
        ] {
            policies.push(TokenSamplingParams {
                selection,
                penalties: TokenPenalties {
                    repetition: 1.1,
                    frequency: 0.2,
                    presence: 0.3,
                },
                return_logprob: true,
            });
        }
        for sampler in &mut slots {
            for params in &policies {
                sampler.begin(TokenSamplingInit {
                    prompt_token_ids: &[0],
                    params,
                    rng: RngKey::default(),
                })?;
                sampler.sample(NextTokenLogits::last(&logits, spec.vocab_size)?)?;
            }
        }
        ctx.synchronize().map_err(Error::Cuda)?;
        Self::from_prepared(slots, spec)
    }

    fn from_prepared(
        samplers: [Box<dyn TokenSampler>; 2],
        prepared: TokenSamplingSpec,
    ) -> Result<Self> {
        prepared.validate()?;
        if samplers.iter().any(|s| {
            s.spec().vocab_size != prepared.vocab_size
                || s.spec().max_sequence_len < prepared.max_sequence_len
        }) {
            return Err(Error::Contract(
                "prepared Qwen4 samplers do not cover their declared capacity",
            ));
        }
        Ok(Self {
            slots: Rc::new(RefCell::new(samplers.map(Some))),
            prepared,
        })
    }

    pub fn lease(&self, spec: TokenSamplingSpec) -> Result<Box<dyn TokenSampler>> {
        spec.validate()?;
        if spec.vocab_size != self.prepared.vocab_size
            || spec.max_sequence_len > self.prepared.max_sequence_len
        {
            return Err(Error::Contract(
                "Qwen4 sampler request exceeds prepared resources",
            ));
        }
        let mut slots = self.slots.borrow_mut();
        let index = slots
            .iter()
            .position(Option::is_some)
            .ok_or(Error::Contract(
                "Qwen4 sampling resources are already leased",
            ))?;
        let inner = slots[index].take();
        Ok(Box::new(SamplerLease {
            inner,
            slots: Rc::clone(&self.slots),
            index,
            spec,
            sequence_len: None,
        }))
    }
}

struct SamplerLease {
    inner: Option<Box<dyn TokenSampler>>,
    slots: Slots,
    index: usize,
    spec: TokenSamplingSpec,
    sequence_len: Option<usize>,
}
impl TokenSampler for SamplerLease {
    fn spec(&self) -> TokenSamplingSpec {
        self.spec
    }
    fn begin(&mut self, init: TokenSamplingInit<'_>) -> Result<()> {
        self.sequence_len = None;
        if init.prompt_token_ids.len() > self.spec.max_sequence_len {
            return Err(Error::Contract(
                "prompt exceeds the requested Qwen4 sampler capacity",
            ));
        }
        self.inner.as_mut().unwrap().begin(init)?;
        self.sequence_len = Some(init.prompt_token_ids.len());
        Ok(())
    }
    fn sample(&mut self, logits: NextTokenLogits<'_>) -> Result<TokenSample> {
        let length = self.sequence_len.ok_or(Error::Contract(
            "begin the Qwen4 sampling request before sampling",
        ))?;
        if length >= self.spec.max_sequence_len {
            return Err(Error::Contract(
                "Qwen4 sampler reached its requested sequence capacity",
            ));
        }
        let token = self.inner.as_mut().unwrap().sample(logits)?;
        self.sequence_len = Some(length + 1);
        Ok(token)
    }
}
impl Drop for SamplerLease {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            let mut slots = self.slots.borrow_mut();
            debug_assert!(slots[self.index].is_none());
            slots[self.index] = Some(inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_core::{RngKey, Tensor, TokenSamplingParams};
    struct Fake {
        id: u32,
        spec: TokenSamplingSpec,
        drops: Rc<RefCell<Vec<u32>>>,
    }
    impl TokenSampler for Fake {
        fn spec(&self) -> TokenSamplingSpec {
            self.spec
        }
        fn begin(&mut self, init: TokenSamplingInit<'_>) -> Result<()> {
            init.params.validate(self.spec.vocab_size)
        }
        fn sample(&mut self, _: NextTokenLogits<'_>) -> Result<TokenSample> {
            Ok(TokenSample {
                token_id: self.id,
                logprob: None,
            })
        }
    }
    impl Drop for Fake {
        fn drop(&mut self) {
            self.drops.borrow_mut().push(self.id);
        }
    }
    fn resources() -> (SamplingResources, Rc<RefCell<Vec<u32>>>) {
        let drops = Rc::new(RefCell::new(Vec::new()));
        let spec = TokenSamplingSpec {
            vocab_size: 4,
            max_sequence_len: 24,
        };
        let slots: [Box<dyn TokenSampler>; 2] = [
            Box::new(Fake {
                id: 1,
                spec,
                drops: drops.clone(),
            }),
            Box::new(Fake {
                id: 2,
                spec,
                drops: drops.clone(),
            }),
        ];
        (
            SamplingResources::from_prepared(slots, spec).unwrap(),
            drops,
        )
    }
    #[test]
    fn leases_bound_resources_and_require_new_request_history() {
        let (resources, drops) = resources();
        let spec = TokenSamplingSpec {
            vocab_size: 4,
            max_sequence_len: 2,
        };
        let logits = Tensor::from_f32(vec![1, 4], &[0.; 4]).unwrap();
        let row = || NextTokenLogits::last(&logits, 4).unwrap();
        let mut first = resources.lease(spec).unwrap();
        let mut second = resources.lease(spec).unwrap();
        assert_eq!(first.spec(), spec);
        assert!(resources.lease(spec).is_err());
        assert!(first.sample(row()).is_err());
        let params = TokenSamplingParams::greedy();
        let init = || TokenSamplingInit {
            prompt_token_ids: &[0],
            params: &params,
            rng: RngKey::default(),
        };
        first.begin(init()).unwrap();
        second.begin(init()).unwrap();
        assert_eq!(first.sample(row()).unwrap().token_id, 1);
        assert_eq!(second.sample(row()).unwrap().token_id, 2);
        assert!(first.sample(row()).is_err());
        assert!(first
            .begin(TokenSamplingInit {
                prompt_token_ids: &[0, 1, 2],
                params: &params,
                rng: RngKey::default()
            })
            .is_err());
        assert!(first.sample(row()).is_err());
        first.begin(init()).unwrap();
        assert_eq!(first.sample(row()).unwrap().token_id, 1);
        drop(first);
        let mut next = resources.lease(spec).unwrap();
        assert!(next.sample(row()).is_err());
        next.begin(init()).unwrap();
        assert_eq!(next.sample(row()).unwrap().token_id, 1);
        assert!(drops.borrow().is_empty());
        drop(second);
        drop(next);
        drop(resources);
        assert_eq!(*drops.borrow(), vec![1, 2]);
    }
    #[test]
    fn leases_retain_owner_and_reject_unprepared_specs() {
        let (resources, drops) = resources();
        for spec in [
            TokenSamplingSpec {
                vocab_size: 5,
                max_sequence_len: 1,
            },
            TokenSamplingSpec {
                vocab_size: 4,
                max_sequence_len: 25,
            },
            TokenSamplingSpec {
                vocab_size: 4,
                max_sequence_len: 0,
            },
        ] {
            assert!(resources.lease(spec).is_err());
        }
        let spec = TokenSamplingSpec {
            vocab_size: 4,
            max_sequence_len: 1,
        };
        let mut lease = resources.lease(spec).unwrap();
        drop(resources);
        assert!(drops.borrow().is_empty());
        let params = TokenSamplingParams::greedy();
        lease
            .begin(TokenSamplingInit {
                prompt_token_ids: &[],
                params: &params,
                rng: RngKey::new(4, 2, 0),
            })
            .unwrap();
        let logits = Tensor::from_f32(vec![1, 4], &[0.; 4]).unwrap();
        assert_eq!(
            lease
                .sample(NextTokenLogits::last(&logits, 4).unwrap())
                .unwrap()
                .token_id,
            1
        );
        drop(lease);
        assert_eq!(*drops.borrow(), vec![1, 2]);
    }
}

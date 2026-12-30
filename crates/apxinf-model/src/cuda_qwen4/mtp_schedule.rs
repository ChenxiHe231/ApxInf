//! Token-only control at the application sampling boundary. Model computation
//! and state copies stay on the device; this ledger decides what may publish.
use apxinf_core::{Error, Result};

pub(super) fn round_depth(configured: usize, remaining: usize) -> usize {
    if configured == 0 || remaining < 2 {
        0
    } else if configured == 3 && remaining >= 4 {
        3
    } else {
        1
    }
}

pub(super) struct Verification<'a> {
    proposals: &'a [u32],
    budget: usize,
    eos: &'a [u32],
    pub emitted: usize,
    pub matches: usize,
    pub correction: bool,
    pub bonus: bool,
    done: bool,
}
impl<'a> Verification<'a> {
    pub fn new(proposals: &'a [u32], budget: usize, eos: &'a [u32]) -> Result<Self> {
        if !matches!(proposals.len(), 1 | 3) || budget == 0 {
            return Err(Error::Contract("invalid Qwen4 verification width/budget"));
        }
        Ok(Self {
            proposals,
            budget,
            eos,
            emitted: 0,
            matches: 0,
            correction: false,
            bonus: false,
            done: false,
        })
    }

    /// Observe exactly one reached target-sampler result. Never sample a later
    /// verifier row after this returns false: that would corrupt sampler history.
    pub fn observe(&mut self, token: u32) -> Result<bool> {
        if self.done {
            return Err(Error::Contract("Qwen4 verify round already ended"));
        }
        let row = self.emitted;
        if row == self.proposals.len() {
            self.bonus = true;
        } else if token == self.proposals[row] {
            self.matches += 1;
        } else {
            self.correction = true;
        }
        self.emitted += 1;
        self.done = self.correction
            || self.bonus
            || self.emitted == self.budget
            || self.eos.contains(&token);
        Ok(!self.done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_acceptance_prefix_publishes_only_reached_rows() {
        for width in [1, 3] {
            let proposals = [11, 12, 13];
            for accepted in 0..=width {
                for budget in 1..=width + 2 {
                    for stop in 0..=width + 1 {
                        let eos = if stop == 0 {
                            vec![]
                        } else {
                            vec![10 + stop as u32]
                        };
                        let mut ledger =
                            Verification::new(&proposals[..width], budget, &eos).unwrap();
                        let mut observed = Vec::new();
                        for row in 0..=width {
                            let token = if row < accepted { proposals[row] } else { 99 };
                            observed.push(token);
                            if !ledger.observe(token).unwrap() {
                                break;
                            }
                        }
                        let mut expected = proposals[..accepted].to_vec();
                        expected.push(99);
                        expected.truncate(budget);
                        if let Some(i) = expected.iter().position(|t| eos.contains(t)) {
                            expected.truncate(i + 1);
                        }
                        assert_eq!(observed, expected);
                        assert_eq!(ledger.emitted, observed.len());
                        assert_eq!(
                            ledger.matches,
                            observed.iter().take_while(|&&t| t != 99).count()
                        );
                        // Committing m rows consumes the old root and all but
                        // the last emitted token, exactly like scalar generation.
                        let old_position = 17;
                        assert_eq!(old_position + ledger.emitted, 17 + observed.len());
                        assert!(ledger.observe(99).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn bonus_eos_and_short_budget_do_not_consume_a_future_token() {
        let mut ledger = Verification::new(&[11, 12, 13], 4, &[42]).unwrap();
        for token in [11, 12, 13] {
            assert!(ledger.observe(token).unwrap());
        }
        assert!(!ledger.observe(42).unwrap());
        assert_eq!((ledger.matches, ledger.emitted, ledger.bonus), (3, 4, true));
        for remaining in 0..8 {
            assert_eq!(
                round_depth(3, remaining),
                if remaining < 2 {
                    0
                } else if remaining < 4 {
                    1
                } else {
                    3
                }
            );
            assert_eq!(round_depth(1, remaining), usize::from(remaining >= 2));
            assert_eq!(round_depth(0, remaining), 0);
        }
        assert!(Verification::new(&[], 1, &[]).is_err());
        assert!(Verification::new(&[1, 2], 3, &[]).is_err());
        assert!(Verification::new(&[1], 0, &[]).is_err());
    }
}

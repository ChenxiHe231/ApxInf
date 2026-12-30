//! One caller-permitted input prefix. Chronological QSA storage is retained in
//! place; this key is valid only until a write before its saved boundary.
use apxinf_core::{Error, Result};

#[derive(Default)]
pub(super) struct PrefixKey {
    tokens: Vec<u32>,
    draft: bool,
    valid: bool,
}
impl PrefixKey {
    pub fn valid_length(&self) -> Option<usize> {
        self.valid.then_some(self.tokens.len())
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    pub fn before_write(&mut self, position: usize) {
        if position < self.tokens.len() {
            self.invalidate();
        }
    }

    pub fn publish(&mut self, tokens: &[u32], draft: bool) -> Result<()> {
        if tokens.is_empty() || tokens.len() > 33792 || tokens.iter().any(|&id| id >= 248320) {
            return Err(Error::Contract("invalid Qwen4 reusable input prefix"));
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.draft = draft;
        self.valid = true;
        Ok(())
    }

    pub fn reusable(&self, tokens: &[u32], allowed: usize, draft: bool) -> usize {
        let count = self.tokens.len();
        if self.valid
            && self.draft == draft
            && count <= allowed
            && count <= tokens.len()
            && self.tokens == tokens[..count]
        {
            count
        } else {
            0
        }
    }
}

pub(super) struct PrefillSpan {
    pub rows: usize,
    pub teacher_pairs: usize,
    pub save_prefix: bool,
}

pub(super) fn prefill_rows(remaining: usize, limit: usize, exact: bool) -> usize {
    let rows = remaining.min(limit);
    if exact {
        rows
    } else {
        1 << rows.ilog2()
    }
}

/// Split at the caller's boundary. Its final hidden row stays held back so a
/// future request can pair it with its own first suffix token.
pub(super) fn next_prefill_span(
    offset: usize,
    total: usize,
    boundary: usize,
    limit: usize,
    exact: bool,
) -> Result<PrefillSpan> {
    if offset >= total || boundary > total || !limit.is_power_of_two() || limit > 128 {
        return Err(Error::Contract("invalid Qwen4 prefill span"));
    }
    let remaining = if offset < boundary {
        boundary - offset
    } else {
        total - offset
    };
    let rows = prefill_rows(remaining, limit, exact);
    let save_prefix = boundary != 0 && offset + rows == boundary;
    let teacher_pairs = if save_prefix || offset + rows == total {
        rows - 1
    } else {
        rows
    };
    Ok(PrefillSpan {
        rows,
        teacher_pairs,
        save_prefix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permissions_identity_mode_and_prefix_lineage_are_required() {
        let mut key = PrefixKey::default();
        assert_eq!(key.valid_length(), None);
        assert_eq!(key.reusable(&[3, 4, 5], 3, false), 0);
        key.publish(&[3, 4, 5], false).unwrap();
        assert_eq!(key.valid_length(), Some(3));
        for tokens in [&[3, 4, 5][..], &[3, 4, 5, 6][..]] {
            assert_eq!(key.reusable(tokens, 3, false), 3);
            assert_eq!(key.reusable(tokens, 2, false), 0);
            assert_eq!(key.reusable(tokens, 3, true), 0);
        }
        assert_eq!(key.reusable(&[3, 4, 6], 3, false), 0);
        assert_eq!(key.reusable(&[3, 4], 3, false), 0);
        key.before_write(3);
        key.before_write(17);
        assert_eq!(key.reusable(&[3, 4, 5, 6], 4, false), 3);
        key.before_write(2);
        assert_eq!(key.valid_length(), None);
        assert_eq!(key.reusable(&[3, 4, 5, 6], 4, false), 0);
        key.publish(&[3, 4, 5, 6], true).unwrap();
        assert_eq!(key.reusable(&[3, 4, 5, 6], 4, true), 4);
        key.invalidate();
        assert_eq!(key.reusable(&[3, 4, 5, 6], 4, true), 0);
    }

    #[test]
    fn invalid_keys_cannot_publish_and_one_entry_remains_bounded() {
        let mut key = PrefixKey::default();
        assert!(key.publish(&[], false).is_err());
        assert!(key.publish(&[248320], false).is_err());
        assert!(key.publish(&vec![1; 33793], false).is_err());
        for size in [32768, 1, 8192, 4, 32768] {
            key.publish(&vec![7; size], true).unwrap();
            assert_eq!(key.tokens.len(), size);
            assert!(key.tokens.capacity() <= 65536);
        }
    }

    #[test]
    fn cold_and_restored_prefill_keep_every_shifted_pair_once() {
        for total in [1usize, 3, 4, 5, 127, 128, 129, 2052, 32768] {
            for boundary in [0, 1, 3, 127, total].into_iter().filter(|&p| p <= total) {
                for start in [0, 1, 3, 127, total].into_iter().filter(|&p| p <= boundary) {
                    for (limit, exact) in [1, 2, 4, 8, 16, 32, 64, 128]
                        .into_iter()
                        .flat_map(|limit| [(limit, false), (limit, true)])
                    {
                        let mut offset = start;
                        let mut draft = start.saturating_sub(1);
                        let mut pairs: Vec<(usize, usize)> =
                            (0..draft).map(|i| (i, i + 1)).collect();
                        while offset < total {
                            // Restored prefix and a freshly saved boundary both
                            // leave the same held-back true target-hidden pair.
                            if offset != 0 && draft + 1 == offset {
                                pairs.push((offset - 1, offset));
                                draft += 1;
                            }
                            assert_eq!(draft, offset);
                            let span = next_prefill_span(offset, total, boundary, limit, exact).unwrap();
                            for i in 0..span.teacher_pairs {
                                pairs.push((offset + i, offset + i + 1));
                                draft += 1;
                            }
                            offset += span.rows;
                            if span.save_prefix {
                                assert_eq!(offset, boundary);
                                assert_eq!(draft, boundary - 1);
                            }
                        }
                        assert_eq!(offset, total);
                        assert_eq!(draft, total - 1);
                        assert_eq!(
                            pairs,
                            (0..total - 1).map(|i| (i, i + 1)).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
        assert!(next_prefill_span(1, 1, 0, 128, false).is_err());
        assert!(next_prefill_span(0, 1, 2, 128, false).is_err());
        assert!(next_prefill_span(0, 1, 0, 3, false).is_err());
        assert!(next_prefill_span(0, 1, 0, 0, false).is_err());
    }

    #[test]
    fn exact_eager_preserves_short_chunk_and_prefix_boundary_widths() {
        assert_eq!(next_prefill_span(0, 29, 0, 128, true).unwrap().rows, 29);
        assert_eq!(next_prefill_span(0, 29, 0, 128, false).unwrap().rows, 16);
        assert_eq!(next_prefill_span(0, 129, 0, 128, true).unwrap().rows, 128);
        let prefix = next_prefill_span(128, 150, 133, 128, true).unwrap();
        assert_eq!((prefix.rows, prefix.teacher_pairs, prefix.save_prefix), (5, 4, true));
        let suffix = next_prefill_span(133, 150, 133, 128, true).unwrap();
        assert_eq!((suffix.rows, suffix.teacher_pairs, suffix.save_prefix), (17, 16, false));
    }
}

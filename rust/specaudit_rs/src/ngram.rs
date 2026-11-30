//! Prompt-lookup index: the Rust twin of `specaudit.ngram.NgramIndex`.
//!
//! The rule is defined once, in Python, by `specaudit.ngram.lookup`; this file must
//! propose exactly what it returns (tests/test_native_parity.py checks after every
//! append). For each n in n_min..=n_max the index maps an n-gram to the latest position
//! where it started AND was followed by at least one token. One appended token completes
//! at most one such n-gram per n, so the work per token does not grow with the context.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// FxHash (rustc's hasher): a multiply-rotate hash, much cheaper than the default SipHash
/// for short integer keys. Hash quality only affects speed, never results: every hit
/// is confirmed by comparing the full n-gram.
#[derive(Default)]
struct FxHasher {
    hash: u64,
}

const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(buf));
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(SEED);
    }
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.hash
    }
}

type Starts = HashMap<Vec<i64>, usize, BuildHasherDefault<FxHasher>>;

#[pyclass(module = "specaudit_rs")]
pub struct NgramIndex {
    seq: Vec<i64>,
    n_min: usize,
    /// starts[j] holds the n-grams of length n_min + j.
    starts: Vec<Starts>,
}

impl NgramIndex {
    fn push(&mut self, t: i64) {
        let i = self.seq.len(); // t lands at i, so n-grams ending at i-1 now have a
        self.seq.push(t); //       token after them
        for (j, starts) in self.starts.iter_mut().enumerate() {
            let n = self.n_min + j;
            if n > i {
                break; // longer n-grams cannot start at or after 0 yet
            }
            let s = i - n;
            let gram = &self.seq[s..i];
            match starts.get_mut(gram) {
                Some(pos) => *pos = s, // a later occurrence replaces the earlier one
                None => {
                    starts.insert(gram.to_vec(), s);
                }
            }
        }
    }
}

#[pymethods]
impl NgramIndex {
    #[new]
    #[pyo3(signature = (tokens=Vec::new(), n_max=4, n_min=2))]
    fn new(tokens: Vec<i64>, n_max: usize, n_min: usize) -> PyResult<Self> {
        if n_min < 1 {
            return Err(PyValueError::new_err("n_min must be at least 1"));
        }
        let levels = if n_max >= n_min { n_max - n_min + 1 } else { 0 };
        let mut index = NgramIndex {
            seq: Vec::with_capacity(tokens.len() + 1024),
            n_min,
            starts: (0..levels).map(|_| Starts::default()).collect(),
        };
        for t in tokens {
            index.push(t);
        }
        Ok(index)
    }

    /// Append tokens to the context.
    fn extend(&mut self, tokens: Vec<i64>) {
        for t in tokens {
            self.push(t);
        }
    }

    /// Up to `k` tokens that followed the most recent earlier occurrence of the longest
    /// suffix of length n_max..n_min; empty if there is none. Same as `lookup(seq, k)`.
    #[pyo3(signature = (k=8))]
    fn propose(&self, k: usize) -> Vec<i64> {
        let size = self.seq.len();
        if size == 0 {
            return Vec::new();
        }
        let top = (self.n_min + self.starts.len()).saturating_sub(1).min(size - 1);
        let mut n = top;
        while n >= self.n_min {
            let suffix = &self.seq[size - n..];
            if let Some(&s) = self.starts[n - self.n_min].get(suffix) {
                let from = s + n;
                let to = from.saturating_add(k).min(size); // k may be up to usize::MAX
                return self.seq[from..to].to_vec();
            }
            n -= 1;
        }
        Vec::new()
    }

    fn __len__(&self) -> usize {
        self.seq.len()
    }
}

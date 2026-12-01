//! Byte-level BPE pre-tokenizer, a faithful port of `tokenization/bpe_tokenizer.py`.
//!
//! The reference uses Python's `regex` module with the GPT-2 split pattern and a
//! rank-ordered merge loop on raw byte tuples.  The Rust `regex` crate has no
//! look-ahead, so `\s+(?!\S)` is emulated by back-tracking one whitespace
//! character when a greedy whitespace run is followed by a non-space.

// Several fields are parsed from the YAML config / pickle for validation and
// documentation purposes even when the inference path does not read them.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use regex::Regex;

use crate::pickle::Value;
use crate::pt::read_pickle_file;

pub struct BpeTokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    bytes_to_id: HashMap<Vec<u8>, u32>,
    merges: HashMap<(Vec<u8>, Vec<u8>), u32>,
    /// Alternatives of the GPT-2 pattern, tried in order.
    pattern: Vec<Regex>,
    /// Special tokens sorted by descending length (like the reference).
    specials: Vec<String>,
    special_re: Option<Regex>,
    pub eos_id: u32,
    pub pad_id: u32,
    pub vocab_size: usize,
}

impl BpeTokenizer {
    pub fn load(
        vocab_path: &Path,
        merges_path: &Path,
        special_tokens: &HashMap<String, String>,
    ) -> Result<Self> {
        let vocab_value = read_pickle_file(vocab_path)?;
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::new();
        match &vocab_value {
            Value::Dict(items) => {
                for (k, v) in items {
                    let id = k.as_i64().context("vocab key must be an int")? as usize;
                    let bytes = match v {
                        Value::Bytes(b) => b.clone(),
                        Value::Str(s) => s.clone().into_bytes(),
                        other => bail!("unexpected vocab value {other:?}"),
                    };
                    if id_to_bytes.len() <= id {
                        id_to_bytes.resize(id + 1, Vec::new());
                    }
                    id_to_bytes[id] = bytes;
                }
            }
            other => bail!("vocab pickle is {other:?}, expected a dict"),
        }
        let mut bytes_to_id = HashMap::new();
        for (id, bytes) in id_to_bytes.iter().enumerate() {
            bytes_to_id.insert(bytes.clone(), id as u32);
        }

        let merges_value = read_pickle_file(merges_path)?;
        let mut merges = HashMap::new();
        let items = merges_value
            .as_slice()
            .context("merges pickle must be a list")?;
        for (rank, item) in items.iter().enumerate() {
            let pair = item.as_slice().context("merge must be a pair")?;
            if pair.len() != 2 {
                bail!("merge {rank} has {} elements", pair.len());
            }
            let a = match &pair[0] {
                Value::Bytes(b) => b.clone(),
                other => bail!("merge element {other:?}"),
            };
            let b = match &pair[1] {
                Value::Bytes(b) => b.clone(),
                other => bail!("merge element {other:?}"),
            };
            merges.insert((a, b), rank as u32);
        }

        // Special tokens: the reference enumerates the config values in order.
        let mut specials: Vec<String> = special_tokens.values().cloned().collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let special_re = if specials.is_empty() {
            None
        } else {
            let alternation: Vec<String> = specials.iter().map(|s| regex::escape(s)).collect();
            Some(Regex::new(&format!("({})", alternation.join("|")))?)
        };

        let lookup = |token: &str| -> Option<u32> { bytes_to_id.get(token.as_bytes()).copied() };
        let eos_id = special_tokens
            .get("eos_token")
            .and_then(|t| lookup(t))
            .unwrap_or(0);
        let pad_id = special_tokens
            .get("pad_token")
            .and_then(|t| lookup(t))
            .unwrap_or(1);

        let pattern = [
            r"^'(?:[sdmt]|ll|ve|re)",
            r"^ ?\p{L}+",
            r"^ ?\p{N}+",
            r"^ ?[^\s\p{L}\p{N}]+",
            // `\s+(?!\S)`, emulated in `pre_tokenize`, then the plain fallback
            r"^\s+",
            r"^\s+",
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect::<Vec<_>>();

        Ok(Self {
            vocab_size: id_to_bytes.len(),
            id_to_bytes,
            bytes_to_id,
            merges,
            pattern,
            specials,
            special_re,
            eos_id,
            pad_id,
        })
    }

    pub fn special_ids(&self) -> Vec<u32> {
        self.specials
            .iter()
            .filter_map(|s| self.bytes_to_id.get(s.as_bytes()).copied())
            .collect()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let chunks = self.split_specials(text);
        for (chunk, is_special) in chunks {
            if is_special {
                if let Some(id) = self.bytes_to_id.get(chunk.as_bytes()) {
                    ids.push(*id);
                }
                continue;
            }
            for word in self.pre_tokenize(&chunk) {
                ids.extend(self.bpe(&word));
            }
        }
        ids
    }

    fn split_specials<'a>(&self, text: &'a str) -> Vec<(String, bool)> {
        let re = match &self.special_re {
            None => return vec![(text.to_string(), false)],
            Some(re) => re,
        };
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            match re.find_at(text, pos) {
                Some(m) => {
                    if m.start() > pos {
                        out.push((text[pos..m.start()].to_string(), false));
                    }
                    out.push((m.as_str().to_string(), true));
                    pos = m.end();
                }
                None => {
                    out.push((text[pos..].to_string(), false));
                    pos = text.len();
                }
            }
        }
        out.into_iter().filter(|(s, _)| !s.is_empty()).collect()
    }

    fn pre_tokenize(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<usize> = None;
            for (idx, re) in self.pattern.iter().enumerate() {
                let m = match re.find(rest) {
                    Some(m) if m.start() == 0 => m,
                    _ => continue,
                };
                let mut end = m.end();
                if idx == 4 {
                    // emulation of `\s+(?!\S)`
                    if let Some(next) = rest[end..].chars().next() {
                        if !next.is_whitespace() {
                            match rest[..end].char_indices().next_back() {
                                Some((prev, _)) if prev > 0 => end = prev,
                                _ => continue,
                            }
                        }
                    }
                }
                matched = Some(end);
                break;
            }
            match matched {
                Some(end) => {
                    out.push(rest[..end].to_string());
                    pos += end;
                }
                None => {
                    pos += rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                }
            }
        }
        out
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        const UNKNOWN: u32 = u32::MAX;
        let mut symbols: Vec<Vec<u8>> = word.bytes().map(|b| vec![b]).collect();
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if best.map_or(true, |(_, brank)| rank < brank) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((pos, _)) = best else { break };
            let left = symbols[pos].clone();
            let right = symbols[pos + 1].clone();
            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
                    let mut bytes = left.clone();
                    bytes.extend_from_slice(&right);
                    merged.push(bytes);
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
        }
        symbols
            .into_iter()
            .map(|s| self.bytes_to_id.get(&s).copied().unwrap_or(UNKNOWN))
            .collect()
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let specials = self.special_ids();
        let mut bytes = Vec::new();
        for id in ids {
            if skip_special_tokens && specials.contains(id) {
                continue;
            }
            if let Some(b) = self.id_to_bytes.get(*id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// `None` when the checkpoints are not present (they are not in the repo:
    /// CI runs without weights, `scripts/fetch-models.sh` downloads them).
    fn tokenizer() -> Option<BpeTokenizer> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let ckpt = root.join("artifacts/tinystories");
        if !ckpt.join("bpe_vocab_8192.pickle").is_file() {
            eprintln!("skipping: artifacts/tinystories/bpe_vocab_8192.pickle not found");
            return None;
        }
        let mut specials = HashMap::new();
        specials.insert("eos_token".to_string(), "<|endoftext|>".to_string());
        specials.insert("pad_token".to_string(), "<|pad|>".to_string());
        Some(
            BpeTokenizer::load(
                &ckpt.join("bpe_vocab_8192.pickle"),
                &ckpt.join("bpe_merges_8192.pickle"),
                &specials,
            )
            .expect("bpe tokenizer"),
        )
    }

    #[test]
    fn ids_match_the_reference() {
        let Some(t) = tokenizer() else { return };
        assert_eq!(t.eos_id, 0);
        assert_eq!(t.pad_id, 1);
        // Values produced by the upstream `BPETokenizer` on the same text.
        assert_eq!(
            t.encode("Once upon a time, there was a little girl named Lily."),
            vec![438, 447, 260, 404, 46, 408, 284, 260, 398, 486, 409, 413, 48]
        );
        assert_eq!(
            t.encode("  Multiple   spaces\tand\nnewlines  "),
            vec![34, 387, 2476, 939, 304, 6100, 2762, 117, 11, 798, 12, 6984, 121, 110, 3847, 6100]
        );
        assert_eq!(t.encode(" "), vec![34]);
        assert_eq!(t.encode(""), Vec::<u32>::new());
        assert_eq!(t.encode("a\tb"), vec![99, 11, 100]);
    }

    #[test]
    fn special_tokens_roundtrip() {
        let Some(t) = tokenizer() else { return };
        let ids = t.encode("Specials: <|endoftext|> and <|pad|> mixed <|pad|>.");
        assert_eq!(
            ids,
            vec![85, 839, 851, 117, 60, 34, 0, 268, 34, 1, 2714, 34, 1, 48]
        );
        assert_eq!(t.decode(&[99, 100], true), "ab");
        let _ = BTreeMap::<u8, u8>::new();
    }
}

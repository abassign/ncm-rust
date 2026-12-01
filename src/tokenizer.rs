//! Pre-tokenizers: the byte-level BPE used by the text checkpoints and the tiny
//! digit tokenizer used by the Sudoku checkpoints (`tokenization/sudoku_tokenizer.py`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

use crate::bpe::BpeTokenizer;
use crate::config::{Checkpoints, PreTokenizerConfig};

pub struct SudokuTokenizer;

impl SudokuTokenizer {
    pub const BLANK: u32 = 0;
    pub const ROW_SEP: u32 = 10;
    pub const BOS: u32 = 11;
    pub const SEQ_LEN: usize = 89;
    pub const PROMPT_LEN: usize = 91;

    fn map_char(c: char) -> Result<u32> {
        Ok(match c {
            '_' | '.' | '0' => Self::BLANK,
            '|' => Self::ROW_SEP,
            'B' => Self::BOS,
            d @ '1'..='9' => d as u32 - '0' as u32,
            other => {
                bail!("invalid character {other:?} in a board (use 1-9, and 0/./_ for empty cells)")
            }
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let replaced = text.replace("<BOS>", "B");
        let mut out = Vec::new();
        for c in replaced.chars().filter(|c| !c.is_whitespace()) {
            out.push(Self::map_char(c)?);
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        const CHARS: [&str; 12] = [
            "_", "1", "2", "3", "4", "5", "6", "7", "8", "9", "|", "<BOS>",
        ];
        ids.iter()
            .filter(|id| !(skip_special_tokens && **id == Self::BOS))
            .map(|id| CHARS.get(*id as usize).copied().unwrap_or("?"))
            .collect()
    }

    /// Normalize 81 cells / 89 board tokens / 91 tokens with the BOS pair into
    /// the 91-token prefix the model expects.
    pub fn normalize(&self, tokens: &[u32]) -> Result<Vec<u32>> {
        let board: Vec<u32> = match tokens.len() {
            81 => {
                let mut out = Vec::with_capacity(Self::SEQ_LEN);
                for row in 0..9 {
                    out.extend_from_slice(&tokens[row * 9..(row + 1) * 9]);
                    if row < 8 {
                        out.push(Self::ROW_SEP);
                    }
                }
                out
            }
            89 => tokens.to_vec(),
            91 => {
                if tokens[0] != Self::BOS || tokens[90] != Self::BOS {
                    bail!("a 91-token board must start and end with <BOS> (11)");
                }
                tokens[1..90].to_vec()
            }
            n => bail!(
                "invalid board: {n} tokens (expected 81 cells, 89 with separators, or 91 with `<BOS>`)"
            ),
        };
        for (i, id) in board.iter().enumerate() {
            let expect_sep = i % 10 == 9 && i < 89;
            if expect_sep && *id != Self::ROW_SEP {
                bail!("missing row separator at position {i} (token {id} instead of 10)");
            }
            if !expect_sep && *id == Self::ROW_SEP {
                bail!("unexpected row separator at position {i}");
            }
            if *id > Self::BOS {
                bail!("token {id} outside the vocabulary at position {i}");
            }
        }
        let mut out = Vec::with_capacity(Self::PROMPT_LEN);
        out.push(Self::BOS);
        out.extend_from_slice(&board);
        out.push(Self::BOS);
        Ok(out)
    }

    pub fn prompt_ids(&self, text: &str) -> Result<Vec<u32>> {
        self.normalize(&self.encode(text)?)
    }

    /// The 81 cells of a board (89-token boards and 91-token prefixes accepted).
    pub fn cells(ids: &[u32]) -> Option<Vec<u32>> {
        let ids = Self::strip_bos(ids);
        match ids.len() {
            81 => Some(ids),
            89 => Some(
                (0..9)
                    .flat_map(|row| (0..9).map(move |col| row * 10 + col))
                    .map(|i| ids[i])
                    .collect(),
            ),
            _ => None,
        }
    }

    fn strip_bos(ids: &[u32]) -> Vec<u32> {
        let mut ids = ids.to_vec();
        while ids.first() == Some(&Self::BOS) {
            ids.remove(0);
        }
        while ids.last() == Some(&Self::BOS) {
            ids.pop();
        }
        ids
    }

    /// Reference `exact()` validity check: rows, columns and boxes are all
    /// permutations of 1..9.
    pub fn valid_board(ids: &[u32]) -> bool {
        let Some(cells) = Self::cells(ids) else {
            return false;
        };
        if cells.iter().any(|c| !(1..=9).contains(c)) {
            return false;
        }
        let full = |v: &[u32]| {
            let mut s = v.to_vec();
            s.sort_unstable();
            s == (1..=9).collect::<Vec<u32>>()
        };
        for i in 0..9 {
            let row: Vec<u32> = (0..9).map(|c| cells[i * 9 + c]).collect();
            let col: Vec<u32> = (0..9).map(|r| cells[r * 9 + i]).collect();
            if !full(&row) || !full(&col) {
                return false;
            }
        }
        for br in [0, 3, 6] {
            for bc in [0, 3, 6] {
                let bx: Vec<u32> = (0..3)
                    .flat_map(|r| (0..3).map(move |c| (br + r) * 9 + bc + c))
                    .map(|i| cells[i])
                    .collect();
                if !full(&bx) {
                    return false;
                }
            }
        }
        true
    }

    /// Pretty 9x9 grid (like the reference `sudoku_board`), keeping malformed
    /// cells visible instead of hiding them.
    pub fn board(ids: &[u32]) -> Option<String> {
        let ids = Self::strip_bos(ids);
        let (cells, malformed) = match ids.len() {
            89 => {
                let mut cells = Vec::with_capacity(81);
                let mut malformed = false;
                for row in 0..9 {
                    for col in 0..9 {
                        cells.push(ids[row * 10 + col]);
                    }
                    if row < 8 && ids[row * 10 + 9] != Self::ROW_SEP {
                        malformed = true;
                    }
                }
                (cells, malformed)
            }
            81 => (ids.clone(), false),
            _ => return None,
        };
        let mut out = String::new();
        out.push_str("┌───────┬───────┬───────┐\n");
        for row in 0..9 {
            out.push('│');
            for block in 0..3 {
                out.push(' ');
                for col in 0..3 {
                    let cell = cells[row * 9 + block * 3 + col];
                    let ch = match cell {
                        0 => '·',
                        1..=9 => (b'0' + cell as u8) as char,
                        _ => '?',
                    };
                    out.push(ch);
                    if col < 2 {
                        out.push(' ');
                    }
                }
                out.push_str(" │");
            }
            out.push('\n');
            if row == 2 || row == 5 {
                out.push_str("├───────┼───────┼───────┤\n");
            }
        }
        out.push_str("└───────┴───────┴───────┘");
        if malformed {
            out.push_str("\n[Invalid row separator]");
        }
        Some(out)
    }
}

pub enum Tokenizer {
    Bpe(BpeTokenizer),
    Sudoku,
}

impl Tokenizer {
    pub fn load(
        pre: &PreTokenizerConfig,
        checkpoint_dir: &Path,
        checkpoints: &Checkpoints,
    ) -> Result<Self> {
        match pre.name.as_str() {
            "bpe" => {
                let vocab_path: PathBuf = match &checkpoints.bpe_vocab {
                    Some(name) => checkpoint_dir.join(name),
                    None => checkpoint_dir.join(&pre.vocab_file_path),
                };
                let merges_path = match &checkpoints.bpe_merges {
                    Some(name) => checkpoint_dir.join(name),
                    None => checkpoint_dir.join(&pre.merges_file_path),
                };
                let specials: HashMap<String, String> = pre
                    .special_tokens
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                Ok(Self::Bpe(BpeTokenizer::load(
                    &vocab_path,
                    &merges_path,
                    &specials,
                )?))
            }
            "sudoku" => Ok(Self::Sudoku),
            other => bail!("pre_tokenizer {other} is not implemented (only `bpe` and `sudoku`)"),
        }
    }

    pub fn is_sudoku(&self) -> bool {
        matches!(self, Self::Sudoku)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Bpe(t) => Ok(t.encode(text)),
            Self::Sudoku => SudokuTokenizer.encode(text),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        match self {
            Self::Bpe(t) => t.decode(ids, skip_special_tokens),
            Self::Sudoku => SudokuTokenizer.decode(ids, skip_special_tokens),
        }
    }

    pub fn eos_id(&self) -> Option<u32> {
        match self {
            Self::Bpe(t) => Some(t.eos_id),
            Self::Sudoku => None,
        }
    }

    pub fn pad_id(&self) -> Option<u32> {
        match self {
            Self::Bpe(t) => Some(t.pad_id),
            Self::Sudoku => None,
        }
    }

    /// Model input ids for a prompt, in the shape the reference builds:
    /// `ids[:prefix_len]` padded with the pad token when the tokenizer has one.
    pub fn prompt_ids(&self, text: &str, prefix_len: usize) -> Result<Vec<u32>> {
        match self {
            Self::Sudoku => {
                if prefix_len != SudokuTokenizer::PROMPT_LEN {
                    bail!(
                        "this Sudoku checkpoint expects a {}-token prefix (prefix_len={prefix_len})",
                        SudokuTokenizer::PROMPT_LEN
                    );
                }
                SudokuTokenizer.prompt_ids(text)
            }
            Self::Bpe(t) => {
                let mut ids = t.encode(text);
                if ids.len() > prefix_len {
                    ids.truncate(prefix_len);
                }
                ids.resize(prefix_len, t.pad_id);
                Ok(ids)
            }
        }
    }

    pub fn board(&self, ids: &[u32]) -> Option<String> {
        match self {
            Self::Sudoku => SudokuTokenizer::board(ids),
            Self::Bpe(_) => None,
        }
    }

    /// Normalize a conditional input given as token ids (Sudoku boards).
    pub fn prompt_from_ids(&self, ids: &[u32]) -> Result<Vec<u32>> {
        match self {
            Self::Sudoku => SudokuTokenizer.normalize(ids),
            Self::Bpe(_) => bail!("token prompts are only supported by the Sudoku tokenizer"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOARD: &str =
        "9216.7.85|76....2..|5.39.27..|.523.....|......6..|8367.....|2...84.36|6.81..4..|.4..9...7";

    #[test]
    fn sudoku_prompt_shapes() {
        // 81 cells, 89 with separators, 91 with the BOS pair: all give the same prefix
        let compact: String = BOARD.chars().filter(|c| *c != '|').collect();
        assert_eq!(compact.len(), 81);
        let a = SudokuTokenizer.prompt_ids(&compact).unwrap();
        let b = SudokuTokenizer.prompt_ids(BOARD).unwrap();
        let c = SudokuTokenizer
            .prompt_ids(&format!("<BOS>{BOARD}<BOS>"))
            .unwrap();
        assert_eq!(a.len(), SudokuTokenizer::PROMPT_LEN);
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a[0], SudokuTokenizer::BOS);
        assert_eq!(a[90], SudokuTokenizer::BOS);
        assert_eq!(a[10], SudokuTokenizer::ROW_SEP);
        assert!(SudokuTokenizer.prompt_ids("12").is_err());
    }

    #[test]
    fn sudoku_board_rendering() {
        let ids: Vec<u32> = SudokuTokenizer
            .encode("9216.7.85|76....2..|5.39.27..|.523.....|......6..|8367.....|2...84.36|6.81..4..|.4..9...7")
            .unwrap();
        assert_eq!(ids.len(), 89);
        let text = SudokuTokenizer::board(&ids).unwrap();
        assert!(text.starts_with('┌'));
        assert!(
            text.lines().count() == 13,
            "9 rows + 3 separators + 1 border"
        );
        assert!(text.contains("│ 9 2 1 │ 6 · 7 │ · 8 5 │"));
        assert_eq!(SudokuTokenizer.decode(&ids, true).len(), 89);
        assert_eq!(SudokuTokenizer.decode(&[11, 5, 0], true), "5_");
    }
}

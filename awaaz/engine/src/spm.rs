//! Minimal pure-Rust SentencePiece encoder (BPE + Unigram, byte fallback,
//! precompiled `nmt_nfkc` normaliser). Reads the original `tokenizer.model`
//! protobuf directly, so no C++ sentencepiece dependency is needed on Android.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;

const SPACE: char = '\u{2581}'; // ▁

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind { Unigram, Bpe }

pub struct SentencePiece {
    kind: Kind,
    pieces: HashMap<String, (u32, f32)>,
    byte_ids: Option<[u32; 256]>,
    unk_id: u32,
    min_score: f32,
    max_piece_chars: usize,
    add_dummy_prefix: bool,
    remove_extra_ws: bool,
    norm: Option<spm_precompiled::Precompiled>,
}

// ------------------------------------------------------------- tiny protobuf reader
struct Pb<'a> { b: &'a [u8], i: usize }
impl<'a> Pb<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64; let mut s = 0;
        loop {
            let byte = *self.b.get(self.i).context("truncated varint")?; self.i += 1;
            v |= ((byte & 0x7f) as u64) << s;
            if byte & 0x80 == 0 { return Ok(v); }
            s += 7;
        }
    }
    /// next (field, wire, payload-slice or varint)
    fn next(&mut self) -> Result<Option<(u32, Field<'a>)>> {
        if self.i >= self.b.len() { return Ok(None); }
        let key = self.varint()?;
        let (f, w) = ((key >> 3) as u32, key & 7);
        let val = match w {
            0 => Field::V(self.varint()?),
            1 => { let s = &self.b[self.i..self.i + 8]; self.i += 8; Field::B(s) }
            2 => { let n = self.varint()? as usize; let s = &self.b[self.i..self.i + n]; self.i += n; Field::B(s) }
            5 => { let s = &self.b[self.i..self.i + 4]; self.i += 4; Field::B(s) }
            _ => bail!("unsupported wire type {w}"),
        };
        Ok(Some((f, val)))
    }
}
enum Field<'a> { V(u64), B(&'a [u8]) }

impl SentencePiece {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut pieces = HashMap::new();
        let mut byte_ids = [u32::MAX; 256];
        let mut has_bytes = false;
        let (mut kind, mut unk_id, mut byte_fallback) = (Kind::Unigram, 0u32, false);
        let (mut add_dummy_prefix, mut remove_extra_ws) = (true, true);
        let mut charsmap: Option<Vec<u8>> = None;
        let mut min_score = f32::MAX;
        let mut max_piece_chars = 1;
        let mut idx = 0u32;
        let mut pb = Pb { b: data, i: 0 };
        while let Some((f, v)) = pb.next()? {
            match (f, v) {
                (1, Field::B(m)) => {
                    // SentencePiece { piece=1, score=2, type=3 }
                    let (mut piece, mut score, mut ty) = (String::new(), 0f32, 1u64);
                    let mut p = Pb { b: m, i: 0 };
                    while let Some((ff, vv)) = p.next()? {
                        match (ff, vv) {
                            (1, Field::B(s)) => piece = String::from_utf8_lossy(s).into_owned(),
                            (2, Field::B(s)) => score = f32::from_le_bytes(s.try_into()?),
                            (3, Field::V(t)) => ty = t,
                            _ => {}
                        }
                    }
                    match ty {
                        1 | 4 => { // NORMAL, USER_DEFINED
                            min_score = min_score.min(score);
                            max_piece_chars = max_piece_chars.max(piece.chars().count());
                            pieces.insert(piece, (idx, score));
                        }
                        6 => { // BYTE  <0xAB>
                            if let Some(h) = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                                if let Ok(b) = u8::from_str_radix(h, 16) { byte_ids[b as usize] = idx; has_bytes = true; }
                            }
                        }
                        _ => {}
                    }
                    idx += 1;
                }
                (2, Field::B(m)) => { // TrainerSpec
                    let mut p = Pb { b: m, i: 0 };
                    while let Some((ff, vv)) = p.next()? {
                        match (ff, vv) {
                            (3, Field::V(t)) => kind = if t == 2 { Kind::Bpe } else { Kind::Unigram },
                            (35, Field::V(t)) => byte_fallback = t != 0,
                            (40, Field::V(t)) => unk_id = t as u32,
                            _ => {}
                        }
                    }
                }
                (3, Field::B(m)) => { // NormalizerSpec
                    let mut p = Pb { b: m, i: 0 };
                    while let Some((ff, vv)) = p.next()? {
                        match (ff, vv) {
                            (2, Field::B(s)) if !s.is_empty() => charsmap = Some(s.to_vec()),
                            (3, Field::V(t)) => add_dummy_prefix = t != 0,
                            (4, Field::V(t)) => remove_extra_ws = t != 0,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        let norm = match charsmap {
            Some(c) => Some(spm_precompiled::Precompiled::from(&c).map_err(|e| anyhow::anyhow!("charsmap: {e:?}"))?),
            None => None,
        };
        Ok(Self {
            kind, pieces, unk_id, min_score, max_piece_chars, add_dummy_prefix, remove_extra_ws, norm,
            byte_ids: (byte_fallback && has_bytes).then_some(byte_ids),
        })
    }

    fn normalize(&self, text: &str) -> String {
        let mut s: String = match &self.norm {
            Some(n) => {
                // apply the precompiled map grapheme by grapheme (same as HF tokenizers)
                use unicode_segmentation::UnicodeSegmentation;
                let mut out = String::with_capacity(text.len());
                for g in text.graphemes(true) {
                    if g.len() < 6 {
                        if let Some(r) = n.transform(g) { out.push_str(&r); continue; }
                    }
                    for (i, c) in g.char_indices() {
                        let part = &g[i..i + c.len_utf8()];
                        match n.transform(part) { Some(r) => out.push_str(&r), None => out.push_str(part) }
                    }
                }
                out
            }
            None => text.to_string(),
        };
        if self.remove_extra_ws {
            s = s.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
        }
        let mut out = String::with_capacity(s.len() + 3);
        if self.add_dummy_prefix && !s.is_empty() { out.push(SPACE); }
        for c in s.chars() { out.push(if c == ' ' { SPACE } else { c }); }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<i64> {
        let n = self.normalize(text);
        if n.is_empty() { return vec![]; }
        let pieces = match self.kind { Kind::Bpe => self.bpe(&n), Kind::Unigram => self.unigram(&n) };
        let mut ids = Vec::with_capacity(pieces.len());
        for p in pieces {
            if let Some(&(id, _)) = self.pieces.get(&p) { ids.push(id as i64); continue; }
            match &self.byte_ids {
                Some(b) => for byte in p.bytes() { ids.push(b[byte as usize] as i64) },
                None => {
                    // merge consecutive unknowns into one <unk>, like sentencepiece
                    if ids.last() != Some(&(self.unk_id as i64)) { ids.push(self.unk_id as i64) }
                }
            }
        }
        ids
    }

    /// SentencePiece BPE: repeatedly merge the adjacent pair whose merged piece has the best score.
    fn bpe(&self, s: &str) -> Vec<String> {
        let mut sym: Vec<String> = s.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                let m = format!("{}{}", sym[i], sym[i + 1]);
                if let Some(&(_, sc)) = self.pieces.get(&m) {
                    if best.map_or(true, |(_, b)| sc > b) { best = Some((i, sc)); }
                }
            }
            match best {
                Some((i, _)) => { let r = sym.remove(i + 1); sym[i].push_str(&r); }
                None => break,
            }
        }
        sym
    }

    /// SentencePiece Unigram: Viterbi over all vocabulary pieces.
    fn unigram(&self, s: &str) -> Vec<String> {
        let chars: Vec<(usize, char)> = s.char_indices().collect();
        let n = chars.len();
        let off = |k: usize| if k == n { s.len() } else { chars[k].0 };
        let unk_score = self.min_score - 10.0;
        let mut best = vec![f32::NEG_INFINITY; n + 1];
        let mut back = vec![(0usize, false); n + 1];
        best[0] = 0.0;
        for i in 0..n {
            if best[i] == f32::NEG_INFINITY { continue; }
            let mut matched_single = false;
            for len in 1..=self.max_piece_chars.min(n - i) {
                let p = &s[off(i)..off(i + len)];
                if let Some(&(_, sc)) = self.pieces.get(p) {
                    if len == 1 { matched_single = true; }
                    let v = best[i] + sc;
                    if v > best[i + len] { best[i + len] = v; back[i + len] = (i, false); }
                }
            }
            if !matched_single {
                let v = best[i] + unk_score;
                if v > best[i + 1] { best[i + 1] = v; back[i + 1] = (i, true); }
            }
        }
        let mut out = Vec::new();
        let mut k = n;
        let mut pending_unk = String::new();
        while k > 0 {
            let (j, unk) = back[k];
            let p = s[off(j)..off(k)].to_string();
            if unk && self.byte_ids.is_none() { pending_unk.insert_str(0, &p); }
            else {
                if !pending_unk.is_empty() { out.push(std::mem::take(&mut pending_unk)); }
                out.push(p);
            }
            k = j;
        }
        if !pending_unk.is_empty() { out.push(pending_unk); }
        out.reverse();
        out
    }
}

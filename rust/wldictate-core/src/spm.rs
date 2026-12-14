//! SentencePiece unigram encoding (`SentencePieceProcessor.encode(text,
//! out_type=str)`) for the keyword spotter's `bpe.model`, without the
//! sentencepiece library.
//!
//! Scope: unigram models, and input that `nmt_nfkc` leaves unchanged
//! (the hands-free phrases are `[A-Z ]` only). The Viterbi search follows
//! `unigram::Model::Encode` exactly, including its float32 score
//! arithmetic (summation order decides exact ties) and tie-breaking, so pieces match the C++ library.

use std::collections::HashMap;

const NORMAL: u64 = 1;
const UNKNOWN: u64 = 2;
const USER_DEFINED: u64 = 4;
const UNUSED: u64 = 5;
const UNIGRAM: u64 = 1;
/// `kUnkPenalty` in unigram_model.cc.
const UNK_PENALTY: f32 = 10.0;
const SPACE: char = '\u{2581}';

#[derive(Debug, Clone)]
struct Piece {
    score: f32,
    kind: u64,
}

/// A parsed `ModelProto` (only what encoding needs).
#[derive(Debug, Clone)]
pub struct Model {
    pieces: HashMap<String, (usize, Piece)>,
    max_len: usize,
    min_score: f32,
    max_score: f32,
    unk_id: usize,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
}

// ── protobuf wire format ─────────────────────────────────────────────────────

fn varint(b: &[u8], i: &mut usize) -> Result<u64, String> {
    let (mut r, mut shift) = (0u64, 0);
    loop {
        let c = *b.get(*i).ok_or("truncated varint")?;
        *i += 1;
        r |= u64::from(c & 0x7f) << shift;
        if c < 0x80 {
            return Ok(r);
        }
        shift += 7;
        if shift > 63 {
            return Err("bad varint".into());
        }
    }
}

enum Value<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

fn fields(b: &[u8]) -> Result<Vec<(u64, Value<'_>)>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let key = varint(b, &mut i)?;
        let v = match key & 7 {
            0 => Value::Int(varint(b, &mut i)?),
            1 => {
                i += 8;
                Value::Int(0)
            }
            2 => {
                let n = varint(b, &mut i)? as usize;
                let s = b.get(i..i + n).ok_or("truncated field")?;
                i += n;
                Value::Bytes(s)
            }
            5 => {
                let s = b.get(i..i + 4).ok_or("truncated fixed32")?;
                i += 4;
                Value::Fixed32(s.try_into().map_err(|_| "fixed32")?)
            }
            w => return Err(format!("unsupported wire type {w}")),
        };
        out.push((key >> 3, v));
    }
    Ok(out)
}

fn int_field(fs: &[(u64, Value<'_>)], num: u64) -> Option<u64> {
    fs.iter().rev().find_map(|(n, v)| match v {
        Value::Int(x) if *n == num => Some(*x),
        _ => None,
    })
}

fn parse_piece(b: &[u8]) -> Result<(String, Piece), String> {
    let mut text = String::new();
    let mut piece = Piece {
        score: 0.0,
        kind: NORMAL,
    };
    for (n, v) in fields(b)? {
        match (n, v) {
            (1, Value::Bytes(s)) => {
                text = String::from_utf8(s.to_vec()).map_err(|e| e.to_string())?
            }
            (2, Value::Fixed32(s)) => piece.score = f32::from_le_bytes(s),
            (3, Value::Int(k)) => piece.kind = k,
            _ => {}
        }
    }
    Ok((text, piece))
}

impl Model {
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        let top = fields(data)?;
        let mut pieces = HashMap::new();
        let (mut trainer, mut normalizer) = (Vec::new(), Vec::new());
        for (n, v) in &top {
            match (n, v) {
                (1, Value::Bytes(b)) => {
                    let (text, p) = parse_piece(b)?;
                    let id = pieces.len();
                    pieces.insert(text, (id, p));
                }
                (2, Value::Bytes(b)) => trainer = fields(b)?,
                (3, Value::Bytes(b)) => normalizer = fields(b)?,
                _ => {}
            }
        }
        if int_field(&trainer, 3).unwrap_or(UNIGRAM) != UNIGRAM {
            return Err("only unigram sentencepiece models are supported".into());
        }
        Self::build(pieces, &trainer, &normalizer)
    }

    fn build(
        pieces: HashMap<String, (usize, Piece)>,
        trainer: &[(u64, Value<'_>)],
        normalizer: &[(u64, Value<'_>)],
    ) -> Result<Self, String> {
        let normal = pieces.values().filter(|(_, p)| p.kind == NORMAL);
        let min_score = normal
            .clone()
            .map(|(_, p)| p.score)
            .fold(f32::MAX, f32::min);
        // FLT_MAX / FLT_MIN as in unigram_model.cc (FLT_MIN is the smallest
        // positive float, so max_score is never below it).
        let max_score = normal
            .map(|(_, p)| p.score)
            .fold(f32::MIN_POSITIVE, f32::max);
        let unk_id = pieces
            .values()
            .find(|(_, p)| p.kind == UNKNOWN)
            .map(|(i, _)| *i)
            .or_else(|| int_field(trainer, 40).map(|x| x as usize))
            .ok_or("model has no unknown piece")?;
        Ok(Self {
            max_len: pieces.keys().map(|k| k.chars().count()).max().unwrap_or(1),
            pieces,
            min_score,
            max_score,
            unk_id,
            add_dummy_prefix: int_field(normalizer, 3).is_none_or(|v| v != 0),
            remove_extra_whitespaces: int_field(normalizer, 4).is_none_or(|v| v != 0),
        })
    }

    /// Whitespace handling of the normalizer (text is otherwise unchanged).
    fn normalize(&self, text: &str) -> Vec<char> {
        let words: Vec<&str> = if self.remove_extra_whitespaces {
            text.split(' ').filter(|w| !w.is_empty()).collect()
        } else {
            vec![text]
        };
        let mut s = String::new();
        if self.add_dummy_prefix && !words.is_empty() {
            s.push(SPACE);
        }
        s.push_str(&words.join(" "));
        s.chars()
            .map(|c| if c == ' ' { SPACE } else { c })
            .collect()
    }

    /// Pieces of `text` (`out_type=str`).
    pub fn encode(&self, text: &str) -> Vec<String> {
        let chars = self.normalize(text);
        let ends = self.viterbi(&chars);
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut pos = chars.len();
        while pos > 0 {
            let (start, id) = ends[pos].expect("every position is reachable");
            let surface: String = chars[start..pos].iter().collect();
            out.push((surface, id == self.unk_id));
            pos = start;
        }
        out.reverse();
        merge_unknowns(out)
    }

    /// best[end] = (start, piece id); scores in f32 as in the C++ (strict
    /// `>` so the earliest start wins ties).
    fn viterbi(&self, chars: &[char]) -> Vec<Option<(usize, usize)>> {
        let n = chars.len();
        let mut best: Vec<Option<(usize, usize)>> = vec![None; n + 1];
        let mut score = vec![0f32; n + 1];
        let unk_score = self.min_score - UNK_PENALTY;
        for start in 0..n {
            if start > 0 && best[start].is_none() {
                continue;
            }
            let till_here = score[start];
            let mut has_single = false;
            for end in start + 1..=n.min(start + self.max_len) {
                let key: String = chars[start..end].iter().collect();
                let Some((id, p)) = self.pieces.get(&key) else {
                    continue;
                };
                if p.kind == UNUSED || p.kind == UNKNOWN || p.kind == 3 {
                    continue;
                }
                let s = if p.kind == USER_DEFINED {
                    (end - start) as f32 * self.max_score - 0.1
                } else {
                    p.score
                };
                relax(&mut best, &mut score, end, start, *id, s + till_here);
                has_single |= end - start == 1;
            }
            if !has_single {
                let cand = unk_score + till_here;
                relax(&mut best, &mut score, start + 1, start, self.unk_id, cand);
            }
        }
        best
    }
}

fn relax(
    best: &mut [Option<(usize, usize)>],
    score: &mut [f32],
    end: usize,
    start: usize,
    id: usize,
    cand: f32,
) {
    if best[end].is_none() || cand > score[end] {
        score[end] = cand;
        best[end] = Some((start, id));
    }
}

/// Consecutive unknown pieces become one (SentencePieceText population).
fn merge_unknowns(pieces: Vec<(String, bool)>) -> Vec<String> {
    let mut out: Vec<(String, bool)> = Vec::new();
    for (s, unk) in pieces {
        match out.last_mut() {
            Some((prev, true)) if unk => prev.push_str(&s),
            _ => out.push((s, unk)),
        }
    }
    out.into_iter().map(|(s, _)| s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(text: &str, score: f32, kind: u64) -> Vec<u8> {
        let mut b = vec![0x0a, text.len() as u8];
        b.extend(text.as_bytes());
        b.push(0x15);
        b.extend(score.to_le_bytes());
        b.extend([0x18, kind as u8]);
        b
    }

    fn model(ps: &[(&str, f32, u64)]) -> Model {
        let mut data = Vec::new();
        for (t, s, k) in ps {
            let p = piece(t, *s, *k);
            data.push(0x0a);
            data.push(p.len() as u8);
            data.extend(p);
        }
        Model::parse(&data).unwrap()
    }

    #[test]
    fn prefers_higher_total_score() {
        let m = model(&[
            ("<unk>", 0.0, UNKNOWN),
            ("\u{2581}HE", -2.0, NORMAL),
            ("\u{2581}", -1.0, NORMAL),
            ("H", -3.0, NORMAL),
            ("E", -3.0, NORMAL),
            ("Y", -3.0, NORMAL),
        ]);
        assert_eq!(m.encode("HEY"), ["\u{2581}HE", "Y"]);
        assert_eq!(m.encode("  HE  HE "), ["\u{2581}HE", "\u{2581}HE"]);
    }

    #[test]
    fn unknowns_merge() {
        let m = model(&[("<unk>", 0.0, UNKNOWN), ("\u{2581}", -1.0, NORMAL)]);
        assert_eq!(m.encode("QQ"), ["\u{2581}", "QQ"]);
    }
}

//! Pocket TTS (Kyutai architecture) on ONNX Runtime, tuned for low RAM.
//!
//! Graphs: text_conditioner -> flow_lm_main (stateful, KV cache) + flow_lm_flow
//! (one flow-matching step per frame) -> mimi_decoder (stateful) -> 24 kHz PCM.
//! The voice is a matrix of mimi_encoder frames, computed once and cached on disk,
//! so the encoder graph is loaded only while a new voice is being created.

use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use ort::value::{DynValue, Tensor, ValueType, TensorElementType};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

use crate::spm::SentencePiece;

pub const SAMPLE_RATE: u32 = 24_000;
const DIM: usize = 1024;
const LATENT: usize = 32;

#[derive(Clone, Debug)]
pub struct Options {
    pub temperature: f32,
    pub eos_threshold: f32,
    pub max_frames: usize,
    pub threads: usize,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self { temperature: 0.5, eos_threshold: -1.0, max_frames: 500, threads: 4, seed: 0 }
    }
}

/// Per-language text rules taken from each bundle.json.
#[derive(Clone, Debug)]
struct TextRules { append_terminal_punctuation: bool, strip_punctuation: bool, eos_threshold: f32 }

#[derive(Clone)]
struct StateSpec { name: String, ty: TensorElementType, shape: Vec<i64>, fill: Fill, kv_axis: Option<usize> }
#[derive(Clone, Copy, PartialEq)]
enum Fill { Zeros, Ones, Nan }

/// A cloned voice: mimi encoder frames (with the BOS frame already prepended).
#[derive(Clone)]
pub struct Voice { pub frames: usize, pub data: Vec<f32> }

impl Voice {
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut b = Vec::with_capacity(8 + self.data.len() * 4);
        b.extend_from_slice(b"AWV1");
        b.extend_from_slice(&(self.frames as u32).to_le_bytes());
        for v in &self.data { b.extend_from_slice(&v.to_le_bytes()); }
        std::fs::write(path, b)?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let b = std::fs::read(path)?;
        if b.len() < 8 || &b[..4] != b"AWV1" { bail!("not a voice file: {}", path.display()); }
        let frames = u32::from_le_bytes(b[4..8].try_into()?) as usize;
        let data: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        if data.len() != frames * DIM { bail!("corrupt voice file"); }
        Ok(Self { frames, data })
    }
}

pub struct PocketModel {
    dir: PathBuf,
    pub lang: String,
    tok: SentencePiece,
    bos: Option<Vec<f32>>,
    rules: TextRules,
    txt: Session,
    main: Session,
    flow: Session,
    dec: Session,
    main_states: Vec<StateSpec>,
    dec_states: Vec<StateSpec>,
    threads: usize,
    /// Live main-transformer state (KV caches allocated once, updated in place).
    kv: Option<Vec<DynValue>>,
    /// Snapshot right after the voice pass: only the used prefix of each cache is kept.
    voice_cache: Option<(u64, Vec<Snap>)>,
}

enum Snap { F16(Vec<f16>), F32(Vec<f32>), Small(DynValue) }

/// (outer, length, inner) around the KV axis.
fn kv_dims(spec: &StateSpec) -> (usize, usize, usize) {
    let a = spec.kv_axis.unwrap();
    let outer: i64 = spec.shape[..a].iter().product();
    let inner: i64 = spec.shape[a + 1..].iter().product();
    (outer as usize, spec.shape[a] as usize, inner as usize)
}

fn alloc_kv(s: &Session, spec: &StateSpec) -> Result<DynValue> {
    let shape: Vec<i64> = spec.shape.clone();
    let mut v: DynValue = match spec.ty {
        TensorElementType::Float16 => Tensor::<f16>::new(s.allocator(), shape)?.into_dyn(),
        TensorElementType::Float32 => Tensor::<f32>::new(s.allocator(), shape)?.into_dyn(),
        t => bail!("unsupported kv type {t:?}"),
    };
    fill_kv(&mut v, spec)?;
    Ok(v)
}

fn fill_kv(v: &mut DynValue, spec: &StateSpec) -> Result<()> {
    match spec.ty {
        TensorElementType::Float16 => {
            let x = match spec.fill { Fill::Nan => f16::NAN, Fill::Ones => f16::ONE, Fill::Zeros => f16::ZERO };
            v.try_extract_tensor_mut::<f16>()?.1.fill(x);
        }
        _ => {
            let x = match spec.fill { Fill::Nan => f32::NAN, Fill::Ones => 1.0, Fill::Zeros => 0.0 };
            v.try_extract_tensor_mut::<f32>()?.1.fill(x);
        }
    }
    Ok(())
}

fn take_prefix<T: Copy>(d: &[T], spec: &StateSpec, n: usize) -> Vec<T> {
    let (outer, len, inner) = kv_dims(spec);
    let mut out = Vec::with_capacity(outer * n * inner);
    for o in 0..outer { let b = o * len * inner; out.extend_from_slice(&d[b..b + n * inner]); }
    out
}

fn put_prefix<T: Copy>(d: &mut [T], spec: &StateSpec, p: &[T]) {
    let (outer, len, inner) = kv_dims(spec);
    let n = p.len() / (outer * inner);
    for o in 0..outer { let b = o * len * inner; d[b..b + n * inner].copy_from_slice(&p[o * n * inner..(o + 1) * n * inner]); }
}

fn session(path: &Path, threads: usize) -> Result<Session> {
    // ort's builder errors carry the (non-Send) builder; keep only the message
    fn m<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> { r.map_err(|e| anyhow!("{e}")) }
    let env = crate::env();
    let b = m(Session::builder(env))?;
    let b = m(b.with_optimization_level(GraphOptimizationLevel::Level3))?;
    let b = m(b.with_intra_threads(threads))?;
    let b = m(b.with_inter_threads(1))?;
    let b = m(b.with_memory_pattern(false))?;
    // no big pre-allocated CPU arena: memory goes back to the OS between runs
    let b = m(b.with_config_entry("session.use_device_allocator_for_initializers", "1"))?;
    let mut b = m(b.with_config_entry("session.intra_op.allow_spinning", "0"))?;
    // experiments: AWAAZ_ORT="key=value;key=value"
    if let Ok(extra) = std::env::var("AWAAZ_ORT") {
        for kv in extra.split(';').filter(|s| !s.is_empty()) {
            if let Some((k, v)) = kv.split_once('=') { b = m(b.with_config_entry(k, v))?; }
        }
    }
    m(b.commit_from_file(path)).with_context(|| format!("load {}", path.display()))
}

fn state_specs(s: &Session, manifest: Option<&serde_json::Value>) -> Vec<StateSpec> {
    let mut out = Vec::new();
    for o in s.inputs() {
        let name = o.name().to_string();
        if !name.starts_with("state_") { continue; }
        let (ty, shape) = match o.dtype() {
            ValueType::Tensor { ty, shape, .. } => (*ty, shape.iter().map(|&d| d.max(0)).collect::<Vec<i64>>()),
            _ => continue,
        };
        let mut fill = Fill::Zeros;
        if let Some(arr) = manifest.and_then(|m| m.as_array()) {
            if let Some(e) = arr.iter().find(|e| e["input_name"] == name.as_str()) {
                fill = match e["fill"].as_str() { Some("ones") => Fill::Ones, Some("nan") => Fill::Nan, _ => Fill::Zeros };
            }
        }
        // the big attention caches (context length axis) are updated in place via IoBinding
        let numel: i64 = shape.iter().product();
        let kv_axis = if numel > 100_000 { shape.iter().position(|&d| d >= 250) } else { None };
        out.push(StateSpec { name, ty, shape, fill, kv_axis });
    }
    out
}

fn make_state(spec: &StateSpec) -> Result<DynValue> {
    let n: usize = spec.shape.iter().map(|&d| d as usize).product();
    let shape = spec.shape.clone();
    Ok(match spec.ty {
        TensorElementType::Float32 => {
            let v = match spec.fill { Fill::Nan => f32::NAN, Fill::Ones => 1.0, Fill::Zeros => 0.0 };
            Tensor::from_array((shape, vec![v; n]))?.into_dyn()
        }
        TensorElementType::Float16 => {
            let v = match spec.fill { Fill::Nan => f16::NAN, Fill::Ones => f16::ONE, Fill::Zeros => f16::ZERO };
            Tensor::from_array((shape, vec![v; n]))?.into_dyn()
        }
        TensorElementType::Int64 => Tensor::from_array((shape, vec![if spec.fill == Fill::Ones { 1i64 } else { 0 }; n]))?.into_dyn(),
        TensorElementType::Bool => Tensor::from_array((shape, vec![spec.fill == Fill::Ones; n]))?.into_dyn(),
        t => bail!("unsupported state type {t:?}"),
    })
}

fn clone_value(v: &DynValue) -> Result<DynValue> {
    let ValueType::Tensor { ty, shape, .. } = v.dtype() else { bail!("not a tensor") };
    let shape: Vec<i64> = shape.iter().copied().collect();
    Ok(match ty {
        TensorElementType::Float32 => Tensor::from_array((shape, v.try_extract_tensor::<f32>()?.1.to_vec()))?.into_dyn(),
        TensorElementType::Float16 => Tensor::from_array((shape, v.try_extract_tensor::<f16>()?.1.to_vec()))?.into_dyn(),
        TensorElementType::Int64 => Tensor::from_array((shape, v.try_extract_tensor::<i64>()?.1.to_vec()))?.into_dyn(),
        TensorElementType::Bool => Tensor::from_array((shape, v.try_extract_tensor::<bool>()?.1.to_vec()))?.into_dyn(),
        t => bail!("unsupported clone type {t:?}"),
    })
}

/// Run a stateful graph: feed `extra` + current states, replace states with the outputs.
fn run_stateful(s: &mut Session, specs: &[StateSpec], states: &mut Vec<DynValue>,
                extra: Vec<(&'static str, DynValue)>, want: &[&str]) -> Result<Vec<DynValue>> {
    let mut inputs: Vec<(Cow<str>, SessionInputValue)> = Vec::with_capacity(extra.len() + states.len());
    for (k, v) in extra { inputs.push((Cow::Borrowed(k), v.into())); }
    for (spec, v) in specs.iter().zip(states.drain(..)) { inputs.push((Cow::Owned(spec.name.clone()), v.into())); }
    let mut out = s.run(inputs)?;
    for spec in specs {
        let v = out.remove(format!("out_{}", spec.name)).ok_or_else(|| anyhow!("missing out_{}", spec.name))?;
        states.push(v);
    }
    want.iter().map(|w| out.remove(*w).ok_or_else(|| anyhow!("missing output {w}"))).collect()
}

fn f32_tensor(shape: Vec<i64>, data: Vec<f32>) -> Result<DynValue> { Ok(Tensor::from_array((shape, data))?.into_dyn()) }

impl PocketModel {
    pub fn load(dir: &Path, threads: usize) -> Result<Self> {
        let bundle: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("bundle.json"))?)?;
        let lang = bundle["language"].as_str().unwrap_or("unknown").to_string();
        let hindi = lang.starts_with("hindi");
        let rules = TextRules {
            append_terminal_punctuation: bundle["append_terminal_punctuation"].as_bool().unwrap_or(true),
            // the Hindi release was trained without meaningful punctuation
            strip_punctuation: hindi,
            eos_threshold: if hindi { -1.0 } else { -4.0 },
        };
        let tok = SentencePiece::load(&dir.join(bundle["tokenizer_file"].as_str().unwrap_or("tokenizer.model")))?;
        let bos = match bundle["bos_before_voice_file"].as_str() {
            Some(f) if bundle["insert_bos_before_voice"].as_bool().unwrap_or(false) => Some(read_npy_f32(&dir.join(f))?),
            _ => None,
        };
        let pick = |base: &str| -> PathBuf {
            let q = dir.join(format!("{base}_int8.onnx"));
            if q.exists() { q } else { dir.join(format!("{base}.onnx")) }
        };
        let txt = session(&dir.join("text_conditioner.onnx"), threads)?;
        let main = session(&pick("flow_lm_main"), threads)?;
        let flow = session(&pick("flow_lm_flow"), 1)?;
        let dec = session(&pick("mimi_decoder"), threads)?;
        let main_states = state_specs(&main, bundle.get("flow_lm_state_manifest"));
        let dec_states = state_specs(&dec, bundle.get("mimi_state_manifest"));
        Ok(Self { dir: dir.to_path_buf(), lang, tok, bos, rules, txt, main, flow, dec,
                  main_states, dec_states, threads, kv: None, voice_cache: None })
    }

    pub fn default_eos(&self) -> f32 { self.rules.eos_threshold }

    /// Encode a reference recording (mono f32 at 24 kHz) into a voice. Loads the encoder
    /// only for this call so it does not stay in memory.
    pub fn encode_voice(&self, pcm24k: &[f32]) -> Result<Voice> {
        let mut enc = session(&self.dir.join("mimi_encoder.onnx"), self.threads)?;
        let max = 30 * SAMPLE_RATE as usize;
        let a = &pcm24k[..pcm24k.len().min(max)];
        let input = f32_tensor(vec![1, 1, a.len() as i64], a.to_vec())?;
        let out = enc.run(ort::inputs![input])?;
        let (shape, data) = out[0].try_extract_tensor::<f32>()?;
        let frames = (data.len() / DIM) as usize;
        let _ = shape;
        let mut v = Vec::with_capacity((frames + 1) * DIM);
        let mut n = frames;
        if let Some(b) = &self.bos { v.extend_from_slice(b); n += 1; }
        v.extend_from_slice(data);
        Ok(Voice { frames: n, data: v })
    }

    fn prepare(&self, text: &str) -> (String, usize) {
        let mut t: String = text.chars().filter(|c| !matches!(c, '"' | '`' | '\u{201c}' | '\u{201d}')).collect();
        if self.rules.strip_punctuation {
            t = t.chars().map(|c| if matches!(c, '।' | '॥' | ',' | '.' | '!' | '?' | ';' | ':' | '\'' | '\u{2018}' | '\u{2019}' | '(' | ')' | '-') { ' ' } else { c }).collect();
        }
        let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
        let words = t.split(' ').filter(|w| !w.is_empty()).count();
        let eos_extra = if words <= 4 { 5 } else { 3 };
        let mut t = t;
        if let Some(c) = t.chars().next() {
            if c.is_lowercase() { t = c.to_uppercase().collect::<String>() + &t[c.len_utf8()..]; }
        }
        if self.rules.append_terminal_punctuation && t.chars().last().map_or(false, |c| c.is_alphanumeric()) { t.push('.'); }
        if words < 5 { t = format!("        {t}"); }
        (t, eos_extra)
    }

    /// Split text into model-sized chunks (sentences, then <= 50 tokens at commas/spaces).
    pub fn chunks(&self, text: &str) -> Vec<String> {
        let mut sentences = Vec::new();
        let mut cur = String::new();
        let cs: Vec<char> = text.chars().collect();
        for (i, &c) in cs.iter().enumerate() {
            cur.push(c);
            let end = matches!(c, '.' | '!' | '?' | '।' | '॥' | '\n');
            let next_ws = cs.get(i + 1).map_or(true, |n| n.is_whitespace());
            if end && next_ws && !(c == '.' && cs.get(i + 1) == Some(&'.')) {
                if !cur.trim().is_empty() { sentences.push(cur.trim().to_string()); }
                cur.clear();
            }
        }
        if !cur.trim().is_empty() { sentences.push(cur.trim().to_string()); }
        let mut out = Vec::new();
        for s in sentences {
            let mut rest = s.as_str().trim();
            while !rest.is_empty() {
                if self.tok.encode(&self.prepare(rest).0).len() <= 50 { out.push(rest.to_string()); break; }
                let (mut cut_p, mut cut_w) = (None, None);
                for (i, c) in rest.char_indices() {
                    if !c.is_whitespace() || i == 0 { continue; }
                    if self.tok.encode(&self.prepare(&rest[..i]).0).len() > 50 { break; }
                    cut_w = Some(i);
                    if rest[..i].ends_with([',', ';', ':']) { cut_p = Some(i); }
                }
                let cut = cut_p.or(cut_w).unwrap_or(rest.len());
                out.push(rest[..cut].trim().to_string());
                rest = rest[cut..].trim();
            }
        }
        out
    }

    /// One step of the main transformer with in-place KV caches.
    fn run_main(&mut self, seq: DynValue, temb: DynValue) -> Result<(Option<DynValue>, f32)> {
        let mut kv = self.kv.take().ok_or_else(|| anyhow!("state not initialised"))?;
        let res = (|| -> Result<(Option<DynValue>, f32)> {
            let mem = self.main.allocator().memory_info().to_owned();
            let mut b = self.main.create_binding()?;
            b.bind_input("sequence", &seq)?;
            b.bind_input("text_embeddings", &temb)?;
            for (spec, v) in self.main_states.iter().zip(kv.iter_mut()) {
                b.bind_input(spec.name.clone(), &*v)?;
                let on = format!("out_{}", spec.name);
                if spec.kv_axis.is_some() { b.bind_output(on, &mut *v)?; } else { b.bind_output_to_device(on, &mem)?; }
            }
            b.bind_output_to_device("conditioning", &mem)?;
            b.bind_output_to_device("eos_logit", &mem)?;
            let mut out = self.main.run_binding(&b)?;
            for (spec, v) in self.main_states.iter().zip(kv.iter_mut()) {
                if spec.kv_axis.is_none() {
                    *v = out.remove(format!("out_{}", spec.name)).ok_or_else(|| anyhow!("missing out_{}", spec.name))?;
                }
            }
            let eos = out.get("eos_logit").map(|e| e.try_extract_tensor::<f32>().map(|t| t.1[0])).transpose()?.unwrap_or(-99.0);
            Ok((out.remove("conditioning"), eos))
        })();
        self.kv = Some(kv);
        res
    }

    /// Put the main state at "voice already heard": restore the snapshot or run the voice pass.
    fn load_voice_state(&mut self, voice: &Voice) -> Result<()> {
        let key = {
            let mut h: u64 = 1469598103934665603;
            for v in voice.data.iter().step_by(97) { h = (h ^ v.to_bits() as u64).wrapping_mul(1099511628211); }
            h ^ voice.frames as u64
        };
        if self.kv.is_none() {
            let mut v = Vec::with_capacity(self.main_states.len());
            for spec in &self.main_states {
                v.push(if spec.kv_axis.is_some() { alloc_kv(&self.main, spec)? } else { make_state(spec)? });
            }
            self.kv = Some(v);
        }
        let specs = self.main_states.clone();
        if let Some((k, snap)) = &self.voice_cache {
            if *k == key {
                let kv = self.kv.as_mut().unwrap();
                for ((spec, v), sn) in specs.iter().zip(kv.iter_mut()).zip(snap.iter()) {
                    match sn {
                        Snap::F16(p) => { fill_kv(v, spec)?; put_prefix(v.try_extract_tensor_mut::<f16>()?.1, spec, p); }
                        Snap::F32(p) => { fill_kv(v, spec)?; put_prefix(v.try_extract_tensor_mut::<f32>()?.1, spec, p); }
                        Snap::Small(x) => *v = clone_value(x)?,
                    }
                }
                return Ok(());
            }
        }
        // fresh state + voice pass
        {
            let kv = self.kv.as_mut().unwrap();
            for (spec, v) in specs.iter().zip(kv.iter_mut()) {
                if spec.kv_axis.is_some() { fill_kv(v, spec)?; } else { *v = make_state(spec)?; }
            }
        }
        let seq = f32_tensor(vec![1, 0, LATENT as i64], vec![])?;
        let vt = f32_tensor(vec![1, voice.frames as i64, DIM as i64], voice.data.clone())?;
        self.run_main(seq, vt)?;
        let kv = self.kv.as_ref().unwrap();
        let mut snap = Vec::with_capacity(kv.len());
        for (spec, v) in specs.iter().zip(kv.iter()) {
            snap.push(match (spec.kv_axis, spec.ty) {
                (Some(_), TensorElementType::Float16) => Snap::F16(take_prefix(v.try_extract_tensor::<f16>()?.1, spec, voice.frames)),
                (Some(_), _) => Snap::F32(take_prefix(v.try_extract_tensor::<f32>()?.1, spec, voice.frames)),
                (None, _) => Snap::Small(clone_value(v)?),
            });
        }
        self.voice_cache = Some((key, snap));
        Ok(())
    }

    /// Run the voice pass now (cached), so the next synth starts straight at the text.
    pub fn prime(&mut self, voice: &Voice) -> Result<()> { self.load_voice_state(voice) }

    /// Free the big caches (e.g. when the app goes idle).
    pub fn release_state(&mut self) { self.kv = None; }

    /// Synthesize one chunk, calling `sink` with PCM blocks as they are decoded.
    /// `sink` returns false to cancel.
    pub fn synth_chunk(&mut self, text: &str, voice: &Voice, opt: &Options,
                       sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<bool> {
        let (prepared, eos_extra) = self.prepare(text);
        let ids = self.tok.encode(&prepared);
        if ids.is_empty() { return Ok(true); }
        // text embeddings
        let tid = Tensor::from_array((vec![1i64, ids.len() as i64], ids))?;
        let temb = {
            let out = self.txt.run(ort::inputs![tid])?;
            let (_, d) = out[0].try_extract_tensor::<f32>()?;
            d.to_vec()
        };
        let tlen = (temb.len() / DIM) as i64;
        self.load_voice_state(voice)?;
        self.run_main(f32_tensor(vec![1, 0, LATENT as i64], vec![])?, f32_tensor(vec![1, tlen, DIM as i64], temb)?)?;

        let dspecs = self.dec_states.clone();
        let mut dstates: Vec<DynValue> = dspecs.iter().map(make_state).collect::<Result<_>>()?;
        let mut rng = Rng::new(opt.seed);
        let std = opt.temperature.max(0.0).sqrt();
        let mut prev = vec![f32::NAN; LATENT];
        let (mut eos, mut extra) = (false, 0usize);
        let mut pending: Vec<f32> = Vec::new();
        let mut first = true;
        for _ in 0..opt.max_frames {
            let (cond, eos_logit) = self.run_main(f32_tensor(vec![1, 1, LATENT as i64], prev.clone())?,
                                                  f32_tensor(vec![1, 0, DIM as i64], vec![])?)?;
            let cond = cond.ok_or_else(|| anyhow!("no conditioning output"))?;
            if !eos && eos_logit > opt.eos_threshold { eos = true; }
            if eos { extra += 1; if extra > eos_extra { break; } }
            let mut x: Vec<f32> = if std > 0.0 { (0..LATENT).map(|_| rng.normal() * std).collect() } else { vec![0.0; LATENT] };
            {
                let fo = self.flow.run(ort::inputs![
                    "c" => cond,
                    "s" => Tensor::from_array((vec![1i64, 1], vec![0f32]))?,
                    "t" => Tensor::from_array((vec![1i64, 1], vec![1f32]))?,
                    "x" => Tensor::from_array((vec![1i64, LATENT as i64], x.clone()))?,
                ])?;
                let dir = fo[0].try_extract_tensor::<f32>()?.1;
                for i in 0..LATENT { x[i] += dir[i]; }
            }
            prev.copy_from_slice(&x);
            pending.extend_from_slice(&x);
            // decode early for fast first audio, then in bigger batches
            let want = if first { 2 } else { 12 };
            if pending.len() / LATENT >= want {
                if !self.decode(&dspecs, &mut dstates, std::mem::take(&mut pending), sink)? { return Ok(false); }
                first = false;
            }
        }
        if !pending.is_empty() && !self.decode(&dspecs, &mut dstates, pending, sink)? { return Ok(false); }
        Ok(true)
    }

    fn decode(&mut self, specs: &[StateSpec], states: &mut Vec<DynValue>, lat: Vec<f32>,
              sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<bool> {
        let n = (lat.len() / LATENT) as i64;
        let out = run_stateful(&mut self.dec, specs, states, vec![("latent", f32_tensor(vec![1, n, LATENT as i64], lat)?)], &["audio_frame"])?;
        let pcm = out[0].try_extract_tensor::<f32>()?.1;
        Ok(sink(pcm))
    }

    /// Whole text -> PCM, streaming through `sink`.
    pub fn synth(&mut self, text: &str, voice: &Voice, opt: &Options, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        for c in self.chunks(text) {
            if !self.synth_chunk(&c, voice, opt, sink)? { break; }
        }
        Ok(())
    }
}

fn read_npy_f32(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p)?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" { bail!("bad npy {}", p.display()); }
    let (hl, start) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) }
                      else { (u32::from_le_bytes(b[8..12].try_into()?) as usize, 12) };
    let body = &b[start + hl..];
    Ok(body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// xorshift64* + Box-Muller: tiny, deterministic with a seed.
struct Rng(u64, Option<f32>);
impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed != 0 { seed } else {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0x9E3779B97F4A7C15)
        };
        Rng(s | 1, None)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        if let Some(v) = self.1.take() { return v; }
        let (u1, u2) = (self.next_f32(), self.next_f32());
        let r = (-2.0 * u1.ln()).sqrt();
        let t = std::f32::consts::TAU * u2;
        self.1 = Some(r * t.sin());
        r * t.cos()
    }
}

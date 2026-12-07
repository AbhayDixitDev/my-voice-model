//! Awaaz: text to speech in your own cloned voice, fully on-device.
//! English, Hindi and Hinglish (Roman or Devanagari), low RAM.

pub mod pocket;
pub mod spm;
pub mod text;
pub mod wav;

use anyhow::{bail, Result};
use pocket::{Options, PocketModel, Voice};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use text::{Kind, Lang};

static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

/// ONNX Runtime is loaded at run time (official Microsoft build shipped next to the app):
/// `ORT_DYLIB_PATH` if set, else the library beside the executable / in the APK lib dir.
pub fn ort_library_path() -> PathBuf {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") { return p.into(); }
    #[cfg(target_os = "android")]
    { return PathBuf::from("libonnxruntime.so"); }
    #[allow(unreachable_code)]
    {
        let name = if cfg!(windows) { "onnxruntime.dll" } else if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };
        std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(name))).unwrap_or_else(|| name.into())
    }
}

pub(crate) fn env() -> &'static ort::environment::Environment {
    ENV.get_or_init(|| {
        ort::init_from(ort_library_path()).expect("load onnxruntime library")
            .with_name("awaaz").with_telemetry(false).build().expect("onnxruntime init")
    })
}

/// Longest reference fed to the voice encoder (seconds). More speech gives the model more of
/// the voice to copy, at the cost of a little memory/time per voice. `AWAAZ_REF_SECS` overrides.
pub fn max_ref_secs() -> f32 {
    std::env::var("AWAAZ_REF_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(12.0)
}

/// Memory policy. `Low` keeps at most one language model loaded (swaps when needed);
/// `Fast` keeps both loaded so mixed English/Hindi text never waits for a reload.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MemoryMode { Low, Fast }

pub struct Engine {
    models_dir: PathBuf,
    voices_dir: PathBuf,
    pub threads: usize,
    pub mode: MemoryMode,
    /// Sampling temperature per language (None = language default).
    pub temperature: Option<f32>,
    en: Option<PocketModel>,
    hi: Option<PocketModel>,
}

impl Engine {
    /// `models_dir` holds `english/` and `hindi/` bundles; voices are cached in `voices_dir`.
    pub fn new(models_dir: impl Into<PathBuf>, voices_dir: impl Into<PathBuf>, threads: usize) -> Self {
        Self { models_dir: models_dir.into(), voices_dir: voices_dir.into(), threads,
               mode: MemoryMode::Low, temperature: None, en: None, hi: None }
    }

    pub fn has_lang(&self, l: Lang) -> bool { self.models_dir.join(l.dir()).join("bundle.json").exists() }

    fn model(&mut self, l: Lang) -> Result<&mut PocketModel> {
        if !self.has_lang(l) { bail!("{} model is not installed", l.dir()); }
        if self.mode == MemoryMode::Low {
            match l { Lang::En => self.hi = None, Lang::Hi => self.en = None }
        }
        let (slot, dir) = match l { Lang::En => (&mut self.en, "english"), Lang::Hi => (&mut self.hi, "hindi") };
        if slot.is_none() { *slot = Some(PocketModel::load(&self.models_dir.join(dir), self.threads)?); }
        Ok(slot.as_mut().unwrap())
    }

    pub fn unload(&mut self) { self.en = None; self.hi = None; }


    pub fn voices(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.voices_dir).into_iter().flatten().flatten()
            .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".wav")).map(|n| n.split('.').next().unwrap_or(n).to_string()))
            .collect();
        v.retain(|n| !n.is_empty());
        v.sort();
        v.dedup();
        v
    }

    /// Save a reference recording for voice `name`.
    /// `slot` = which kind of text it is for (None = shared by all kinds). With `clean`, the
    /// recording is noise-suppressed and level-normalised first (recommended for mic input).
    pub fn add_voice_for(&mut self, name: &str, wav_path: &Path, slot: Option<Kind>, clean: bool) -> Result<()> {
        std::fs::create_dir_all(&self.voices_dir)?;
        let raw = wav::read_mono_24k(wav_path)?;
        let pcm = wav::trim_silence(&if clean { wav::denoise(&raw) } else { raw });
        if pcm.len() < pocket::SAMPLE_RATE as usize * 3 { bail!("recording is too short (need 3-12 seconds of speech)"); }
        let file = match slot { Some(k) => format!("{name}.{}.wav", k.slot()), None => format!("{name}.wav") };
        wav::write_pcm16(&self.voices_dir.join(file), &pcm)?;
        // drop cached encodings that this recording replaces (they are rebuilt on next use)
        let stale: &[&str] = match slot {
            Some(Kind::English) => &["english"],
            Some(Kind::Hindi) => &["hindi"],
            Some(Kind::Hinglish) => &["hinglish"],
            None => &["english", "hindi", "hinglish"],
        };
        for s in stale { let _ = std::fs::remove_file(self.voices_dir.join(format!("{name}.{s}.voice"))); }
        Ok(())
    }

    // ------------------------------------------------------------ takes ("train" a voice)

    fn takes_dir(&self) -> PathBuf { self.voices_dir.join("takes") }

    /// Takes of `name` for `kind`, newest first, with their length in seconds.
    pub fn takes(&self, name: &str, kind: Kind) -> Vec<(PathBuf, f32)> {
        let prefix = format!("{name}.{}.", kind.slot());
        let mut v: Vec<(u128, PathBuf)> = std::fs::read_dir(self.takes_dir()).into_iter().flatten().flatten()
            .filter_map(|e| {
                let f = e.file_name().to_str()?.to_string();
                let stamp = f.strip_prefix(&prefix)?.strip_suffix(".wav")?.parse::<u128>().ok()?;
                Some((stamp, e.path()))
            }).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0));
        v.into_iter().map(|(_, p)| {
            let secs = hound::WavReader::open(&p).map(|r| r.duration() as f32 / r.spec().sample_rate as f32).unwrap_or(0.0);
            (p, secs)
        }).collect()
    }

    /// Add one more recording ("take") of `kind` to voice `name`; the new take becomes the one in use.
    /// A voice is improved ("trained") by recording takes until one sounds right: every take is
    /// kept, and `use_previous_take` steps back to an older one. Only one take is used at a time:
    /// measured on Abhay's voice, joining two 10 s takes into a 21 s reference made Hindi and
    /// Hinglish clearly less similar (0.58 -> 0.47, 0.62 -> 0.42); the model wants ~10-12 s.
    pub fn add_take(&mut self, name: &str, wav_path: &Path, kind: Kind, clean: bool) -> Result<()> {
        std::fs::create_dir_all(self.takes_dir())?;
        // first take for this kind: keep the recording the voice already had as its oldest take
        let current = self.voices_dir.join(format!("{name}.{}.wav", kind.slot()));
        if current.exists() && self.takes(name, kind).is_empty() {
            std::fs::copy(&current, self.takes_dir().join(format!("{name}.{}.0.wav", kind.slot())))?;
        }
        let raw = wav::read_mono_24k(wav_path)?;
        let pcm = wav::trim_silence(&if clean { wav::denoise(&raw) } else { wav::normalise(&raw) });
        if pcm.len() < pocket::SAMPLE_RATE as usize * 3 { bail!("recording bahut chhoti hai (kam se kam 3 second bolo)"); }
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis();
        let file = format!("{name}.{}.{stamp}.wav", kind.slot());
        wav::write_pcm16(&self.takes_dir().join(&file), &pcm)?;
        self.set_active(name, kind, &file)
    }

    fn active_path(&self, name: &str, kind: Kind) -> PathBuf { self.takes_dir().join(format!("{name}.{}.active", kind.slot())) }

    /// (number of takes, 1-based position of the take in use counting from the newest).
    pub fn take_status(&self, name: &str, kind: Kind) -> (usize, usize) {
        let takes = self.takes(name, kind);
        let active = std::fs::read_to_string(self.active_path(name, kind)).unwrap_or_default();
        let pos = takes.iter().position(|(p, _)| p.file_name().and_then(|f| f.to_str()) == Some(active.trim())).unwrap_or(0);
        (takes.len(), if takes.is_empty() { 0 } else { pos + 1 })
    }

    /// Use the next older take (wraps around to the newest). Returns the new (count, position).
    pub fn use_previous_take(&mut self, name: &str, kind: Kind) -> Result<(usize, usize)> {
        let takes = self.takes(name, kind);
        if takes.len() < 2 { return Ok(self.take_status(name, kind)); }
        let (_, pos) = self.take_status(name, kind);
        let next = &takes[pos % takes.len()].0; // pos is 1-based: index pos = the one after
        let f = next.file_name().and_then(|f| f.to_str()).unwrap_or_default().to_string();
        self.set_active(name, kind, &f)?;
        Ok(self.take_status(name, kind))
    }

    /// Make take `file` the reference for `kind` (copied to `name.kind.wav`; the cache is rebuilt on use).
    fn set_active(&mut self, name: &str, kind: Kind, file: &str) -> Result<()> {
        let src = self.takes_dir().join(file);
        let pcm = wav::read_mono_24k(&src)?;
        let pcm = &pcm[..pcm.len().min((max_ref_secs() * pocket::SAMPLE_RATE as f32) as usize)];
        wav::write_pcm16(&self.voices_dir.join(format!("{name}.{}.wav", kind.slot())), pcm)?;
        std::fs::write(self.active_path(name, kind), file)?;
        let _ = std::fs::remove_file(self.voices_dir.join(format!("{name}.{}.voice", kind.slot())));
        Ok(())
    }

    /// Forget the recorded takes of `kind`. If the voice had a recording before its first take
    /// (take "0", e.g. the built-in voice), go back to it; otherwise fall back to the other recordings.
    pub fn clear_takes(&mut self, name: &str, kind: Kind) -> Result<()> {
        let original = format!("{name}.{}.0.wav", kind.slot());
        for (p, _) in self.takes(name, kind) {
            if p.file_name().and_then(|f| f.to_str()) != Some(original.as_str()) { let _ = std::fs::remove_file(p); }
        }
        if self.takes_dir().join(&original).exists() { return self.set_active(name, kind, &original); }
        let _ = std::fs::remove_file(self.active_path(name, kind));
        let _ = std::fs::remove_file(self.voices_dir.join(format!("{name}.{}.wav", kind.slot())));
        let _ = std::fs::remove_file(self.voices_dir.join(format!("{name}.{}.voice", kind.slot())));
        Ok(())
    }

    /// Back-compat: one shared recording, not cleaned.
    pub fn add_voice(&mut self, name: &str, wav_path: &Path) -> Result<()> { self.add_voice_for(name, wav_path, None, false) }

    /// Which per-kind recordings voice `name` has (a shared `name.wav` counts for every kind).
    pub fn slots(&self, name: &str) -> Vec<(Kind, bool)> {
        let shared = self.voices_dir.join(format!("{name}.wav")).exists();
        Kind::ALL.iter().map(|&k| (k, shared || self.voices_dir.join(format!("{name}.{}.wav", k.slot())).exists())).collect()
    }

    /// The reference recording used for `kind`, in order of preference. Hindi and Hinglish
    /// share the Hindi model, so each can stand in for the other before the shared recording.
    fn source_for(&self, name: &str, kind: Kind) -> Option<(String, PathBuf)> {
        let order: &[&str] = match kind {
            Kind::English => &["english", ""],
            Kind::Hindi => &["hindi", "hinglish", ""],
            Kind::Hinglish => &["hinglish", "hindi", ""],
        };
        order.iter().find_map(|s| {
            let p = if s.is_empty() { self.voices_dir.join(format!("{name}.wav")) } else { self.voices_dir.join(format!("{name}.{s}.wav")) };
            // encodings are per model: a shared recording is cached under the model's own name
            let key = if s.is_empty() { kind.lang().dir().to_string() } else { s.to_string() };
            p.exists().then_some((key, p))
        })
    }

    fn voice(&mut self, name: &str, kind: Kind) -> Result<Voice> {
        let l = kind.lang();
        let Some((key, src)) = self.source_for(name, kind) else {
            // no recording at all: a built-in voice that only ships encodings
            return Voice::load(&self.voices_dir.join(format!("{name}.{}.voice", l.dir())));
        };
        let cache = self.voices_dir.join(format!("{name}.{key}.voice"));
        if let Ok(v) = Voice::load(&cache) { return Ok(v); }
        let pcm = wav::read_mono_24k(&src)?;
        let pcm = &pcm[..pcm.len().min((max_ref_secs() * pocket::SAMPLE_RATE as f32) as usize)];
        let v = self.model(l)?.encode_voice(pcm)?;
        v.save(&cache)?;
        Ok(v)
    }

    /// Load the model for `kind` and prime it with the voice, so the first "speak" starts at once.
    pub fn warm(&mut self, name: &str, kind: Kind) -> Result<()> {
        let l = if self.has_lang(kind.lang()) { kind.lang() } else { return Ok(()) };
        let v = self.voice(name, kind)?;
        self.model(l)?.prime(&v)
    }

    /// Speak `text` with voice `name`. PCM (24 kHz mono f32) is streamed to `sink`; return false to stop.
    pub fn speak(&mut self, text: &str, name: &str, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        let segments = text::route(text);
        let mut stop = false;
        for seg in segments {
            if stop { break; }
            let l = if self.has_lang(seg.lang) { seg.lang } else if seg.lang == Lang::Hi { Lang::En } else { Lang::Hi };
            let kind = if l == seg.lang { seg.kind } else if l == Lang::En { Kind::English } else { Kind::Hindi };
            let voice = self.voice(name, kind)?;
            let temperature = self.temperature.unwrap_or(match l { Lang::En => 0.3, Lang::Hi => 0.5 });
            let m = self.model(l)?;
            let seed = std::env::var("AWAAZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let opt = Options { temperature, eos_threshold: m.default_eos(), seed, ..Default::default() };
            m.synth(&seg.text, &voice, &opt, &mut |pcm| { let go = sink(pcm); if !go { stop = true; } go })?;
            // short natural pause between sentences
            if !stop { stop = !sink(&vec![0.0; pocket::SAMPLE_RATE as usize / 8]); }
        }
        Ok(())
    }
}

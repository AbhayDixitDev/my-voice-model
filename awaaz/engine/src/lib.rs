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
use text::Lang;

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

    fn voice_path(&self, name: &str, l: Lang) -> PathBuf { self.voices_dir.join(format!("{name}.{}.voice", l.dir())) }

    pub fn voices(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.voices_dir).into_iter().flatten().flatten()
            .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".wav")).map(|n| n.split('.').next().unwrap_or(n).to_string()))
            .collect();
        v.retain(|n| !n.is_empty());
        v.sort();
        v.dedup();
        v
    }

    /// Save a reference recording as voice `name` (the WAV is kept; per-language encodings are cached lazily).
    pub fn add_voice(&mut self, name: &str, wav_path: &Path) -> Result<()> {
        std::fs::create_dir_all(&self.voices_dir)?;
        let pcm = wav::trim_silence(&wav::read_mono_24k(wav_path)?);
        if pcm.len() < pocket::SAMPLE_RATE as usize * 2 { bail!("recording is too short (need 3-10 seconds of speech)"); }
        wav::write_pcm16(&self.voices_dir.join(format!("{name}.wav")), &pcm)?;
        for l in [Lang::En, Lang::Hi] {
            let _ = std::fs::remove_file(self.voice_path(name, l));
            let _ = std::fs::remove_file(self.voices_dir.join(format!("{name}.{}.wav", l.dir())));
        }
        Ok(())
    }

    fn voice(&mut self, name: &str, l: Lang) -> Result<Voice> {
        let p = self.voice_path(name, l);
        if let Ok(v) = Voice::load(&p) { return Ok(v); }
        // a language-specific reference (name.hindi.wav) wins over the shared one (name.wav)
        let specific = self.voices_dir.join(format!("{name}.{}.wav", l.dir()));
        let src = if specific.exists() { specific } else { self.voices_dir.join(format!("{name}.wav")) };
        let pcm = wav::read_mono_24k(&src)?;
        // 3-10 s works best; long prompts only add memory and time
        let pcm = &pcm[..pcm.len().min(10 * pocket::SAMPLE_RATE as usize)];
        let v = self.model(l)?.encode_voice(pcm)?;
        v.save(&p)?;
        Ok(v)
    }

    /// Speak `text` with voice `name`. PCM (24 kHz mono f32) is streamed to `sink`; return false to stop.
    pub fn speak(&mut self, text: &str, name: &str, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
        let segments = text::route(text);
        let mut stop = false;
        for seg in segments {
            if stop { break; }
            let l = if self.has_lang(seg.lang) { seg.lang } else if seg.lang == Lang::Hi { Lang::En } else { Lang::Hi };
            let voice = self.voice(name, l)?;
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

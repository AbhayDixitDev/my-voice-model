//! First-run model download from Hugging Face (pinned revisions, size-checked).

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::path::Path;

struct Bundle { dir: &'static str, base: &'static str }

const HINDI: Bundle = Bundle {
    dir: "hindi",
    base: "https://huggingface.co/saryps-labs/pocket-tts-hindi/resolve/6bff9c1e776bb90c68dd05c2467c62d1ecdf1b51/onnx",
};
const ENGLISH: Bundle = Bundle {
    dir: "english",
    base: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/58a6d00cf13d239b6748cb0769f35c580a8f606c/onnx/english_2026-04",
};

/// (file, bytes) per bundle; the encoder is only needed to create new voices.
const CORE: &[(&str, &str, u64)] = &[
    ("hindi", "bundle.json", 648),
    ("hindi", "tokenizer.model", 329_232),
    ("hindi", "bos_before_voice.npy", 4_224),
    ("hindi", "text_conditioner.onnx", 16_388_310),
    ("hindi", "flow_lm_flow_int8.onnx", 9_935_594),
    ("hindi", "mimi_decoder_int8.onnx", 22_616_918),
    ("hindi", "flow_lm_main_int8.onnx", 151_449_987),
    ("english", "bundle.json", 24_381),
    ("english", "tokenizer.model", 59_339),
    ("english", "bos_before_voice.npy", 4_224),
    ("english", "text_conditioner.onnx", 16_388_344),
    ("english", "flow_lm_flow_int8.onnx", 9_962_530),
    ("english", "mimi_decoder_int8.onnx", 22_684_077),
    ("english", "flow_lm_main_int8.onnx", 76_341_079),
];
const ENCODER: &[(&str, &str, u64)] = &[
    ("hindi", "mimi_encoder.onnx", 39_259_746),
    ("english", "mimi_encoder.onnx", 39_768_446),
];

fn have(models: &Path, set: &[(&str, &str, u64)]) -> bool {
    set.iter().all(|(d, f, n)| std::fs::metadata(models.join(d).join(f)).map(|m| m.len() == *n).unwrap_or(false))
}

pub fn models_ready(models: &Path) -> bool { have(models, CORE) }
pub fn encoder_ready(models: &Path) -> bool { have(models, ENCODER) }

/// Download the core files (or, with `encoder`, the voice encoders). `progress(done, total)` in bytes.
pub fn download_models(models: &Path, encoder: bool, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    let set = if encoder { ENCODER } else { CORE };
    let total: u64 = set.iter().map(|x| x.2).sum();
    let mut done = 0u64;
    let agent = ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs(20)).build();
    for (dir, file, size) in set {
        let dst = models.join(dir).join(file);
        if std::fs::metadata(&dst).map(|m| m.len() == *size).unwrap_or(false) {
            done += size; progress(done, total); continue;
        }
        std::fs::create_dir_all(dst.parent().unwrap())?;
        let base = if *dir == "hindi" { HINDI.base } else { ENGLISH.base };
        let _ = (HINDI.dir, ENGLISH.dir);
        let url = format!("{base}/{file}");
        let resp = agent.get(&url).call().with_context(|| format!("download {file}"))?;
        let mut r = resp.into_reader();
        let part = dst.with_extension("part");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut buf = vec![0u8; 256 * 1024];
        let mut got = 0u64;
        let mut last_report = 0u64;
        loop {
            let n = r.read(&mut buf)?;
            if n == 0 { break; }
            w.write_all(&buf[..n])?;
            got += n as u64;
            if got - last_report > 2 << 20 { last_report = got; progress(done + got, total); }
        }
        w.flush()?;
        drop(w);
        if got != *size { let _ = std::fs::remove_file(&part); bail!("{file}: size mismatch ({got} != {size}), dobara try karo"); }
        std::fs::rename(&part, &dst)?;
        done += size;
        progress(done, total);
    }
    Ok(())
}

//! Desktop test CLI for the Awaaz engine.
//!   awaaz --models DIR --voices DIR add-voice NAME ref.wav
//!   awaaz --models DIR --voices DIR say NAME "text" out.wav [--threads N] [--fast] [--temp T]
//!   awaaz route "text"          (show how text is split / transliterated)

use anyhow::{bail, Result};
use awaaz::{text, Engine, MemoryMode};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |flag: &str| -> Option<String> {
        let i = args.iter().position(|a| a == flag)?;
        args.remove(i);
        if i < args.len() { Some(args.remove(i)) } else { None }
    };
    let models = PathBuf::from(take("--models").unwrap_or_else(|| "models".into()));
    let voices = PathBuf::from(take("--voices").unwrap_or_else(|| "voices".into()));
    let threads: usize = take("--threads").map(|t| t.parse().unwrap()).unwrap_or(4);
    let temp: Option<f32> = take("--temp").map(|t| t.parse().unwrap());
    let fast = if let Some(i) = args.iter().position(|a| a == "--fast") { args.remove(i); true } else { false };
    text::load_dictionary(&models.join("text").join("cmudict.txt"));

    match args.first().map(String::as_str) {
        Some("route") => {
            for s in text::route(&args[1..].join(" ")) { println!("[{:?}] {}", s.lang, s.text); }
        }
        Some("add-voice") if args.len() == 3 => {
            let mut e = Engine::new(&models, &voices, threads);
            e.add_voice(&args[1], &PathBuf::from(&args[2]))?;
            println!("voice '{}' saved", args[1]);
        }
        Some("say") if args.len() == 4 => {
            let t0 = Instant::now();
            let mut e = Engine::new(&models, &voices, threads);
            if fast { e.mode = MemoryMode::Fast; }
            if let Some(t) = temp { e.temperature = Some(t); }
            let mut pcm: Vec<f32> = Vec::new();
            let mut first: Option<f64> = None;
            e.speak(&args[2], &args[1], &mut |b| {
                if first.is_none() { first = Some(t0.elapsed().as_secs_f64()); }
                pcm.extend_from_slice(b);
                true
            })?;
            let took = t0.elapsed().as_secs_f64();
            awaaz::wav::write_pcm16(&PathBuf::from(&args[3]), &pcm)?;
            let dur = pcm.len() as f64 / 24000.0;
            println!("audio {dur:.1}s  total {took:.1}s (incl. model load)  first audio {:.2}s  RTF {:.2}x",
                     first.unwrap_or(0.0), took / dur.max(0.01));
        }
        _ => bail!("usage: awaaz [--models DIR] [--voices DIR] (add-voice NAME WAV | say NAME TEXT OUT.wav | route TEXT)"),
    }
    Ok(())
}

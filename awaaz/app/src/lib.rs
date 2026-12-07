//! Awaaz app: Slint UI + on-device engine. Same code for Windows/Linux desktop and Android.

use anyhow::{anyhow, bail, Context, Result};
use awaaz::{text::Kind, Engine, MemoryMode};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

slint::include_modules!();

mod audio;
mod download;
#[cfg(target_os = "android")]
mod android;

const DICT: &str = include_str!("../assets/cmudict.txt");
/// Built-in voice: reference clips + pre-computed embeddings (so the encoder isn't needed).
const BUILTIN: &[(&str, &[u8])] = &[
    ("Abhay.hindi.wav", include_bytes!("../assets/voices/Abhay.hindi.wav")),
    ("Abhay.english.wav", include_bytes!("../assets/voices/Abhay.english.wav")),
    ("Abhay.hindi.voice", include_bytes!("../assets/voices/Abhay.hindi.voice")),
    ("Abhay.english.voice", include_bytes!("../assets/voices/Abhay.english.voice")),
];

enum Cmd {
    Speak { text: String, voice: String },
    Save,
    Download,
    Record { name: String, kind: Kind, clean: bool },
    LowRam(bool),
    /// Load the model + voice ahead of time so the first "Bolo" starts at once.
    Warm { voice: String },
    SlotInfo { name: String },
}

struct Paths { models: PathBuf, voices: PathBuf, output: PathBuf, data: PathBuf }

/// Seconds of speech recorded for a new voice (the models use up to ~12 s).
const RECORD_SECS: f32 = 12.0;

/// The kind of text spoken last (remembered so the right model is warmed at start-up).
fn last_kind(data: &Path) -> Kind {
    std::fs::read_to_string(data.join("last_kind")).ok().and_then(|s| Kind::from_slot(s.trim())).unwrap_or(Kind::Hinglish)
}

fn slot_info(engine: &Engine, name: &str) -> String {
    if name.is_empty() || !engine.voices().iter().any(|v| v == name) { return String::new(); }
    let parts: Vec<String> = engine.slots(name).iter()
        .map(|(k, have)| format!("{} {}", match k { Kind::English => "English", Kind::Hindi => "हिंदी", Kind::Hinglish => "Hinglish" }, if *have { "✓" } else { "–" }))
        .collect();
    format!("'{name}' ke recordings: {}", parts.join(" · "))
}

fn install_builtin(voices: &Path) {
    let _ = std::fs::create_dir_all(voices);
    for (name, bytes) in BUILTIN {
        let p = voices.join(name);
        if !p.exists() { let _ = std::fs::write(&p, bytes); }
    }
}

/// Run the app. `data_dir` is private app storage; `output_dir` is where saved WAVs go.
pub fn run(data_dir: PathBuf, output_dir: PathBuf) -> Result<()> {
    let paths = Paths { models: data_dir.join("models"), voices: data_dir.join("voices"), output: output_dir, data: data_dir.clone() };
    install_builtin(&paths.voices);
    awaaz::text::load_dictionary_static(DICT);

    let ui = AppWindow::new()?;
    if cfg!(target_os = "android") { ui.set_top_inset(30.0); }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 4);
    let ready = download::models_ready(&paths.models);
    ui.set_models_ready(ready);
    if !ready { ui.set_status("Pehle models download karo (sirf ek baar).".into()); }

    let voices_list = Engine::new(&paths.models, &paths.voices, threads).voices();
    let model: Vec<slint::SharedString> = voices_list.iter().map(|v| v.into()).collect();
    ui.set_voices(slint::ModelRc::new(slint::VecModel::from(model)));

    let (tx, rx) = mpsc::channel::<Cmd>();
    let cancel = Arc::new(AtomicBool::new(false));
    let player = audio::Player::new();

    // worker thread: owns the engine (models stay loaded between requests)
    {
        let weak = ui.as_weak();
        let cancel = cancel.clone();
        let player = player.clone();
        std::thread::Builder::new().name("awaaz-worker".into()).stack_size(8 << 20).spawn(move || {
            worker(rx, weak, cancel, player, paths, threads);
        })?;
    }

    let voice_name = {
        let ui = ui.as_weak();
        move || -> String {
            let ui = ui.unwrap();
            let i = ui.get_voice_index().max(0) as usize;
            { use slint::Model; ui.get_voices().row_data(i) }.map(|s| s.to_string()).unwrap_or_else(|| "Abhay".into())
        }
    };
    {
        let tx = tx.clone(); let ui_w = ui.as_weak(); let cancel = cancel.clone(); let vn = voice_name.clone();
        ui.on_speak(move || {
            let ui = ui_w.unwrap();
            cancel.store(false, Ordering::SeqCst);
            let _ = tx.send(Cmd::Speak { text: ui.get_text().to_string(), voice: vn() });
        });
    }
    {
        let cancel = cancel.clone(); let player = player.clone();
        ui.on_stop(move || { cancel.store(true, Ordering::SeqCst); player.stop(); });
    }
    { let tx = tx.clone(); ui.on_save(move || { let _ = tx.send(Cmd::Save); }); }
    { let tx = tx.clone(); ui.on_download(move || { let _ = tx.send(Cmd::Download); }); }
    { let tx = tx.clone(); ui.on_low_ram_changed(move |b| { let _ = tx.send(Cmd::LowRam(b)); }); }
    {
        let tx = tx.clone(); let ui_w = ui.as_weak();
        ui.on_record_voice(move || {
            let ui = ui_w.unwrap();
            let name: String = ui.get_new_voice_name().chars().filter(|c| c.is_alphanumeric() || *c == '_').collect();
            if name.is_empty() { ui.set_status("Pehle nayi awaaz ka naam likho.".into()); return; }
            #[cfg(target_os = "android")]
            if !android::ensure_record_permission() {
                ui.set_status("Mic permission do, phir dobara Record dabao.".into());
                return;
            }
            let kind = Kind::ALL[ui.get_rec_kind().clamp(0, 2) as usize];
            let _ = tx.send(Cmd::Record { name, kind, clean: ui.get_noise_clean() });
        });
    }
    {
        let tx = tx.clone();
        ui.on_new_name_edited(move |t| {
            let name: String = t.chars().filter(|c| c.is_alphanumeric() || *c == '_').collect();
            let _ = tx.send(Cmd::SlotInfo { name });
        });
    }
    { let tx = tx.clone(); let vn = voice_name.clone(); ui.on_voice_changed(move |_| { let _ = tx.send(Cmd::Warm { voice: vn() }); }); }
    // warm the engine right away (model + voice), so the first "Bolo" has no load wait
    if ready { let _ = tx.send(Cmd::Warm { voice: voice_name() }); }
    // smoke test hook: AWAAZ_AUTOSPEAK="text" speaks once at start-up (used by CI / local checks)
    if let Ok(t) = std::env::var("AWAAZ_AUTOSPEAK") {
        ui.set_text(t.into());
        let ui_w = ui.as_weak();
        slint::Timer::single_shot(std::time::Duration::from_millis(500), move || {
            if let Some(ui) = ui_w.upgrade() { ui.invoke_speak(); }
        });
    }
    ui.run()?;
    Ok(())
}

fn set_ui(weak: &slint::Weak<AppWindow>, f: impl FnOnce(&AppWindow) + Send + 'static) {
    let _ = weak.upgrade_in_event_loop(move |ui| f(&ui));
}

fn status(weak: &slint::Weak<AppWindow>, s: impl Into<String>) {
    let s = s.into();
    set_ui(weak, move |ui| ui.set_status(s.into()));
}

fn worker(rx: mpsc::Receiver<Cmd>, weak: slint::Weak<AppWindow>, cancel: Arc<AtomicBool>,
          player: audio::Player, paths: Paths, threads: usize) {
    let mut engine = Engine::new(&paths.models, &paths.voices, threads);
    let mut last: Vec<f32> = Vec::new();
    while let Ok(cmd) = rx.recv() {
        let r: Result<()> = (|| match cmd {
            Cmd::LowRam(low) => {
                engine.mode = if low { MemoryMode::Low } else { MemoryMode::Fast };
                if low { engine.unload(); }
                status(&weak, if low { "Kam RAM mode: ON" } else { "Fast mode: dono models memory mein rahenge" });
                Ok(())
            }
            Cmd::Download => {
                set_ui(&weak, |ui| { ui.set_busy(true); ui.set_progress(0.0); });
                let w = weak.clone();
                let res = download::download_models(&paths.models, false, &mut |done, total| {
                    let p = done as f32 / total.max(1) as f32;
                    let msg = format!("Download: {} / {} MB", done >> 20, total >> 20);
                    set_ui(&w, move |ui| { ui.set_progress(p); ui.set_status(msg.into()); });
                });
                set_ui(&weak, |ui| { ui.set_busy(false); ui.set_progress(-1.0); });
                res?;
                set_ui(&weak, |ui| { ui.set_models_ready(true); ui.set_status("Ready! Text likho aur Bolo dabao.".into()); });
                let _ = engine.warm("Abhay", last_kind(&paths.data));
                Ok(())
            }
            Cmd::Warm { voice } => {
                // best effort: a failure here just means the first Bolo loads as before
                let t = Instant::now();
                if engine.warm(&voice, last_kind(&paths.data)).is_ok() {
                    eprintln!("warm: {voice} ready in {:.1}s", t.elapsed().as_secs_f32());
                }
                Ok(())
            }
            Cmd::SlotInfo { name } => {
                let info = slot_info(&engine, &name);
                set_ui(&weak, move |ui| ui.set_slot_info(info.into()));
                Ok(())
            }
            Cmd::Speak { text, voice } => {
                if text.trim().is_empty() { return Ok(()); }
                if let Some(seg) = awaaz::text::route(&text).last() {
                    let _ = std::fs::write(paths.data.join("last_kind"), seg.kind.slot());
                }
                set_ui(&weak, |ui| { ui.set_busy(true); ui.set_has_audio(false); ui.set_detail("".into()); });
                status(&weak, "Awaaz ban rahi hai...");
                last.clear();
                player.start();
                let t0 = Instant::now();
                let mut first_at: Option<f32> = None;
                let w = weak.clone();
                let res = engine.speak(&text, &voice, &mut |pcm| {
                    if cancel.load(Ordering::SeqCst) { return false; }
                    if first_at.is_none() {
                        first_at = Some(t0.elapsed().as_secs_f32());
                        set_ui(&w, |ui| { ui.set_playing(true); ui.set_status("Bol raha hai...".into()); });
                    }
                    last.extend_from_slice(pcm);
                    player.push(pcm);
                    true
                });
                let took = t0.elapsed().as_secs_f32();
                let dur = last.len() as f32 / 24_000.0;
                player.finish();
                let cancelled = cancel.load(Ordering::SeqCst);
                let detail = format!("{:.1}s audio · {:.1}s mein bani · pehli awaaz {:.1}s · RAM {}",
                                     dur, took, first_at.unwrap_or(0.0), audio::rss_text());
                let has = !last.is_empty();
                if let Ok(log) = std::env::var("AWAAZ_LOG") {
                    let _ = std::fs::write(&log, format!("{detail}
error: {:?}
", res.as_ref().err()));
                    let _ = awaaz::wav::write_pcm16(&std::path::PathBuf::from(format!("{log}.wav")), &last);
                }
                set_ui(&weak, move |ui| { ui.set_busy(false); ui.set_has_audio(has); ui.set_detail(detail.into()); });
                res?;
                if !cancelled {
                    // wait for playback to drain, then clear the "playing" state
                    let w = weak.clone(); let p = player.clone();
                    std::thread::spawn(move || {
                        while p.is_playing() { std::thread::sleep(std::time::Duration::from_millis(100)); }
                        set_ui(&w, |ui| { ui.set_playing(false); ui.set_status("Ho gaya. Save dabake WAV rakh sakte ho.".into()); });
                    });
                } else {
                    set_ui(&weak, |ui| { ui.set_playing(false); ui.set_status("Roka gaya.".into()); });
                }
                Ok(())
            }
            Cmd::Save => {
                if last.is_empty() { bail!("pehle kuch bulwao"); }
                std::fs::create_dir_all(&paths.output).ok();
                let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
                let p = paths.output.join(format!("awaaz_{ts}.wav"));
                awaaz::wav::write_pcm16(&p, &last).with_context(|| format!("save {}", p.display()))?;
                status(&weak, format!("Save ho gaya: {}", p.display()));
                Ok(())
            }
            Cmd::Record { name, kind, clean } => {
                // the encoder is only needed for new voices: fetch it now if missing
                if !download::encoder_ready(&paths.models) {
                    status(&weak, "Nayi awaaz ke liye encoder download ho raha hai (~75 MB)...");
                    download::download_models(&paths.models, true, &mut |_, _| {})?;
                }
                set_ui(&weak, |ui| { ui.set_recording(true); ui.set_rec_progress(0.0); });
                status(&weak, format!("Recording... {} second tak screen wala sentence padhte raho.", RECORD_SECS as u32));
                // progress bar while the mic runs
                let done = Arc::new(AtomicBool::new(false));
                {
                    let (w, done) = (weak.clone(), done.clone());
                    std::thread::spawn(move || {
                        let t = Instant::now();
                        while !done.load(Ordering::SeqCst) {
                            let p = t.elapsed().as_secs_f32() / RECORD_SECS;
                            set_ui(&w, move |ui| ui.set_rec_progress(p));
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                    });
                }
                let rec = audio::record(RECORD_SECS);
                done.store(true, Ordering::SeqCst);
                set_ui(&weak, |ui| ui.set_recording(false));
                let (pcm, sr) = rec?;
                let pcm24 = awaaz::wav::resample(&pcm, sr, 24_000);
                let peak = pcm24.iter().fold(0f32, |m, v| m.max(v.abs()));
                if peak < 0.02 { bail!("mic se awaaz nahi aayi, dobara try karo"); }
                if clean { status(&weak, "Noise hata rahe hain..."); }
                let pcm24: Vec<f32> = pcm24.iter().map(|v| v * (0.7 / peak)).collect();
                let tmp = paths.voices.join(".recording.wav");
                awaaz::wav::write_pcm16(&tmp, &pcm24)?;
                let added = engine.add_voice_for(&name, &tmp, Some(kind), clean);
                let _ = std::fs::remove_file(&tmp);
                added?;
                status(&weak, "Awaaz taiyaar ho rahi hai...");
                let _ = engine.warm(&name, kind); // encode now, so the next Bolo is instant
                let list = engine.voices();
                let idx = list.iter().position(|v| *v == name).unwrap_or(0) as i32;
                let info = slot_info(&engine, &name);
                let missing: Vec<&str> = engine.slots(&name).iter().filter(|(_, h)| !h)
                    .map(|(k, _)| match k { Kind::English => "English", Kind::Hindi => "हिंदी", Kind::Hinglish => "Hinglish" }).collect();
                set_ui(&weak, move |ui| {
                    let m: Vec<slint::SharedString> = list.iter().map(|v| v.into()).collect();
                    ui.set_voices(slint::ModelRc::new(slint::VecModel::from(m)));
                    ui.set_voice_index(idx);
                    ui.set_slot_info(info.into());
                    let next = if missing.is_empty() { "Ab Bolo dabao.".to_string() }
                               else { format!("Behtar result ke liye {} bhi record karo.", missing.join(", ")) };
                    ui.set_status(format!("'{}' ki recording save ho gayi. {next}", ui.get_new_voice_name()).into());
                });
                Ok(())
            }
        })();
        if let Err(e) = r {
            let msg = format!("Error: {e:#}");
            set_ui(&weak, move |ui| { ui.set_busy(false); ui.set_playing(false); ui.set_recording(false); ui.set_progress(-1.0); ui.set_status(msg.into()); });
        }
    }
}

#[allow(dead_code)]
fn _unused(_: VecDeque<u8>, _: Mutex<()>) -> Result<()> { Err(anyhow!("")) }

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: slint::android::AndroidApp) {
    android::main(app);
}

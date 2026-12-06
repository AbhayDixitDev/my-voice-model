//! Audio out (streaming playback) and in (voice recording) with cpal.
//! The output stream lives on its own thread (cpal streams are not Send everywhere) and only
//! exists while something is playing, so an idle app holds no audio resources.

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const SRC_RATE: f64 = 24_000.0;

struct Inner {
    buf: Mutex<VecDeque<f32>>,
    wake: Condvar,
    active: AtomicBool,   // a session is running (stream should exist)
    finished: AtomicBool, // producer is done; stop when buffer drains
    rate: Mutex<f64>,     // device rate
    rs: Mutex<(f64, f32)>, // resampler state: position, last sample
}

#[derive(Clone)]
pub struct Player(Arc<Inner>);

impl Player {
    pub fn new() -> Self {
        let inner = Arc::new(Inner {
            buf: Mutex::new(VecDeque::new()), wake: Condvar::new(),
            active: AtomicBool::new(false), finished: AtomicBool::new(false),
            rate: Mutex::new(48_000.0), rs: Mutex::new((0.0, 0.0)),
        });
        let i2 = inner.clone();
        std::thread::Builder::new().name("awaaz-audio".into()).spawn(move || audio_thread(i2)).ok();
        Player(inner)
    }

    /// Begin a new playback session (clears anything queued).
    pub fn start(&self) {
        self.0.buf.lock().unwrap().clear();
        *self.0.rs.lock().unwrap() = (0.0, 0.0);
        self.0.finished.store(false, Ordering::SeqCst);
        self.0.active.store(true, Ordering::SeqCst);
        self.0.wake.notify_all();
    }

    /// Queue 24 kHz PCM (resampled to the device rate on the way in).
    pub fn push(&self, pcm: &[f32]) {
        let rate = *self.0.rate.lock().unwrap();
        let step = SRC_RATE / rate;
        let mut rs = self.0.rs.lock().unwrap();
        let (mut pos, mut last) = *rs;
        if pcm.is_empty() { return; }
        let mut out = Vec::with_capacity((pcm.len() as f64 / step) as usize + 2);
        // continuous linear interpolation: index -1 is the previous chunk's last sample
        let at = |i: isize| if i < 0 { last } else { pcm[i as usize] };
        let end = (pcm.len() - 1) as f64;
        while pos <= end {
            let i = pos.floor() as isize;
            let f = (pos - i as f64) as f32;
            let (a, b) = (at(i), at((i + 1).min(end as isize)));
            out.push(a + (b - a) * f);
            pos += step;
        }
        pos -= pcm.len() as f64;
        last = pcm[pcm.len() - 1];
        *rs = (pos, last);
        let mut b = self.0.buf.lock().unwrap();
        b.extend(out);
    }

    pub fn finish(&self) { self.0.finished.store(true, Ordering::SeqCst); }

    pub fn stop(&self) {
        self.0.buf.lock().unwrap().clear();
        self.0.finished.store(true, Ordering::SeqCst);
        self.0.active.store(false, Ordering::SeqCst);
    }

    pub fn is_playing(&self) -> bool { self.0.active.load(Ordering::SeqCst) }
}

fn audio_thread(inner: Arc<Inner>) {
    loop {
        {
            let mut g = inner.buf.lock().unwrap();
            while !inner.active.load(Ordering::SeqCst) { g = inner.wake.wait(g).unwrap(); }
        }
        if let Err(e) = play_session(&inner) {
            eprintln!("audio: {e:#}");
            inner.active.store(false, Ordering::SeqCst);
        }
    }
}

fn play_session(inner: &Arc<Inner>) -> Result<()> {
    let host = cpal::default_host();
    let dev = host.default_output_device().ok_or_else(|| anyhow!("no audio output"))?;
    let cfg = dev.default_output_config()?;
    let ch = cfg.channels() as usize;
    *inner.rate.lock().unwrap() = cfg.sample_rate() as f64;
    let src = inner.clone();
    let next = move || -> f32 { src.buf.lock().unwrap().pop_front().unwrap_or(0.0) };
    let err = |e| eprintln!("audio stream: {e}");
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_output_stream(cfg.config(), move |out: &mut [f32], _| {
            for frame in out.chunks_mut(ch) { let s = next(); frame.fill(s); }
        }, err, None)?,
        cpal::SampleFormat::I16 => dev.build_output_stream(cfg.config(), move |out: &mut [i16], _| {
            for frame in out.chunks_mut(ch) { let s = (next().clamp(-1.0, 1.0) * 32767.0) as i16; frame.fill(s); }
        }, err, None)?,
        f => return Err(anyhow!("unsupported output format {f:?}")),
    };
    stream.play()?;
    loop {
        std::thread::sleep(Duration::from_millis(40));
        if !inner.active.load(Ordering::SeqCst) { break; }
        if inner.finished.load(Ordering::SeqCst) && inner.buf.lock().unwrap().is_empty() {
            std::thread::sleep(Duration::from_millis(150)); // let the device drain
            break;
        }
    }
    drop(stream);
    inner.active.store(false, Ordering::SeqCst);
    Ok(())
}

/// Record `secs` seconds from the default microphone. Returns mono PCM and its sample rate.
pub fn record(secs: f32) -> Result<(Vec<f32>, u32)> {
    let host = cpal::default_host();
    let dev = host.default_input_device().ok_or_else(|| anyhow!("mic nahi mila"))?;
    let cfg = dev.default_input_config()?;
    let ch = cfg.channels() as usize;
    let sr = cfg.sample_rate();
    let want = (secs * sr as f32) as usize;
    let data = Arc::new(Mutex::new(Vec::<f32>::with_capacity(want)));
    let d2 = data.clone();
    let err = |e| eprintln!("mic: {e}");
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_input_stream(cfg.config(), move |x: &[f32], _| {
            let mut d = d2.lock().unwrap();
            for f in x.chunks(ch) { d.push(f.iter().sum::<f32>() / ch as f32); }
        }, err, None)?,
        cpal::SampleFormat::I16 => dev.build_input_stream(cfg.config(), move |x: &[i16], _| {
            let mut d = d2.lock().unwrap();
            for f in x.chunks(ch) { d.push(f.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / ch as f32); }
        }, err, None)?,
        f => return Err(anyhow!("unsupported mic format {f:?}")),
    };
    stream.play()?;
    let start = std::time::Instant::now();
    while data.lock().unwrap().len() < want && start.elapsed().as_secs_f32() < secs + 3.0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    drop(stream);
    let mut v = std::mem::take(&mut *data.lock().unwrap());
    v.truncate(want);
    Ok((v, sr))
}

/// Current and peak resident memory, for the status line.
pub fn rss_text() -> String {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let get = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        return format!("{} MB (peak {} MB)", get("VmRSS:") / 1024, get("VmHWM:") / 1024);
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb); }
        return format!("{} MB (peak {} MB)", c.WorkingSetSize >> 20, c.PeakWorkingSetSize >> 20);
    }
    #[allow(unreachable_code)]
    String::new()
}

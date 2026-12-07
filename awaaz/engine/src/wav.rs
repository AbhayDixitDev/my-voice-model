//! WAV in/out (hound) with simple resampling to 24 kHz mono.

use anyhow::Result;
use std::path::Path;

pub fn read_mono_24k(path: &Path) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path)?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = raw.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    let mut out = resample(&mono, spec.sample_rate, 24_000);
    let peak = out.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 { for v in &mut out { *v /= peak; } }
    Ok(out)
}

/// Linear-interpolation resampler (good enough for a voice prompt).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() { return x.to_vec(); }
    let n = (x.len() as u64 * to as u64 / from as u64) as usize;
    let step = from as f64 / to as f64;
    (0..n).map(|i| {
        let p = i as f64 * step;
        let j = p as usize;
        let f = (p - j as f64) as f32;
        let a = x[j.min(x.len() - 1)];
        let b = x[(j + 1).min(x.len() - 1)];
        a + (b - a) * f
    }).collect()
}

pub fn write_pcm16(path: &Path, pcm: &[f32]) -> Result<()> {
    let spec = hound::WavSpec { channels: 1, sample_rate: 24_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in pcm { w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?; }
    w.finalize()?;
    Ok(())
}

/// Clean a voice recording (24 kHz mono) for cloning:
/// 80 Hz high-pass (rumble, handling noise) -> RNNoise neural noise suppression -> loudness
/// normalised to about -20 dBFS speech level with a -1 dBFS peak ceiling.
/// A noisy reference is the main reason a clone sounds unlike the speaker: the model copies
/// the room and the mic hiss along with the voice.
pub fn denoise(x: &[f32]) -> Vec<f32> {
    use nnnoiseless::DenoiseState;
    if x.is_empty() { return Vec::new(); }
    // one-pole high-pass at ~80 Hz
    let a = (-2.0 * std::f32::consts::PI * 80.0 / 24_000.0).exp();
    let (mut px, mut py) = (0f32, 0f32);
    let hp: Vec<f32> = x.iter().map(|&v| { let y = a * (py + v - px); px = v; py = y; y }).collect();

    // RNNoise works on 480-sample frames at 48 kHz, in 16-bit sample units
    let up: Vec<f32> = resample(&hp, 24_000, 48_000).into_iter().map(|v| v * 32767.0).collect();
    let n = DenoiseState::FRAME_SIZE;
    let mut st = DenoiseState::new();
    let mut out = Vec::with_capacity(up.len() + n);
    let mut frame_out = vec![0f32; n];
    let mut first = true;
    for chunk in up.chunks(n) {
        let mut frame = chunk.to_vec();
        frame.resize(n, 0.0);
        st.process_frame(&mut frame_out, &frame);
        if first { first = false; continue; } // the first frame is the model warming up
        out.extend_from_slice(&frame_out);
    }
    out.truncate(up.len());
    let clean: Vec<f32> = resample(&out, 48_000, 24_000).into_iter().map(|v| v / 32767.0).collect();
    normalise(&clean)
}

/// Speech level to about -20 dBFS (RMS of the louder frames), peak capped at -1 dBFS.
pub fn normalise(x: &[f32]) -> Vec<f32> {
    let f = 480;
    let mut rms: Vec<f32> = x.chunks(f).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
    rms.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let top = &rms[..(rms.len() / 3).max(1)];
    let level = top.iter().sum::<f32>() / top.len() as f32;
    if level < 1e-5 { return x.to_vec(); }
    let mut g = 0.1 / level; // -20 dBFS
    let peak = x.iter().fold(0f32, |m, v| m.max(v.abs())) * g;
    if peak > 0.89 { g *= 0.89 / peak; }
    x.iter().map(|v| v * g).collect()
}

/// Cut leading/trailing silence (20 ms frames below -40 dBFS RMS), keeping 150 ms of margin.
pub fn trim_silence(x: &[f32]) -> Vec<f32> {
    let f = 480; // 20 ms at 24 kHz
    let loud = |c: &[f32]| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt() > 0.01;
    let frames: Vec<bool> = x.chunks(f).map(loud).collect();
    let (Some(a), Some(b)) = (frames.iter().position(|&l| l), frames.iter().rposition(|&l| l)) else { return x.to_vec() };
    let s = (a * f).saturating_sub(3600);
    let e = ((b + 1) * f + 3600).min(x.len());
    x[s..e].to_vec()
}

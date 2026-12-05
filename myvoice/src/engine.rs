//! Speech engines. All of them keep the model loaded between requests.
//!
//! * `Native` — omnivoice.cpp (`omnivoice-tts --stream-by-line`), ggml on Vulkan (Intel/NVIDIA/AMD) or CPU.
//! * `Torch`  — the PyTorch OmniVoice worker (`engines/cuda_worker.py`), NVIDIA CUDA in fp16.

use crate::Config;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const SAMPLE_RATE: u32 = 24000;

pub trait Tts: Send {
    fn speak(&mut self, text: &str, steps: u32) -> Result<Vec<u8>, String>;
}

fn hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

/// Put a child in a kill-on-close job so engines never outlive myvoice (Ctrl+C, crash, etc).
fn tie_to_us(child: &Child) {
    #[cfg(windows)]
    unsafe {
        use std::os::windows::io::AsRawHandle;
        use std::sync::OnceLock;
        use windows_sys::Win32::System::JobObjects::*;
        static JOB: OnceLock<usize> = OnceLock::new();
        let job = *JOB.get_or_init(|| {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(h, JobObjectExtendedLimitInformation, &info as *const _ as _,
                                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32);
            h as usize
        });
        AssignProcessToJobObject(job as _, child.as_raw_handle() as _);
    }
    let _ = child;
}

/// Limit a child process to the first `threads` logical CPUs (0 = no limit).
fn limit_cpus(child: &Child, threads: u32) {
    #[cfg(windows)]
    if threads > 0 && threads < 64 {
        use std::os::windows::io::AsRawHandle;
        let mask: usize = (1usize << threads) - 1;
        unsafe { windows_sys::Win32::System::Threading::SetProcessAffinityMask(child.as_raw_handle() as _, mask) };
    }
    let _ = (child, threads);
}

pub fn wav_bytes(pcm: &[u8]) -> Vec<u8> {
    let len = pcm.len() as u32;
    let mut w = Vec::with_capacity(44 + pcm.len());
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // mono
    w.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    w.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&len.to_le_bytes());
    w.extend_from_slice(pcm);
    w
}

// ------------------------------------------------------------------ native (ggml)

pub struct Native {
    child: Child,
    stdin: ChildStdin,
    raw: Arc<Mutex<Vec<u8>>>,
    done: Receiver<Result<(), String>>,
    steps: u32,
    backend: String,
    cfg: Config,
    base: PathBuf,
}

impl Native {
    /// `backend` is ggml's backend name: "CPU", "Vulkan0", "Vulkan1", ...
    pub fn start(cfg: &Config, base: &Path, backend: &str, steps: u32) -> Result<Native, String> {
        let mut cmd = Command::new(&cfg.native_exe);
        cmd.args(["--model", &cfg.model, "--codec", &cfg.codec,
                  "--ref-wav", &crate::resolve(base, &cfg.ref_wav).to_string_lossy(),
                  "--ref-text", &crate::resolve(base, &cfg.ref_text).to_string_lossy(),
                  "--lang", if cfg.language == "Auto" { "None" } else { &cfg.language },
                  "--steps", &steps.to_string(),
                  "--stream-by-line", "-o", "-"])
            // Device pick: expose only the chosen Vulkan GPU (verified), or none at all for CPU.
            // (GGML_BACKEND=VulkanN is not honoured by this build and silently falls back to device 0.)
            .env("GGML_VK_VISIBLE_DEVICES", backend.strip_prefix("Vulkan").unwrap_or("99"))
            .env_remove("GGML_BACKEND")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = hidden(&mut cmd).spawn().map_err(|e| format!("cannot start {}: {e}", cfg.native_exe))?;
        tie_to_us(&child);
        if backend == "CPU" { limit_cpus(&child, cfg.threads); }

        let raw = Arc::new(Mutex::new(Vec::new()));
        let mut out: ChildStdout = child.stdout.take().unwrap();
        let raw2 = raw.clone();
        std::thread::spawn(move || {
            let mut buf = [0u8; 65536];
            while let Ok(n) = out.read(&mut buf) {
                if n == 0 { break; }
                raw2.lock().unwrap().extend_from_slice(&buf[..n]);
            }
        });

        let (tx, rx) = channel();
        let (ready_tx, ready_rx) = channel();
        let err = child.stderr.take().unwrap();
        std::thread::spawn(move || {
            let mut last = String::new();
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if line.contains("[WAV-Stream] stdout") { let _ = ready_tx.send(Ok(())); }
                else if line.contains("[TTS-Stream] Done") { let _ = tx.send(Ok(())); }
                else if line.to_lowercase().contains("error") || line.contains("FATAL") { last = line.clone(); }
            }
            let msg = format!("engine stopped{}", if last.is_empty() { String::new() } else { format!(": {last}") });
            let _ = ready_tx.send(Err(msg.clone()));
            let _ = tx.send(Err(msg));
        });

        match ready_rx.recv_timeout(Duration::from_secs(180)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => { let _ = child.kill(); return Err("engine did not load in 180 s".into()); }
        }
        let stdin = child.stdin.take().unwrap();
        Ok(Native { child, stdin, raw, done: rx, steps, backend: backend.to_string(), cfg: cfg.clone(), base: base.to_path_buf() })
    }

    /// Strip the streaming WAV headers ggml writes at each line boundary, keep raw PCM.
    fn take_pcm(&self) -> Vec<u8> {
        // wait until stdout has been quiet for 40 ms (stderr "Done" can overtake the last PCM chunk)
        let mut last = usize::MAX;
        loop {
            let n = self.raw.lock().unwrap().len();
            if n == last { break; }
            last = n;
            std::thread::sleep(Duration::from_millis(40));
        }
        let raw = std::mem::take(&mut *self.raw.lock().unwrap());
        let mut pcm = Vec::with_capacity(raw.len());
        let mut i = 0;
        while i < raw.len() {
            if raw[i..].starts_with(b"RIFF") && raw.len() >= i + 44 && &raw[i + 8..i + 12] == b"WAVE" {
                // walk chunks to the start of "data"
                let mut j = i + 12;
                while j + 8 <= raw.len() && &raw[j..j + 4] != b"data" {
                    let sz = u32::from_le_bytes(raw[j + 4..j + 8].try_into().unwrap()) as usize;
                    j += 8 + sz;
                }
                i = (j + 8).min(raw.len());
                continue;
            }
            pcm.push(raw[i]);
            i += 1;
        }
        if pcm.len() % 2 == 1 { pcm.pop(); }
        pcm
    }
}

impl Tts for Native {
    fn speak(&mut self, text: &str, steps: u32) -> Result<Vec<u8>, String> {
        if steps != self.steps {
            // --steps is fixed per process: restart with the new quality setting
            let _ = self.child.kill();
            *self = Native::start(&self.cfg, &self.base, &self.backend.clone(), steps)?;
        }
        let _ = self.take_pcm(); // drop the stream-open header and anything stale
        let line = text.replace(['\r', '\n'], " ");
        self.stdin.write_all(format!("{}\n", line.trim()).as_bytes()).map_err(|e| format!("engine write: {e}"))?;
        self.stdin.flush().map_err(|e| e.to_string())?;
        match self.done.recv_timeout(Duration::from_secs(900)) {
            Ok(Ok(())) => Ok(wav_bytes(&self.take_pcm())),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("synthesis timed out".into()),
        }
    }
}

impl Drop for Native {
    fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); }
}

// ------------------------------------------------------------------ torch (CUDA)

pub struct Torch {
    child: Child,
    stdin: ChildStdin,
    out: BufReader<ChildStdout>,
    tmp: PathBuf,
}

impl Torch {
    pub fn start(cfg: &Config, base: &Path, device: &str) -> Result<Torch, String> {
        let worker = crate::resolve(base, &cfg.cuda_worker);
        let mut cmd = Command::new(&cfg.python);
        cmd.args(["-I", "-X", "utf8"]).arg(&worker)
            .args(["--model", &cfg.torch_model,
                   "--ref-wav", &crate::resolve(base, &cfg.ref_wav).to_string_lossy(),
                   "--ref-text", &crate::resolve(base, &cfg.ref_text).to_string_lossy(),
                   "--device", device, "--threads", &cfg.threads.to_string(), "--lang", &cfg.language])
            .env("HF_HUB_OFFLINE", "1")
            .env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = hidden(&mut cmd).spawn().map_err(|e| format!("cannot start python {}: {e}", cfg.python))?;
        tie_to_us(&child);
        let stdin = child.stdin.take().unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        let t = Instant::now();
        out.read_line(&mut line).map_err(|e| e.to_string())?;
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|_| "CUDA worker failed to load (out of GPU memory?)".to_string())?;
        if v["ready"] != true { return Err(format!("CUDA worker: {line}")); }
        eprintln!("cuda worker ready in {:.1}s on {}", t.elapsed().as_secs_f32(), v["gpu"].as_str().unwrap_or(device));
        let tmp = std::env::temp_dir().join(format!("myvoice-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).ok();
        Ok(Torch { child, stdin, out, tmp })
    }
}

impl Tts for Torch {
    fn speak(&mut self, text: &str, steps: u32) -> Result<Vec<u8>, String> {
        let path = self.tmp.join("out.wav");
        let req = serde_json::json!({"text": text, "steps": steps, "out": path.to_string_lossy()});
        writeln!(self.stdin, "{req}").map_err(|e| format!("worker write: {e}"))?;
        self.stdin.flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        if self.out.read_line(&mut line).map_err(|e| e.to_string())? == 0 { return Err("CUDA worker exited".into()); }
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if v["ok"] != true { return Err(v["error"].as_str().unwrap_or("synthesis failed").to_string()); }
        let wav = std::fs::read(&path).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&path);
        Ok(wav)
    }
}

impl Drop for Torch {
    fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); }
}

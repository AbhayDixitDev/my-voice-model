//! myvoice — text in, Abhay's voice out.
//!
//!   myvoice say "Hello" [-o out.wav] [--play]   one-shot (uses a running server if there is one)
//!   myvoice serve [--host 0.0.0.0] [--port 5050] web app + HTTP API, model kept loaded
//!   myvoice mcp                                 MCP stdio server so AI agents can call `speak`
//!   myvoice devices                             show hardware and available backends
//!   myvoice bench                               time every backend, remember the fastest for `auto`
//!
//! Common flags: --backend auto|cuda|vulkan:N|cpu  --steps 8|16|32  --threads N

mod engine;
mod hw;
mod pwa;

use engine::{Native, Torch, Tts};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

const INDEX_HTML: &str = include_str!("index.html");
const BENCH_TEXT: &str = "Hello, this is my own voice model. It converts text into speech very quickly.";

#[derive(Deserialize, Serialize, Clone)]
#[serde(default)]
pub struct Config {
    /// auto | cuda | vulkan:N | cpu
    pub backend: String,
    /// MaskGIT steps: 8 fastest, 16 balanced, 32 best
    pub steps: u32,
    /// CPU threads for the cpu backend (0 = all)
    pub threads: u32,
    pub language: String,
    pub native_exe: String,
    pub model: String,
    pub codec: String,
    pub python: String,
    pub torch_model: String,
    pub cuda_worker: String,
    pub ref_wav: String,
    pub ref_text: String,
    pub port: u16,
    pub host: String,
    pub out_dir: String,
}

impl Default for Config {
    fn default() -> Self {
        let la = std::env::var("LOCALAPPDATA").unwrap_or_default();
        Config {
            backend: "auto".into(),
            steps: 16,
            threads: 0,
            language: "English".into(),
            native_exe: format!(r"{la}\Programs\VoiceStudio\resources\bin\omnivoice-tts-windows-x86_64.exe"),
            model: r"E:\VoiceStudio_data\models\omnivoice-base-Q8_0.gguf".into(),
            codec: r"E:\VoiceStudio_data\models\omnivoice-tokenizer-Q8_0.gguf".into(),
            python: r"E:\VoiceStudio\project\.venv\Scripts\python.exe".into(),
            torch_model: r"E:\VoiceStudio\models\models--k2-fsa--OmniVoice\snapshots\c5fdb5ccb189668d56333f77ba2629f4cd7535f4".into(),
            cuda_worker: r"engines\cuda_worker.py".into(),
            ref_wav: r"reference\alt_1_669.wav".into(),
            ref_text: r"reference\alt_1_669.txt".into(),
            port: 5050,
            host: "127.0.0.1".into(),
            out_dir: "outputs".into(),
        }
    }
}

#[derive(Deserialize, Serialize, Clone)]
struct BenchRow {
    id: String,
    label: String,
    ms: Option<u64>,
}

fn die(msg: &str) -> ! {
    eprintln!("myvoice: {msg}");
    std::process::exit(1)
}

pub fn resolve(base: &Path, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() { pb } else { base.join(pb) }
}

/// myvoice.json is looked up next to the exe, then its parents (so it works from target\release).
fn find_base() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let mut dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    for _ in 0..4 {
        if dir.join("myvoice.json").exists() { return dir; }
        if !dir.pop() { break; }
    }
    std::env::current_dir().unwrap_or_default()
}

fn load_config(base: &Path) -> Config {
    let mut c: Config = match std::fs::read_to_string(base.join("myvoice.json")) {
        Ok(t) => serde_json::from_str(&t).unwrap_or_else(|e| die(&format!("myvoice.json: {e}"))),
        Err(_) => Config::default(),
    };
    // portable configs use %LOCALAPPDATA% etc.
    for p in [&mut c.native_exe, &mut c.model, &mut c.codec, &mut c.python, &mut c.torch_model] {
        *p = expand_env(p);
    }
    c
}

/// Expand Windows-style %VAR% references.
fn expand_env(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('%') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        match after.find('%') {
            Some(j) => {
                let name = &after[..j];
                match std::env::var(name) { Ok(v) => out.push_str(&v), Err(_) => { out.push('%'); out.push_str(name); out.push('%'); } }
                rest = &after[j + 1..];
            }
            None => { out.push_str(&rest[i..]); rest = ""; }
        }
    }
    out.push_str(rest);
    out
}

fn save_config(base: &Path, cfg: &Config) {
    let _ = std::fs::write(base.join("myvoice.json"), serde_json::to_string_pretty(cfg).unwrap());
}

fn load_bench(base: &Path) -> Vec<BenchRow> {
    std::fs::read_to_string(base.join("bench.json")).ok()
        .and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

// ---------------------------------------------------------------- backends

struct Backend {
    id: String,
    label: String,
    available: bool,
}

fn backends(cfg: &Config, hw: &hw::Hardware) -> Vec<Backend> {
    let mut v = vec![Backend { id: "auto".into(), label: "Auto (fastest on this PC)".into(), available: true }];
    let torch_ok = Path::new(&cfg.python).exists() && Path::new(&cfg.torch_model).exists();
    let nvidia = hw.gpus.iter().find(|g| g.name.to_lowercase().contains("nvidia")).map(|g| g.name.clone());
    v.push(Backend {
        id: "cuda".into(),
        label: format!("{} · CUDA", nvidia.clone().unwrap_or_else(|| "NVIDIA GPU".into())),
        available: hw.cuda && torch_ok,
    });
    for (i, name) in hw.vulkan.iter().enumerate() {
        v.push(Backend { id: format!("vulkan:{i}"), label: format!("{name} · Vulkan"), available: true });
    }
    v.push(Backend { id: "cpu".into(), label: format!("CPU · {}", if hw.cpu.is_empty() { "processor".into() } else { hw.cpu.clone() }), available: true });
    v
}

/// Resolve "auto" to a concrete backend: fastest benchmark result, else best guess.
fn resolve_backend(cfg: &Config, hw: &hw::Hardware, bench: &[BenchRow]) -> String {
    if cfg.backend != "auto" { return cfg.backend.clone(); }
    let avail = backends(cfg, hw);
    let ok = |id: &str| avail.iter().any(|b| b.id == id && b.available);
    if let Some(best) = bench.iter().filter(|r| r.ms.is_some() && ok(&r.id)).min_by_key(|r| r.ms.unwrap()) {
        return best.id.clone();
    }
    // PyTorch fp16 needs ~3 GB of VRAM; on smaller cards it thrashes and ggml/Vulkan wins (measured on MX550 2 GB)
    let big_nvidia = hw.gpus.iter().any(|g| g.name.to_lowercase().contains("nvidia") && g.vram_mb >= 4000);
    if ok("cuda") && big_nvidia { return "cuda".into(); }
    // prefer a discrete GPU over the integrated one
    let pick = hw.vulkan.iter().position(|n| { let n = n.to_lowercase(); n.contains("nvidia") || n.contains("radeon rx") || n.contains("arc") })
        .or(if hw.vulkan.is_empty() { None } else { Some(0) });
    pick.map(|i| format!("vulkan:{i}")).unwrap_or_else(|| "cpu".into())
}

fn label_of(cfg: &Config, hw: &hw::Hardware, id: &str) -> String {
    backends(cfg, hw).into_iter().find(|b| b.id == id).map(|b| b.label).unwrap_or_else(|| id.to_string())
}

fn start_engine(cfg: &Config, base: &Path, id: &str) -> Result<Box<dyn Tts>, String> {
    if id == "cuda" { return Ok(Box::new(Torch::start(cfg, base, "cuda")?)); }
    let ggml = match id.strip_prefix("vulkan:") {
        Some(n) => format!("Vulkan{n}"),
        None if id == "cpu" => "CPU".to_string(),
        None => return Err(format!("unknown backend '{id}' (use auto, cuda, vulkan:N or cpu)")),
    };
    Ok(Box::new(Native::start(cfg, base, &ggml, cfg.steps)?))
}

// ---------------------------------------------------------------- shared state

struct App {
    base: PathBuf,
    cfg: RwLock<Config>,
    hw: hw::Hardware,
    engine: Mutex<Option<Box<dyn Tts>>>,
    active: RwLock<String>,
    ready: AtomicBool,
    error: RwLock<Option<String>>,
}

impl App {
    fn new(base: PathBuf, cfg: Config) -> Arc<App> {
        let hw = hw::detect(&cfg.native_exe, &cfg.model, &cfg.codec);
        Arc::new(App { base, cfg: RwLock::new(cfg), hw, engine: Mutex::new(None),
                       active: RwLock::new(String::new()), ready: AtomicBool::new(false), error: RwLock::new(None) })
    }

    /// (Re)start the engine for the current settings. Holds the engine lock while loading,
    /// so requests that arrive meanwhile simply wait for it.
    fn restart(self: &Arc<App>) {
        let mut slot = self.engine.lock().unwrap();
        *slot = None; // free GPU memory before loading the next engine
        self.ready.store(false, Ordering::SeqCst);
        let cfg = self.cfg.read().unwrap().clone();
        let id = resolve_backend(&cfg, &self.hw, &load_bench(&self.base));
        *self.active.write().unwrap() = id.clone();
        let t = Instant::now();
        eprintln!("loading {} ...", label_of(&cfg, &self.hw, &id));
        match start_engine(&cfg, &self.base, &id) {
            Ok(e) => {
                *slot = Some(e);
                *self.error.write().unwrap() = None;
                self.ready.store(true, Ordering::SeqCst);
                eprintln!("ready in {:.1}s", t.elapsed().as_secs_f32());
            }
            Err(e) => { eprintln!("engine error: {e}"); *self.error.write().unwrap() = Some(e); }
        }
    }

    fn speak(&self, text: &str, steps: Option<u32>) -> Result<Vec<u8>, String> {
        let steps = steps.unwrap_or(self.cfg.read().unwrap().steps).clamp(4, 64);
        let mut slot = self.engine.lock().unwrap();
        match slot.as_mut() {
            Some(e) => e.speak(text, steps),
            None => Err(self.error.read().unwrap().clone().unwrap_or_else(|| "engine not loaded".into())),
        }
    }

    fn system(&self) -> Value {
        let cfg = self.cfg.read().unwrap().clone();
        let active = self.active.read().unwrap().clone();
        json!({
            "hardware": self.hw,
            "backends": backends(&cfg, &self.hw).iter().map(|b| json!({"id": b.id, "label": b.label, "available": b.available})).collect::<Vec<_>>(),
            "settings": {"backend": cfg.backend, "steps": cfg.steps, "threads": cfg.threads, "language": cfg.language},
            "engine": {"id": active, "label": label_of(&cfg, &self.hw, &active), "ready": self.ready.load(Ordering::SeqCst),
                       "error": *self.error.read().unwrap()},
            "bench": load_bench(&self.base),
        })
    }

    /// Time every available backend on the same sentence (model already loaded, 16 steps).
    fn bench(self: &Arc<App>) -> Vec<BenchRow> {
        let mut slot = self.engine.lock().unwrap();
        *slot = None;
        self.ready.store(false, Ordering::SeqCst);
        let mut cfg = self.cfg.read().unwrap().clone();
        cfg.steps = 16;
        let mut rows = Vec::new();
        for b in backends(&cfg, &self.hw).into_iter().filter(|b| b.id != "auto" && b.available) {
            eprint!("bench {:<45} ", b.label);
            let ms = start_engine(&cfg, &self.base, &b.id).and_then(|mut e| {
                e.speak("Hi.", 16)?; // warm-up: shader compile / CUDA kernels
                let t = Instant::now();
                e.speak(BENCH_TEXT, 16)?;
                Ok(t.elapsed().as_millis() as u64)
            });
            match &ms { Ok(m) => eprintln!("{:.1}s", *m as f32 / 1000.0), Err(e) => eprintln!("failed: {e}") }
            rows.push(BenchRow { id: b.id, label: b.label, ms: ms.ok() });
        }
        let _ = std::fs::write(self.base.join("bench.json"), serde_json::to_string_pretty(&rows).unwrap());
        drop(slot);
        let me = self.clone();
        std::thread::spawn(move || me.restart());
        rows
    }
}

// ---------------------------------------------------------------- output helpers

fn save(out_dir: &Path, wav: &[u8], name: Option<&str>) -> PathBuf {
    let path = match name {
        Some(n) => PathBuf::from(n),
        None => {
            std::fs::create_dir_all(out_dir).ok();
            let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
            out_dir.join(format!("myvoice-{ts}.wav"))
        }
    };
    std::fs::write(&path, wav).unwrap_or_else(|e| die(&format!("write {}: {e}", path.display())));
    std::fs::canonicalize(&path).unwrap_or(path)
}

fn play(path: &Path) {
    #[cfg(windows)]
    {
        let p = path.display().to_string();
        let p = p.strip_prefix(r"\\?\").unwrap_or(&p).replace('\'', "''");
        let ps = format!("(New-Object Media.SoundPlayer '{p}').PlaySync()");
        let _ = std::process::Command::new("powershell").args(["-NoProfile", "-Command", &ps]).status();
    }
}

// ---------------------------------------------------------------- CLI

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let base = find_base();
    let mut cfg = load_config(&base);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let Some(p) = flag("--port") { cfg.port = p.parse().unwrap_or(cfg.port); }
    if let Some(h) = flag("--host") { cfg.host = h; }
    if let Some(s) = flag("--steps") { cfg.steps = s.parse().unwrap_or(cfg.steps); }
    if let Some(d) = flag("--backend").or(flag("--device")) { cfg.backend = d; }
    if let Some(t) = flag("--threads") { cfg.threads = t.parse().unwrap_or(cfg.threads); }
    if let Some(l) = flag("--lang") { cfg.language = l; }
    let out_dir = resolve(&base, &cfg.out_dir);

    match args.first().map(String::as_str) {
        Some("say") => {
            const VALUED: [&str; 8] = ["-o", "--port", "--host", "--steps", "--backend", "--device", "--threads", "--lang"];
            let mut words = Vec::new();
            let mut it = args.iter().skip(1);
            while let Some(a) = it.next() {
                if VALUED.contains(&a.as_str()) { it.next(); } else if !a.starts_with("--") { words.push(a.clone()); }
            }
            let mut text = words.join(" ");
            if text.trim().is_empty() || text == "-" {
                text.clear();
                std::io::stdin().read_to_string(&mut text).ok();
            }
            if text.trim().is_empty() { die("no text. usage: myvoice say \"hello\" [-o out.wav] [--play]"); }
            let t = Instant::now();
            // Prefer a warm `myvoice serve`; otherwise load an engine just for this call.
            let wav = match ureq::post(&format!("http://127.0.0.1:{}/v1/audio/speech", cfg.port))
                .timeout(Duration::from_secs(900))
                .send_json(json!({"input": text, "steps": cfg.steps}))
            {
                Ok(r) => { let mut b = Vec::new(); r.into_reader().read_to_end(&mut b).ok(); b }
                Err(ureq::Error::Status(_, r)) => die(&r.into_string().unwrap_or_default()),
                Err(_) => {
                    let app = App::new(base.clone(), cfg.clone());
                    app.restart();
                    app.speak(&text, None).unwrap_or_else(|e| die(&e))
                }
            };
            let path = save(&out_dir, &wav, flag("-o").as_deref());
            eprintln!("{:.1}s -> {}", t.elapsed().as_secs_f32(), path.display());
            println!("{}", path.display());
            if args.iter().any(|a| a == "--play") { play(&path); }
        }
        Some("serve") => serve(base, cfg, args.iter().any(|a| a == "--open")),
        // double-clicked: run the app and open its window
        None => serve(base, cfg, true),
        Some("mcp") => mcp(base, cfg),
        Some("devices") => {
            let app = App::new(base.clone(), cfg.clone());
            let h = &app.hw;
            println!("CPU     {} ({} cores / {} threads), {} GB RAM", h.cpu, h.cores, h.threads, h.ram_gb);
            for g in &h.gpus { println!("GPU     {} {}", g.name, if g.vram_mb > 0 { format!("({} MB)", g.vram_mb) } else { String::new() }); }
            println!("\nbackends (use with --backend):");
            for b in backends(&cfg, h) { println!("  {:<10} {}{}", b.id, b.label, if b.available { "" } else { "  [not available]" }); }
            println!("\nauto -> {}", resolve_backend(&cfg, h, &load_bench(&base)));
        }
        Some("bench") => {
            let app = App::new(base.clone(), cfg.clone());
            let rows = app.bench();
            if let Some(b) = rows.iter().filter(|r| r.ms.is_some()).min_by_key(|r| r.ms.unwrap()) {
                println!("fastest: {} ({:.1}s). 'auto' will use it.", b.label, b.ms.unwrap() as f32 / 1000.0);
            }
        }
        _ => eprintln!(
"myvoice — text to speech in your own voice

  myvoice say \"text\" [-o out.wav] [--play]
  myvoice serve [--host 0.0.0.0] [--port 5050]     web app at http://127.0.0.1:5050
  myvoice mcp                                     MCP server for AI agents
  myvoice devices                                 hardware + backends
  myvoice bench                                   find the fastest backend

  --backend auto|cuda|vulkan:N|cpu   --steps 8|16|32   --threads N   --lang English|Hindi

Settings live in myvoice.json (the web app's Settings panel edits it)."),
    }
}

// ---------------------------------------------------------------- HTTP server

fn serve(base: PathBuf, cfg: Config, open: bool) {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let local = format!("http://127.0.0.1:{}", cfg.port);
    let server = match tiny_http::Server::http(&addr) {
        Ok(s) => s,
        Err(_) if open && healthy(&local) => { open_browser(&local); return; } // already running
        Err(e) => die(&format!("bind {addr}: {e}")),
    };
    if open { open_browser(&local); }
    if cfg.host == "0.0.0.0" {
        for u in lan_urls(cfg.port) { eprintln!("phone (same Wi-Fi): {u}"); }
    }
    let app = App::new(base, cfg);
    { let a = app.clone(); std::thread::spawn(move || a.restart()); }
    ctrlc::set_handler(|| std::process::exit(0)).ok(); // children are killed by Drop / job exit
    eprintln!("myvoice: open http://{addr}  (API: POST /v1/audio/speech, GET /say?text=)");

    for mut req in server.incoming_requests() {
        let app = app.clone();
        std::thread::spawn(move || {
            let url = req.url().to_string();
            let (path, query) = url.split_once('?').unwrap_or((&url, ""));
            let method = req.method().clone();
            let mut body = String::new();
            if method == tiny_http::Method::Post { req.as_reader().read_to_string(&mut body).ok(); }
            let hdr = |k: &str, v: &str| tiny_http::Header::from_bytes(k, v).unwrap();
            let js = |code: u16, v: Value| tiny_http::Response::from_string(v.to_string()).with_status_code(code)
                .with_header(hdr("Content-Type", "application/json"));

            let speech = |text: String, steps: Option<u32>| {
                if text.trim().is_empty() { return js(400, json!({"error": "empty text"})); }
                let t = Instant::now();
                match app.speak(&text, steps) {
                    Ok(wav) => {
                        eprintln!("[{:.1}s] {}", t.elapsed().as_secs_f32(), text.chars().take(70).collect::<String>());
                        tiny_http::Response::from_data(wav).with_header(hdr("Content-Type", "audio/wav"))
                    }
                    Err(e) => js(502, json!({"error": e})),
                }
            };

            use tiny_http::Method::*;
            let resp = match (&method, path) {
                (Get, "/") | (Get, "/index.html") => tiny_http::Response::from_string(INDEX_HTML)
                    .with_header(hdr("Content-Type", "text/html; charset=utf-8")),
                (Get, "/manifest.json") => tiny_http::Response::from_string(pwa::MANIFEST)
                    .with_header(hdr("Content-Type", "application/manifest+json")),
                (Get, "/icon.svg") => tiny_http::Response::from_string(pwa::ICON)
                    .with_header(hdr("Content-Type", "image/svg+xml")),
                (Get, "/sw.js") => tiny_http::Response::from_string(pwa::SERVICE_WORKER)
                    .with_header(hdr("Content-Type", "application/javascript")),
                (Get, "/api/lan") => {
                    let c = app.cfg.read().unwrap();
                    js(200, json!({"urls": lan_urls(c.port), "lan": c.host == "0.0.0.0"}))
                }
                (Get, "/health") => js(200, json!({"status": "ok", "ready": app.ready.load(Ordering::SeqCst)})),
                (Get, "/api/system") => js(200, app.system()),
                (Get, "/say") => {
                    let q = parse_query(query);
                    speech(q.get("text").cloned().unwrap_or_default(), q.get("steps").and_then(|s| s.parse().ok()))
                }
                (Post, "/v1/audio/speech") | (Post, "/say") => {
                    let v: Value = serde_json::from_str(&body).unwrap_or(json!({"input": body}));
                    let t = v["input"].as_str().or(v["text"].as_str()).unwrap_or("").to_string();
                    speech(t, v["steps"].as_u64().map(|s| s as u32))
                }
                (Post, "/api/settings") => {
                    let v: Value = serde_json::from_str(&body).unwrap_or(json!({}));
                    let mut c = app.cfg.read().unwrap().clone();
                    if let Some(b) = v["backend"].as_str() { c.backend = b.to_string(); }
                    if let Some(s) = v["steps"].as_u64() { c.steps = (s as u32).clamp(4, 64); }
                    if let Some(t) = v["threads"].as_u64() { c.threads = t as u32; }
                    if let Some(l) = v["language"].as_str() { c.language = l.to_string(); }
                    if !backends(&c, &app.hw).iter().any(|b| b.id == c.backend && b.available) {
                        js(400, json!({"error": format!("backend '{}' is not available here", c.backend)}))
                    } else {
                        save_config(&app.base, &c);
                        *app.cfg.write().unwrap() = c;
                        let a = app.clone();
                        std::thread::spawn(move || a.restart());
                        js(200, json!({"ok": true}))
                    }
                }
                (Post, "/api/bench") => {
                    let rows = app.bench();
                    let best = rows.iter().filter(|r| r.ms.is_some()).min_by_key(|r| r.ms.unwrap()).map(|r| r.label.clone());
                    js(200, json!({"bench": rows, "best": best}))
                }
                (Options, _) => js(204, json!({})),
                _ => js(404, json!({"error": "not found"})),
            };
            let _ = req.respond(resp
                .with_header(hdr("Access-Control-Allow-Origin", "*"))
                .with_header(hdr("Access-Control-Allow-Headers", "Content-Type")));
        });
    }
}

fn healthy(url: &str) -> bool {
    ureq::get(&format!("{url}/health")).timeout(Duration::from_millis(800)).call().is_ok()
}

/// Addresses a phone on the same Wi-Fi can use (only meaningful with --host 0.0.0.0).
fn lan_urls(port: u16) -> Vec<String> {
    // the OS picks the outbound interface for a UDP "connection"; no packet is sent
    let mut v = Vec::new();
    if let Ok(s) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if s.connect("8.8.8.8:80").is_ok() {
            if let Ok(a) = s.local_addr() { v.push(format!("http://{}:{port}", a.ip())); }
        }
    }
    v
}

fn open_browser(url: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // app window (no tabs/address bar) in Edge if present, else the default browser
        let edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";
        if Path::new(edge).exists() {
            let _ = std::process::Command::new(edge).arg(format!("--app={url}")).spawn();
        } else {
            let _ = std::process::Command::new("cmd").args(["/C", "start", "", url]).creation_flags(0x0800_0000).spawn();
        }
    }
}

fn parse_query(q: &str) -> std::collections::HashMap<String, String> {
    q.split('&').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), url_decode(v))).collect()
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match u8::from_str_radix(&s[i + 1..i + 3], 16) {
                Ok(v) => { out.push(v); i += 2; }
                Err(_) => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------------------------------------------------------------- MCP (stdio, JSON-RPC 2.0)

fn mcp(base: PathBuf, cfg: Config) {
    let out_dir = resolve(&base, &cfg.out_dir);
    let port = cfg.port;
    let mut local: Option<Arc<App>> = None; // only if no `myvoice serve` is running
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
        let id = msg.get("id").cloned();
        let result = match msg["method"].as_str().unwrap_or("") {
            "initialize" => Some(json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "myvoice", "version": env!("CARGO_PKG_VERSION")}
            })),
            "tools/list" => Some(json!({"tools": [{
                "name": "speak",
                "description": "Convert text to speech in Abhay Dixit's own cloned voice. Returns the path of a 24 kHz WAV file.",
                "inputSchema": {"type": "object", "properties": {
                    "text": {"type": "string", "description": "What to say"},
                    "play": {"type": "boolean", "description": "Also play it on the speakers", "default": false},
                    "quality": {"type": "string", "enum": ["fastest", "balanced", "best"], "default": "balanced"}
                }, "required": ["text"]}
            }]})),
            "tools/call" => {
                let a = &msg["params"]["arguments"];
                let text = a["text"].as_str().unwrap_or("").to_string();
                let steps = match a["quality"].as_str() { Some("fastest") => 8, Some("best") => 32, _ => 16 };
                let wav = match ureq::post(&format!("http://127.0.0.1:{port}/v1/audio/speech"))
                    .timeout(Duration::from_secs(900)).send_json(json!({"input": text, "steps": steps}))
                {
                    Ok(r) => { let mut b = Vec::new(); r.into_reader().read_to_end(&mut b).ok(); Ok(b) }
                    Err(ureq::Error::Status(_, r)) => Err(r.into_string().unwrap_or_default()),
                    Err(_) => {
                        let app = local.get_or_insert_with(|| { let a = App::new(base.clone(), cfg.clone()); a.restart(); a });
                        app.speak(&text, Some(steps))
                    }
                };
                Some(match wav {
                    Ok(w) => {
                        let p = save(&out_dir, &w, None);
                        if a["play"].as_bool() == Some(true) { play(&p); }
                        json!({"content": [{"type": "text", "text": format!("Saved speech to {}", p.display())}]})
                    }
                    Err(e) => json!({"content": [{"type": "text", "text": e}], "isError": true}),
                })
            }
            "ping" => Some(json!({})),
            _ => None,
        };
        if let Some(id) = id {
            let reply = match result {
                Some(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
                None => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "method not found"}}),
            };
            writeln!(stdout, "{reply}").ok();
            stdout.flush().ok();
        }
    }
}

# My Voice Model: progress

_Last updated: 2026-12-05_

## Goal

Type text and get speech in Abhay Dixit's own voice. It should be fast, run offline on this laptop, and work from Windows, a phone, and AI agents (MCP).

## Done

| # | Item | Status |
|---|---|---|
| 1 | Moved OpenWhispr recordings from `C:\…\open-whispr\audio` to `E:\OpenWhispr\audio`. A junction at the old path keeps OpenWhispr working with no setting change. All 105 files checked byte-for-byte. | ✅ |
| 2 | Researched the approach. VoiceStudio (github.com/debpalash/VoiceStudio) uses **k2-fsa/OmniVoice**, a zero-shot cloning model: a 3–10 s clean reference clip plus its transcript makes a voice, with no training needed. | ✅ |
| 3 | `build_voice_model.py` scores all recordings (SNR, clipping, speech density), keeps 70 of 105, cuts the best 9 s reference clips, and writes an LJSpeech dataset for a future fine-tune. The dataset stays local and git-ignored. | ✅ |
| 4 | Transcribed the reference clips with the faster-whisper large-v3-turbo model already in VoiceStudio. | ✅ |
| 5 | **`myvoice` Rust app** (1.2 MB exe): CLI, HTTP API (OpenAI-compatible), web/phone UI, MCP server, hardware detection, benchmark. | ✅ |
| 6 | Multiple backends with automatic choice. The user can override it in the UI, with flags, or in `myvoice.json`. | ✅ |
| 7 | Installable phone app (PWA) served by the laptop over Wi-Fi. | ✅ (not yet tried on a phone) |
| 8 | Private GitHub repo under AbhayDixitDev with a repo-only git identity. | ✅ |
| 9 | Hindi + English mixed speech: Devanagari mix gave 16.7 s of audio in 24 s, Roman Hinglish 15.3 s in 18.6 s (samples `05`, `06`). | ✅ |
| 10 | UI redesign: bright light theme by default, grey dark mode with a toggle, teal accent, no purple. | ✅ |
| 11 | Windows installer (`scripts/install-windows.ps1`): Start-menu and desktop shortcuts, optional phone access with a firewall rule, and an uninstaller. | ✅ written, waiting on the local install test |
| 12 | Android app (`android/`): native wrapper around the web UI, asks for the laptop link on first run, accepts "Share → My Voice" from any app. | ✅ written; the APK is built by CI |
| 13 | **Build pipeline** (`.github/workflows/build.yml`): every push builds the Windows zip and the Android APK. A `v*` tag publishes both to GitHub Releases. | 🔄 first run in progress |

## Working on now

- Watching the first CI run. Then fixing any Android or Windows build errors, because Java and the Android SDK aren't on the laptop and CI is the first real build.
- Testing the Windows package and installer on the laptop.
- After CI is green: tag `v0.1.0` so the APK and zip can be downloaded from GitHub Releases.

## Plan

| Phase | What | Status |
|---|---|---|
| 1 | Voice from existing recordings, zero-shot clone | ✅ |
| 2 | Fast Rust app: CLI, API, MCP, auto device choice | ✅ |
| 3 | Installable apps: Windows installer, Android APK, PWA; CI pipeline | 🔄 |
| 4 | Better voice: record a clean 10–15 s reference in a quiet room (English plus some Hindi), A/B it against the current one | ⏳ needs a recording from Abhay |
| 5 | Faster long text: split into sentences and stream audio, so the first words play within ~2–3 s | ⏳ |
| 6 | Optional fine-tune on `dataset/` (F5-TTS / XTTS) if zero-shot similarity isn't enough | ⏳ |
| 7 | Optional: an HTTPS tunnel so the phone works away from home Wi-Fi | ⏳ |

## Install (once CI is green)

**Windows:** download `MyVoice-windows-x64.zip` from the GitHub Actions artifact or Release, unzip it, then right-click `install-windows.ps1` and choose **Run with PowerShell**. Add `-Phone` to allow phone access. VoiceStudio and its OmniVoice model must already be installed.

**Android:** download `MyVoice-android.apk` and install it, allowing "install unknown apps". Open it and paste the laptop link from the desktop app's **Use on your phone** card. Long-press Back to change the link later.

## Speed (this laptop: i5-1335U, 16 GB, Intel Iris Xe + NVIDIA MX550 2 GB)

The same sentence was used each time (~6 s of audio), at 16 steps ("Balanced"), with the model already loaded:

| Backend | Time | Notes |
|---|---|---|
| **NVIDIA MX550 · Vulkan (ggml)** | **~8 s** | Fastest, and what `auto` picks here |
| Intel Iris Xe · Vulkan | ~75 s | Works, but slow |
| CPU only (ggml) | ~247 s | Last resort |
| NVIDIA · CUDA (PyTorch fp16) | did not finish | 2 GB of VRAM is too small, so it thrashes. `auto` uses CUDA only on GPUs with 4 GB or more, or when `myvoice bench` shows it's faster |

Things that made it faster:

- The model stays loaded (`--stream-by-line` mode), so loading isn't paid on every request.
- Steps can be changed: 8 is fastest, 16 balanced, 32 best.
- **Device-pick bug fixed:** `GGML_BACKEND=Vulkan1` was ignored and silently ran on the iGPU (50 s). The app now uses `GGML_VK_VISIBLE_DEVICES`, which brought it to 7.7 s.

## How to use

```powershell
# Windows app: double-click, or
.\myvoice\target\release\myvoice.exe                 # starts the engine and opens the app window
.\myvoice\target\release\myvoice.exe say "Namaste, ye meri awaaz hai" --play
.\myvoice\target\release\myvoice.exe devices         # hardware + backends
.\myvoice\target\release\myvoice.exe bench           # time every backend; auto uses the fastest
```

**Phone:** run `myvoice serve --host 0.0.0.0` and connect the phone to the same Wi-Fi. Open the link shown in the app's "Use on your phone" card, then choose **Add to Home screen**.

> The model (~1 GB) runs on the laptop, and the phone is the remote control. Running OmniVoice on the phone itself would be far too slow.

**AI agents (MCP):**

```bash
claude mcp add myvoice -- "C:\Users\abhay.dixit_pabbly\Desktop\My Voice Model\myvoice\target\release\myvoice.exe" mcp
```

This gives one tool, `speak(text, play?, quality?)`, which saves a WAV file and returns its path. It uses the running server if there is one, and otherwise loads the engine itself.

**HTTP API:**

```
POST /v1/audio/speech  {"input": "...", "steps": 16}  -> audio/wav
GET  /say?text=...                                     -> audio/wav
GET  /api/system                                       -> hardware, backends, settings, benchmark
POST /api/settings     {"backend","steps","threads","language"}
POST /api/bench
```

## Settings: `myvoice.json`

| Key | Values |
|---|---|
| `backend` | `auto`, `cuda`, `vulkan:0` (Intel), `vulkan:1` (NVIDIA), `cpu` |
| `steps` | 8 / 16 / 32 |
| `threads` | CPU threads for the `cpu` backend (0 = all); set through process affinity |
| `language` | `Auto` (best for Hindi+English mixed), `English`, `Hindi` |
| `ref_wav`, `ref_text` | the voice reference clip and its transcript |

## Samples

`samples/` contains your real reference clip and generated clips from each device, so you can compare them. Hindi + English mixed samples are `05_*` and `06_*`.

## Architecture

```
myvoice.exe (Rust)
 ├─ hw.rs      CPU / RAM / GPU / Vulkan order / CUDA detection
 ├─ engine.rs  Native  → omnivoice-tts --stream-by-line (ggml: Vulkan or CPU), model kept warm
 │             Torch   → engines/cuda_worker.py (PyTorch CUDA), model kept warm
 │             All children sit in a kill-on-close Job Object, so engines never outlive the app
 ├─ main.rs    CLI · HTTP server · settings · auto-select · bench · MCP (stdio JSON-RPC)
 ├─ pwa.rs     manifest, service worker, icon (installable app)
 └─ index.html the UI
```

## Known limits

- First use after starting takes about 10 s to load the model. After that, a sentence takes ~8 s at Balanced quality.
- Mobile install over plain `http://` on the LAN adds a home-screen shortcut. A full offline PWA needs HTTPS.
- The engine binaries and models come from the VoiceStudio install (`%LOCALAPPDATA%\Programs\VoiceStudio`, `E:\VoiceStudio_data`), so VoiceStudio must stay installed.

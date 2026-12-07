# Awaaz

Type text and hear it in Abhay's own voice. Everything runs on the device: no laptop, no server, no internet after the first start.
It speaks English, Hindi and Hinglish, written in Roman script or in Devanagari.

| | Android (arm64) | Windows (x64) |
|---|---|---|
| Download | `Awaaz-android-arm64.apk` from Releases | `Awaaz-windows-x64.zip` from Releases |
| RAM while speaking | about 330–350 MB | about 350 MB |
| Speed (i7-1255U laptop) | — | about 1× real time; first audio in 1–2 s |

On the first start the app downloads the voice models once (about 330 MB). Creating a new voice downloads the voice encoder as well (about 75 MB).

## How it works

```
text ─► text front-end ─► English sentence ─────► English Pocket TTS ─┐
          (text.rs)       Hindi / Hinglish ──► Devanagari ─► Hindi Pocket TTS ─┴─► 24 kHz audio ─► speaker / WAV
```

- **Models:** [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts) (English, ONNX export by KevinAHM) and
  [Saryps Labs Pocket TTS Hindi](https://huggingface.co/saryps-labs/pocket-tts-hindi). Both clone a voice from a few seconds of audio,
  and both run as int8 ONNX graphs on ONNX Runtime (CPU).
- **Hinglish:** Roman Hindi words that the English dictionary also lists (surnames and rare words like "lambe", "jana", "kamra", or everyday collisions like "lag", "sun", "door") are read as Hindi. Only everyday English words (SCOWL list) get the English sound. Each sentence is routed by script and by a Hinglish word list. For the Hindi model, Roman Hindi words go through a
  dictionary plus phonetic rules, English words go through the CMU Pronouncing Dictionary (ARPAbet to Devanagari), and numbers become
  Hindi words. For example, "Doston, aaj hum samjhenge ki variable kya hota hai" becomes
  "दोस्तों, आज हम समझेंगे की वेरीअबल क्या होता है".
- **Low RAM:**
  - The attention caches are updated in place through ONNX Runtime IoBinding, so there is no copy per step.
  - After the voice pass, only the used part of each cache is kept as a snapshot.
  - The voice encoder is loaded only while a new voice is being made.
  - Only one language model is in memory at a time ("Kam RAM mode").
  - The UI uses Slint's software renderer, which takes about 140 MB less than OpenGL.

## Layout

| Path | What |
|---|---|
| `engine/` | `awaaz` library: tokenizer (pure-Rust SentencePiece), Pocket TTS runtime, text front-end, plus the `awaaz` CLI |
| `app/` | Slint app for desktop and Android (`cargo apk`), with audio through cpal |
| `app/assets/voices/` | the built-in voice "Abhay": reference clips and pre-computed embeddings |

## Build

```bash
# desktop: put onnxruntime.dll (Microsoft.ML.OnnxRuntime 1.32 NuGet) next to the exe, or set ORT_DYLIB_PATH
cargo build --release -p awaaz-app            # target/release/awaaz-desktop.exe
cargo build --release -p awaaz                # CLI: awaaz say Abhay "text" out.wav

# Android: ANDROID_HOME, ANDROID_NDK_ROOT and ANDROID_NDK (r30, needed by Slint's Skia), JDK 17, cargo-apk;
# libonnxruntime.so from the onnxruntime-android AAR goes in app/android-libs/arm64-v8a/
cd app && cargo apk build --release --lib
```

CI (`.github/workflows/awaaz.yml`) builds both on every push to `awaaz/`. A tag `awaaz-vX.Y.Z` publishes a release.

## Train a voice: English, हिंदी and Hinglish

The built-in voice comes from old dictation clips, so it doesn't match the real voice as closely as a clean recording does.
In the app, open **Awaaz train karo**:

1. **Kis awaaz mein:** pick an existing voice (for example `Abhay`) to improve it, or **+ Nayi awaaz** and type a name.
2. Pick **English**, **हिंदी** or **Hinglish**, then press **Record (12s)** and read the sentence shown. **↻ Doosra sentence** gives another one.
3. Press **Bolo** to listen. Not happy with it? Record again.
   - Every recording is kept as a *take*.
   - The newest take is used by default.
   - **↺ Pichla take** steps back to older takes.
   - **Reset** removes your takes and goes back to the voice's original recording.
4. Do this for each of the three kinds. The line under the picker shows which kinds the voice has.

Each sentence uses the take for its own kind. If one is missing, Hinglish and Hindi stand in for each other.

**Why one take, not all of them joined?** This was measured on Abhay's voice, using speaker similarity against the real recordings. Joining two 10 s takes into one 21 s reference made Hindi and Hinglish clearly *less* similar (0.58 → 0.47 and 0.62 → 0.42). The model works best with about 10–12 s of clean speech.

**Noise cancel** is off by default. Turn it on only in a noisy place. It runs RNNoise (`nnnoiseless`, pure Rust, on the device), an 80 Hz high-pass and level normalisation. On quiet recordings it lowered similarity in most tests, because it removes some of the voice texture along with the noise.

Use a quiet room, hold the phone about an arm's length away, and speak normally.

CLI: `awaaz add-take Abhay rec.wav --slot hinglish [--clean]`, `awaaz prev-take Abhay --slot hinglish`, `awaaz clear-takes Abhay --slot hinglish`, `awaaz denoise in.wav out.wav`.

## In-app update

At start-up the app checks the GitHub releases of this repo, without a login, for a newer `awaaz-vX.Y.Z` release. If it finds one, it shows **Naya version … aaya hai → Update karo**. You can also check by hand with **Settings → Update check karo**.

- **Android:**
  1. The system download manager fetches the APK, with a notification.
  2. Then the Android installer opens. The first time, Android asks you to allow installs from Awaaz.
  3. Every release is signed with the same key, so the update installs over the old app and keeps your voices and models.
- **Windows:** the app downloads the zip and closes. A small PowerShell step copies the new files over the old ones and starts the new version. Tested: 0.2.0 updated itself to 0.2.1 this way.

## Speed

On start, and whenever you switch voice, the app loads the model and runs the voice pass in the background.
The first **Bolo** then starts speaking right away: first audio in about 0.2 s on the test laptop, compared with several seconds before.
It warms the model for the kind of text you used last.

## Voice lab (desktop, for development)

`tools/eval_voice.py` measures speed and how close the generated voice is to the real one: the ECAPA speaker-embedding cosine against the centroid of the real recordings.
`search` tries windows from the real recordings, raw and noise-cleaned, and keeps the best reference per kind.
`tools/make_icons.py` renders the logo into every icon size.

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
- **Hinglish:** each sentence is routed by script and by a Hinglish word list. For the Hindi model, Roman Hindi words go through a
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

## Better Hindi: record a clean voice

The built-in voice comes from an old dictation clip, so its Hindi is less clear than it could be.
With the model's own clean sample voices, the same Hindi sentences came out almost word-perfect.
In the app, open **Settings → Nayi awaaz**, type a name, press **Record**, and read the sentence shown.
Use a quiet room and hold the phone about an arm's length away.

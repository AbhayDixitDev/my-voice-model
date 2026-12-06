# Third-party components

| Component | Use | License |
|---|---|---|
| Pocket TTS Hindi, Saryps Labs (`saryps-labs/pocket-tts-hindi`) | Hindi voice model (downloaded at first start) | CC BY 4.0. "Pocket TTS Hindi by Saryps Labs, based on Kyutai Pocket TTS and trained with AI4Bharat IndicVoices and Kathbath data." |
| Kyutai Pocket TTS, ONNX export by KevinAHM (`KevinAHM/pocket-tts-onnx`, `english_2026-04`) | English voice model (downloaded at first start) | CC BY 4.0 |
| ONNX Runtime (Microsoft) | inference | MIT |
| CMU Pronouncing Dictionary | English pronunciations for Hinglish, embedded and converted to a compact `word<TAB>phones` list | BSD-style, see `app/assets/CMUDICT_LICENSE` |
| Slint | user interface | Royalty-free license for desktop and mobile apps |
| cpal, ureq, hound, half, serde_json, spm_precompiled, jni, ndk-context | audio, download, WAV, numerics, tokenizer normalizer, Android glue | MIT / Apache-2.0 |

The models are used unchanged. The app runs them through ONNX Runtime.

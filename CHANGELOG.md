# Changelog

Each release has a section headed `# <version>`, newest at the top, where `<version>` is the release date `YYYY.MM.DD` (`.2`, `.3` for further releases that day) and the value in VERSION.

Releases before 2026-12-03 were untagged commits on main.

# 2026.12.31

- The TTS environment uses Python 3.13 instead of 3.12. In an existing checkout, delete `.venv-tts` and run `run.sh` again.
- The NVIDIA PyTorch build option is now `cu132` (CUDA 13.2) instead of `cu128`, which gets no builds for current PyTorch releases. Existing setups keep the value in `config.env`; to switch, set `TORCH_BACKEND=cu132` there and delete `.venv-<engine>`.
- Bump pyarrow from 26.0.1 to 27.0.0 for Whisper, Parakeet and TTS.
- Bump transformers from 5.27.0 to 5.27.1, huggingface_hub from 2.7.0 to 2.8.0, librosa from 1.0.1 to 1.1.0, pyyaml from 6.0.4 to 6.0.5 and tqdm from 4.70.1 to 4.70.2 for TTS.
- To get the new versions for Whisper and Parakeet in an existing checkout, delete `.venv-whisper` and `.venv-parakeet` and run `run.sh` again.

# 2026.12.22

- Security: Parakeet uses lightning 2.6.6 instead of 2.4.0 (GHSA-qqmf-gpg7-g8gw).
- Bump nemo_toolkit from 3.0.0 to 3.1.0 for Parakeet. It requires lhotse 2.0.0a6, a pre-release.
- Bump transformers from 5.27.0 to 5.27.1 for Whisper.
- Bump huggingface_hub from 2.7.0 to 2.8.0 for Whisper and Parakeet.
- Without a system uv, `run.sh` installs uv 0.13.14. The export step uses whisper.cpp 1cffd26 and transcribe.cpp fcdf11c. The FLEURS dataset revision is updated to d5f215a.
- The locked packages in `stt/requirements-whisper.lock`, `stt/requirements-parakeet.lock` and `tts/requirements.lock` are updated.
- To get the new versions in an existing checkout, delete the `.venv-*` folders and run `run.sh` again.

# 2026.12.18

- Bump transformers from 5.24.1 to 5.27.0 for Whisper and TTS.
- Bump huggingface_hub from 2.5.0 to 2.7.0 for Whisper, Parakeet and TTS.
- Bump tensorboard from 2.21.0 to 2.22.0, pandas from 3.1.1 to 3.1.2 and spaCy from 3.8.18 to 3.8.21 for TTS.
- Bump cmake from 4.4.5 to 4.5.1 and cryptography from 50.0.2 to 51.0.1 for the uv tools.
- The locked packages in `stt/requirements-whisper.lock` and `tts/requirements.lock` are updated.

# 2026.12.10

- Releases are named by date, `vYYYY.MM.DD`, and include `SHA256SUMS` and `voicetune-<version>-lock.txt` with the exact package, model and source versions. The content id moves to the release notes.
- Several devices can record at the same time. Each device gets a different sentence, reserved for it while the page renews it every 15 seconds and released 45 seconds after the last renewal, and the counter shows the sentences recorded on all devices. The recorder prefills an editable device name from the browser and system (for example "Firefox on Linux"), and `data/manifest.jsonl` stores it with the microphone name in `device` and `mic`.
- The recorder keeps uploads from Safari as `data/raw/<id>.m4a` and from Firefox as `.ogg` instead of `.webm`, and answers with an error instead of closing the connection when an upload cannot be decoded.
- TTS uses transformers 5.24.1 and huggingface_hub 2.5.0, the same as Whisper, instead of transformers 4.57.6. This clears five transformers advisories (GHSA-69w3-r845-3855, GHSA-29pf-2h5f-8g72, GHSA-fgcw-684q-jj6r, GHSA-xrqw-3rrv-vx5w, GHSA-x9r9-c232-4q39).
- TTS stage 2 downloads its WavLM discriminator (`microsoft/wavlm-base-plus`) at the commit in `lib/hf_revisions.txt` instead of the latest revision.
- Without a system uv, `run.sh` installs uv 0.13.10. The export step uses whisper.cpp 79b1191 and transcribe.cpp 91170d3. The locked packages in `stt/requirements-whisper.lock`, `stt/requirements-parakeet.lock` and `tts/requirements.lock` are updated.

# lx0jt (2026-12-03)

- `run.sh` installs each environment with a lock file next to its requirements (`stt/requirements-whisper.lock`, `stt/requirements-parakeet.lock`, `tts/requirements.lock`), so every package except torch and torchaudio gets the same version on every install.
- Updated Python packages, among them transformers 5.24.1 for Whisper, huggingface_hub 2.5.0 for Whisper and Parakeet, pyyaml 6.0.4 for TTS, and cmake 4.4.5 and ziglang 0.17.1 for the uv tools.
- lightning is no longer pinned directly for Parakeet. NeMo 3.0.0 allows only lightning 2.4.0 or older, and the version now comes from `stt/requirements-parakeet.lock` (still 2.4.0).
- The TTS workflow can train an English voice. The new `TTS_LANG` setting (`de` or `en`) picks the prompts, the phonemizer, the Whisper language for the clip check and evaluation, and the default base weights (Kokoro-82M v1.0 for English). German works as before; output files are now named `kokoro-<lang>-<voice>.*`.
- Pin espeakng-loader 0.2.4 (bundled espeak-ng 1.52.0), phonemizer-fork 3.3.2 and spaCy 3.8.18 for TTS, and install the spaCy model en_core_web_sm 3.8.0 from a pinned URL with sha256 instead of downloading it at run time.
- The default Hugging Face models and the FLEURS dataset are downloaded at fixed revisions, listed in `lib/hf_revisions.txt`.
- Without a system uv, `run.sh` installs uv 0.13.9 and checks its sha256 (Linux and macOS, x86_64 and arm64), instead of the latest release.
- TTS training now runs on the CPU when no GPU is available, or with `DEVICE=cpu`. `tts/tts_train.py` replaces the hard-coded `cuda` device in the pinned StyleTTS2 training scripts before training starts.
- Parakeet training uses no DataLoader worker processes on systems other than Linux, where workers are started with `spawn`.
- `run.sh` no longer uses `sed -i` or `ldconfig` outside Linux, downloads the matching uv build on macOS, and offers `cpu` as the default PyTorch build on macOS.
- The export step now downloads whisper.cpp, transcribe.cpp and openai/whisper at fixed commits (ca19af2, adfc502, 8609812) into `third_party/<repo>-<commit>/` instead of the latest commit.
- Without a system ffmpeg, `run.sh` now installs the `static-ffmpeg` uv tool instead of the `imageio-ffmpeg` package.
- The release archive is now named `voicetune-<id>.zip`.
- The recorder page is now a separate file, `record/recorder.html`.
- The recorder rejects uploads with an unknown sentence id or a size above 64 MiB, and `key.pem` is now readable only by its owner.
- The recorder URL now ends in `?k=<code>`, a random access code printed in the terminal; other devices on the network get no access without it.
- `tts/tts_train.py` loads the TTS base checkpoint in PyTorch's weights-only mode. A file that needs full pickle loading stops with a message; set `TTS_TRUST_BASE=1` in `config.env` only for a file you trust.
- Downloaded archives are unpacked with Python's safe tar filter and must come over HTTPS.
- `run.sh` now quotes values with spaces or shell characters when it writes `config.env`, so a download or output folder with a space works.
- Scripts and requirements files moved into the folders `record/`, `stt/`, `tts/` and `lib/`. `./run.sh` is still the only entry point.

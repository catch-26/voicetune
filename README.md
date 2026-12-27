# voicetune

voicetune fine-tunes speech models on your own voice, on your own machine. It covers both directions:

- **Speech-to-text (STT):** fine-tunes NVIDIA Parakeet or OpenAI Whisper on your recordings and exports a quantized model that runs offline with transcribe.cpp or whisper.cpp.
- **Text-to-speech (TTS):** trains a Kokoro-82M voice in German or English from the same recordings, using the kikiri-tts recipe.

voicetune is a set of shell and Python scripts. You start it from a terminal with `./run.sh`. A local web page shows sentences to read aloud and records them. The same recordings are used for STT, TTS or both.

Training uses an AMD GPU (ROCm) or an NVIDIA GPU (CUDA) when one is available. Otherwise it uses the CPU, which is slow.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Recording](#recording)
- [Speech-to-text](#speech-to-text)
- [Text-to-speech](#text-to-speech)
- [Hardware](#hardware)
- [Configuration](#configuration)
- [Output files](#output-files)
- [Resuming and redoing steps](#resuming-and-redoing-steps)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Versioning](#versioning)
- [License](#license)

## Requirements

- Linux
- `python3`
- A browser with microphone access, on the same machine or on another device in the same network
- Optional: an AMD GPU with ROCm, or an NVIDIA GPU with CUDA
- Optional for TTS: `espeak-ng` from your package manager (otherwise a bundled copy is used)

`run.sh` installs everything else into the project folder or the download folder. It uses a tool from the system when one is installed:

| Tool | System tool | Fallback |
|---|---|---|
| uv | `uv` | uv 0.13.9, pinned |
| Python packages | | one virtual environment per engine (`.venv-parakeet`, `.venv-whisper`, `.venv-tts`) |
| Hugging Face CLI | `hf` | `hf` from the virtual environment |
| ffmpeg | `ffmpeg` | `static-ffmpeg` uv tool |
| openssl | `openssl` | Python `cryptography` |
| git | `git` | GitHub tarball |
| cmake, make | `cmake`, `make` | `cmake` and `ninja` uv tools |
| C++ compiler | `c++`, `g++` or `clang++` | `zig` from the `ziglang` uv tool |

The default Hugging Face models and the FLEURS dataset are downloaded at the commits in `lib/hf_revisions.txt`. A model that is not listed there is downloaded at its latest revision.

The STT export builds whisper.cpp or transcribe.cpp. It tries Vulkan first (needs the Vulkan SDK), then ROCm, then the CPU.

## Quick start

```sh
git clone https://github.com/catch-26/voicetune.git
cd voicetune
./run.sh
```

You can also download `voicetune-<version>.zip` from the releases page.

`run.sh` is the only entry point. It installs what is missing, then runs a workflow:

```sh
./run.sh stt
./run.sh tts
./run.sh both
```

Without an argument it asks which workflow to run. The default is your last choice.

The first run asks for each setting and saves the answers to `config.env`. Press Enter to accept a default. To change a setting later, edit or delete `config.env`.

## How it works

1. **Prompts.** `record/stage0_data.py` picks sentences in your languages. For TTS, `tts/tts_prompts.py` adds sentences in the TTS language.
2. **Recording.** `record/stage1_record.py` serves the recorder page over HTTPS. You read the sentences aloud. The recorder stops when the target count is reached.
3. **Training.** The STT model or the TTS model is fine-tuned on your recordings.
4. **Evaluation.** The result is checked against held-out recordings and public speech data.
5. **Export.** The model is converted and written to the output folder.

Both workflows share `config.env`, the recorder, `data/`, the download folder and the output folder.

## Recording

When recording starts, the terminal prints a URL such as `https://<ip>:8443/?k=<code>`. The code changes on each start. The recorder refuses requests without it.

1. Open the URL in a browser.
2. Accept the warning about the self-signed certificate.
3. Check the device name (optional), do the microphone check and listen to the playback.
4. Read each sentence aloud.

You can stop at any time. Run `./run.sh` again to continue. With several languages, the prompts alternate between them.

### Several devices

Several devices can open the same URL and record at the same time. Each device gets a different sentence. The sentence stays reserved while the page is open and is released 45 seconds after the page stops responding (`RECORDER_LEASE_S`). The counter shows the total for all devices. `data/manifest.jsonl` stores the device name (`device`) and the microphone name (`mic`) for each recording.

The tests cover this with simulated devices only.

### TTS recordings

For TTS, the recorder asks the browser for unprocessed audio (no echo cancellation, noise suppression or automatic gain) at 128 kbps. It keeps each original upload in `data/raw/<id>.<ext>` (`webm`, `ogg` or `m4a`, depending on the browser).

### Your own sentences

Optional files for each language `<xx>`:

- `data/vocab.<xx>.txt`: your own sentences, for example with names or technical terms.
- `data/sentences_raw.<xx>.txt`, or a Common Voice `data/sentences_raw.<xx>.tsv`: used instead of FLEURS as the source of prompts.

## Speech-to-text

There are two engines.

| Engine | Training | Export | Runs with |
|---|---|---|---|
| `parakeet` (default) | NeMo fine-tune | GGUF, Q4_K_M (Q8_0 for the 110m model) | transcribe.cpp, or an app that imports its models, such as Offline Voice Input |
| `whisper` | transformers fine-tune, then ACFT | GGML q8_0 | whisper.cpp, or an app that imports its models, such as FUTO Keyboard |

At the end of the export, a test transcription of one held-out recording (or a FLEURS clip) runs and prints the expected text next to the result.

### Parakeet models

| Model | Languages |
|---|---|
| `nvidia/parakeet-tdt-0.6b-v3` (default) | multilingual |
| `nvidia/parakeet-tdt-0.6b-v2` | English |
| `nvidia/parakeet-tdt_ctc-110m` | English |
| `nvidia/parakeet-ctc-0.6b` | English |

You can also give a local `.nemo` file, for example an earlier fine-tune.

When you run the model, set the language (for example `-l de` in `transcribe-cli`). The export test does the same.

NeMo's TDT loss needs CUDA. On ROCm and on the CPU, `stt/tdt_loss.py` replaces it with a PyTorch version. `tests/test_tdt_loss.py` checks it against a reference implementation. It does not apply the FastEmit and omega regularizers.

### Whisper models

`tiny.en` (English only), `tiny`, `base` (default) and `small`.

### Languages

The default is `en,de`. One language, for example `LANGS=de`, also works. English-only models set `LANGS=en`.

### Public data in the fine-tune

`MIX_PUBLIC` sets how much public FLEURS audio is mixed into the fine-tune:

- `none`: your voice only.
- `anchor` (default): your voice plus about 200 FLEURS clips per language, to keep other speakers recognized.
- `full`: all FLEURS audio for your languages. Set `N_PROMPTS=0` to skip recording.

`REPLAY_CFGS` (default `es_419,it_it,ru_ru`) adds clips from other languages, so the model does not forget them.

### Quality gates

After the fine-tune, three checks run. The results are in `models/eval.json`:

1. The word error rate (WER) on your held-out recordings must go down.
2. The WER for other speakers of your languages must not go up by more than `FORGET_TOL` (0.10 = 10 %).
3. The WER for the languages in `REPLAY_CFGS` must not go up by more than `FORGET_TOL`.

If a check fails, the run stops. `FORCE=1 ./run.sh` continues anyway. The WER counts `ß` and `ss` as the same.

## Text-to-speech

The TTS workflow fine-tunes Kokoro-82M on your voice with the kikiri-tts recipe. `TTS_LANG` sets the language of the voice: `de` (German) or `en` (American English). It must be one of the languages in `LANGS`. The default is `de` when `LANGS` contains `de`, else `en`.

| `TTS_LANG` | Prompts | Phonemizer | Default base |
|---|---|---|---|
| `de` | Common Voice German sentences | misaki German G2P (espeak-ng), `ʏ` mapped to `y` | kikiri German base |
| `en` | Common Voice English sentences | misaki English G2P (lexicon and spaCy, espeak-ng for unknown words) | Kokoro-82M v1.0 |

Pinned upstream sources:

| Repository | Commit |
|---|---|
| semidark/kikiri-tts | `a12d041` |
| semidark/StyleTTS2 | `b1956da` |
| semidark/kokoro | `b96fef9` |

Steps:

1. **Prompts.** `tts/tts_prompts.py` adds Common Voice sentences in `TTS_LANG` until there are `TTS_CLIPS`. It picks sentences that cover common phoneme pairs. The recorder shows them after the STT prompts.
2. **Preparation.** `tts/tts_prep.py` converts each original recording to 24 kHz mono, trims silence and keeps clips of 2 to 30 seconds. Whisper transcribes each clip, and clips with a WER above `TTS_GATE_WER` are dropped. The report is in `data/tts/report.json`.
3. **Training.** `tts/tts_train.py` trains stage 1, then stage 2. It extracts the voicepack, synthesizes test sentences and measures their WER with Whisper (`models/tts/eval.json`).

Base weights (`TTS_BASE`):

- `kikiri-tts/kikiri-german-base-51speakers-synthetic` (default for `de`)
- `hexgrad/Kokoro-82M/kokoro-v1_0.pth` (default for `en`)
- a local `.pth` file

Recordings made before the recorder kept original uploads cannot be used for TTS. The TTS run offers to record them again.

To switch `TTS_LANG` later, also set `TTS_BASE` to the matching base, then delete `data/tts` and `models/tts`.

### espeak-ng

The misaki G2P turns text into phonemes with espeak-ng. On Linux, when `espeak-ng` is installed, `run.sh` uses the system copy. Otherwise it uses the copy bundled in `espeakng-loader==0.2.4` (espeak-ng 1.52.0).

The espeak-ng version is written to `<out>/kokoro-<lang>-<voice>.g2p.txt`. To use the voice elsewhere, use the same G2P and espeak-ng version. For German, also map `ʏ` to `y`.

## Hardware

`TORCH_BACKEND` sets the PyTorch build: `rocm7.2` (AMD, default), `cu132` (NVIDIA), `cpu` or `auto`. When no GPU is found, `run.sh` asks whether to continue on the CPU. `DEVICE=cpu ./run.sh` forces the CPU.

With several GPUs, the first run lists them and asks which one to use. The answer is saved as `GPU=` in `config.env`. Delete that line to be asked again.

The TTS batch size is 4 by default (`TTS_BATCH`).

To change the PyTorch build, edit `TORCH_BACKEND` in `config.env`, delete `.venv-<engine>` and run again.

## Configuration

All settings are in `config.env`. The main ones:

| Setting | Default | Meaning |
|---|---|---|
| `TORCH_BACKEND` | `rocm7.2` | PyTorch build: `rocm7.2`, `cu132`, `cpu`, `auto` |
| `ENGINE` | `parakeet` | STT engine: `parakeet` or `whisper` |
| `PARAKEET_MODEL` | `nvidia/parakeet-tdt-0.6b-v3` | Parakeet model id or local `.nemo` path |
| `WHISPER_MODEL` | `base` | Whisper size |
| `LANGS` | `en,de` | Languages you record, ISO codes |
| `FLEURS_CFGS` | `en_us,de_de` | Matching FLEURS configs |
| `REPLAY_CFGS` | `es_419,it_it,ru_ru` | Other languages to protect from forgetting |
| `REPLAY_N` | `150` | Clips per protected language |
| `N_PROMPTS` | `400` | Sentences to record for STT |
| `MIX_PUBLIC` | `anchor` | `none`, `anchor` or `full` |
| `ACFT_PUBLIC` | `y` | Use FLEURS for the Whisper ACFT step |
| `DOWNLOAD_DIR` | `./downloads` | Models, datasets and third-party sources |
| `OUT_DIR` | `./out` | Finished models |
| `HOLDOUT` | `0.15` | Share of recordings held out for evaluation |
| `PORT` | `8443` | Recorder port |
| `RECORDER_LEASE_S` | `45` | Seconds a sentence stays reserved for a device after its page stops responding |
| `FT_EPOCHS` | `3` | STT fine-tune epochs |
| `ACFT_EPOCHS` | `8` | Whisper ACFT epochs |
| `FORGET_TOL` | `0.10` | Allowed relative WER increase in the quality gates |
| `TTS_LANG` | `de` if in `LANGS`, else `en` | TTS voice language: `de` or `en` |
| `TTS_CLIPS` | `600` | Sentences to record for TTS in total, in `TTS_LANG` |
| `TTS_VOICE` | `myvoice` | Voice name for the output files |
| `TTS_BASE` | by `TTS_LANG` | TTS base weights |
| `TTS_TRUST_BASE` | unset | `1` loads a base checkpoint that is not plain weights (full pickle). Only for files you trust |
| `TTS_GATE_MODEL` | `openai/whisper-large-v3-turbo` | Whisper model for the clip check |
| `TTS_GATE_WER` | `0.15` | Maximum WER for a clip to be kept |
| `TTS_EPOCHS_1`, `TTS_EPOCHS_2` | `10`, `10` | TTS stage 1 and stage 2 epochs |
| `TTS_BATCH` | `4` | TTS batch size |

To switch the STT model or engine, edit `config.env`, then delete `models/` and the output file.

## Output files

| Workflow | File |
|---|---|
| STT, Parakeet | `<out>/<model>-<langs>-ft-Q4_K_M.gguf` |
| STT, Whisper | `<out>/whisper-<size>-<langs>-acft-q8_0.bin` |
| TTS | `<out>/kokoro-<lang>-<voice>.pth`, `<out>/<voice>.pt`, `<out>/kokoro-<lang>-<voice>.config.json`, `<out>/kokoro-<lang>-<voice>.g2p.txt` |

## Resuming and redoing steps

`run.sh` skips each step whose result already exists. Recording progress is kept in `data/manifest.jsonl`. To redo a step, delete its result.

| To redo | Delete |
|---|---|
| All settings | `config.env` |
| Parakeet fine-tune | `models/parakeet` |
| Whisper fine-tune | `models/ft` |
| Whisper ACFT | `models/acft` |
| TTS preparation | `data/tts` |
| TTS training | `models/tts` (`stage1.done` and `stage2.done` mark finished stages) |
| Export | the output file |
| Python packages | `.venv-<engine>` |
| Tool fallbacks | `.tools` |
| whisper.cpp or transcribe.cpp build | `<download folder>/third_party/<repo>-<commit>/build-*` |

## Troubleshooting

**GPU not visible to PyTorch.** `run.sh` prints the PyTorch version and the GPU it found. If no GPU is found:

- The PyTorch version must end in `+<TORCH_BACKEND>`. If not, delete the virtual environment and run again.
- Run `ls -l /dev/kfd /dev/dri`. You need read and write access: add your user to the `video` and `render` groups and log in again.
- For RX 7600, 7700 and 7800 cards, run `export HSA_OVERRIDE_GFX_VERSION=11.0.0` and run again.

**Phonemizer failed.** Install `espeak-ng` with your package manager and run again.

**TTS_LANG not in LANGS.** Add the `TTS_LANG` code to `LANGS` and its FLEURS config (`de_de` or `en_us`) to `FLEURS_CFGS` in `config.env`.

## Development

| Folder | Contents |
|---|---|
| `record/` | prompt selection, the recorder server and its page |
| `stt/` | Parakeet and Whisper training, evaluation and export, with their requirements |
| `tts/` | Kokoro prompt selection, preparation and training, with its requirements |
| `lib/` | helpers shared by both workflows |
| `tools/` | version and pin tooling |
| `tests/` | tests |

`run.sh` runs each script from the repository root, with `lib/` on `PYTHONPATH`.

- Tests: pytest, CPU only. Install with `pip install -r tests/requirements.txt`. The tests do not run a full training.
- Lint: `shellcheck` for the shell scripts and `ruff` for Python.
- CI runs lint and tests on every pull request.

## Versioning

Releases are named by date: version `YYYY.MM.DD`, tag `vYYYY.MM.DD`, with `.2`, `.3` and so on for more releases on the same day. The version is in `VERSION` and in the archive name `voicetune-<version>.zip`.

Each release also has:

- `voicetune-<version>-lock.txt`: the exact versions of the Python packages, uv tools, Hugging Face models and pinned source commits. torch and torchaudio are not in it, because they come from the selected PyTorch backend.
- `SHA256SUMS`: check a download with `sha256sum -c --ignore-missing SHA256SUMS`.
- A content id in the release notes: 5 characters from a hash of the shipped files. Two releases with the same content id ship the same files.

`python3 tools/version.py` prints the next version for today, `--write` stores it in `VERSION` and `--id` prints the content id.

Changes are listed in `CHANGELOG.md`. Releases before 2026-12-03 were untagged commits on `main`. Release `lx0jt` (2026-12-03) is named by its content id.

## License

Apache License 2.0. See [LICENSE](LICENSE).

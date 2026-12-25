# whisper2normal

Convert whispered English speech (`16 kHz`) into natural voiced speech (`24 kHz`) using Optimal-Transport Conditional Flow Matching (`FlowUNet`).

- **Live Demo:** https://whisper2norm.dipxml.in (Vercel alias: https://whisper2normal.vercel.app)
- **Inference API (Hugging Face Space · ZeroGPU):** https://huggingface.co/spaces/dip999999/whisper2norm
- **Model Weights (Hugging Face):** https://huggingface.co/dip999999/whisper2normal

## Architecture

```mermaid
flowchart LR
    U["Web Studio (Vercel / Next.js)"] -->|"@gradio/client · /convert (<= 15s)"| G["HF Space (Gradio · ZeroGPU)"]
    U -->|"Static Showcase & Metrics"| S["A/B Samples & Training Curve"]
    subgraph Space["Gradio ZeroGPU Inference Pipeline"]
        A["Whisper Input (16 kHz)"] --> B["200 Hz Butterworth HPF + Peak Norm"]
        B --> C["Frozen Whisper Base Encoder (512-d)"]
        D["ECAPA-TDNN Speaker Emb (192-d) / null_spk"] --> E["14.71M FlowUNet (OT-CFM · 32 Euler Steps)"]
        C --> E
        E --> F["Vocos 24 kHz Vocoder"]
        F --> G2["Voiced Speech WAV (24 kHz)"]
    end
```

## How It Works

1. **Audio Conditioning (`openai/whisper-base`):** Input speech is resampled to `16 kHz`, filtered with a 4th-order `200 Hz` Butterworth high-pass filter, and passed through the frozen Whisper Base encoder (`512`-d frame embeddings), linearly interpolated to match target mel frames.
2. **Speaker Conditioning (`speechbrain/spkrec-ecapa-voxceleb`):** Supports `192`-d ECAPA-TDNN speaker embeddings and decoupled classifier-free guidance dropout, including the learned unconditional `null_spk` branch for direct whisper-only conversion.
3. **Flow Matching (`FlowUNet`):** A `14.71M`-parameter 2D time-frequency U-Net with axial attention integrates an Optimal-Transport Conditional Flow Matching ODE (`32` Euler steps) to reconstruct normalized `100`-bin log-mel spectrograms.
4. **Waveform Reconstruction (`charactr/vocos-mel-24khz`):** Vocos decodes the predicted `24 kHz` mel-spectrogram into a natural speech waveform.

## Training Details

- **Dataset:** VCTK pseudo-whisper paired corpus
- **Model:** `FlowUNet` (`14.71M` parameters)
- **Hardware:** `2x NVIDIA T4` GPUs (DDP)
- **Training Duration:** `~6 hours`
- **Checkpoints:** Hosted on Hugging Face ([`dip999999/whisper2normal`](https://huggingface.co/dip999999/whisper2normal)) — no `.pt` weights are committed to GitHub.

## Sample Input / Output Clips

Pre-generated validation clips from unseen VCTK speakers are bundled in [`web/public/samples/`](web/public/samples):

| Speaker | Synthesis Method | Whisper Input (`16 kHz`) | Ground Truth (`24 kHz`) | Best Checkpoint Output (`24 kHz`) |
| --- | --- | --- | --- | --- |
| `p345` | LPC | [`p345_p345_017_lpc_0_whisper.wav`](web/public/samples/p345_p345_017_lpc_0_whisper.wav) | [`p345_p345_017_lpc_1_clean.wav`](web/public/samples/p345_p345_017_lpc_1_clean.wav) | [`p345_p345_017_lpc_best_ep26.wav`](web/public/samples/p345_p345_017_lpc_best_ep26.wav) |
| `p347` | Glottal | [`p347_p347_002_glottal_0_whisper.wav`](web/public/samples/p347_p347_002_glottal_0_whisper.wav) | [`p347_p347_002_glottal_1_clean.wav`](web/public/samples/p347_p347_002_glottal_1_clean.wav) | [`p347_p347_002_glottal_best_ep26.wav`](web/public/samples/p347_p347_002_glottal_best_ep26.wav) |
| `p351` | Parselmouth | [`p351_p351_001_parselmouth_0_whisper.wav`](web/public/samples/p351_p351_001_parselmouth_0_whisper.wav) | [`p351_p351_001_parselmouth_1_clean.wav`](web/public/samples/p351_p351_001_parselmouth_1_clean.wav) | [`p351_p351_001_parselmouth_best_ep26.wav`](web/public/samples/p351_p351_001_parselmouth_best_ep26.wav) |

## Repository Structure

- `training/` — `FlowUNet` model definition, feature extraction, DDP training, and sample evaluation scripts
- `space/` — Gradio ZeroGPU inference Space (`app.py`, `requirements.txt`, `packages.txt`, `README.md`)
- `backend/` — Local FastAPI inference server + `pytest` suite
- `web/` — Next.js App Router frontend (Studio with `@gradio/client`, interactive waveforms, A/B Samples, Metrics, Vitest tests)

## Local Run Instructions

### Frontend (connects to the live HF ZeroGPU Space by default)

```bash
cd web
cp .env.example .env.local
npm install
npm run dev
```

Open http://localhost:3000.

### Optional Local Python Inference Backend

Requires `ffmpeg` (`brew install ffmpeg` on macOS) and local checkpoint `best.pt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

### Running Tests

```bash
# Backend unit & API tests
.venv/bin/pytest -v

# Frontend tests, build, and lint
cd web && npm test && npm run build && npm run lint
```

## Limitations

- Trained on English VCTK pseudo-whisper speech; accuracy on non-English speech or heavy background noise is limited.
- Input clips are capped at `15 seconds` on the hosted ZeroGPU Space and frontend uploader.
- Assumes 1:1 temporal duration alignment between the whispered input and reconstructed normal speech.

## License & Attribution

- **VCTK Corpus:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **OpenAI Whisper (`openai/whisper-base`):** MIT License
- **Vocos (`charactr/vocos-mel-24khz`):** MIT License
- **SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`):** Apache License 2.0

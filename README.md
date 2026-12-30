# `musetalk-rs`

Pure-Rust inference for Tencent's [MuseTalk v1.5](https://github.com/TMElyralab/MuseTalk): re-sync the mouth of a talking-head video to new audio. Built on [candle](https://github.com/huggingface/candle) (Metal / CUDA / CPU) and [tract](https://github.com/sonos/tract) (face detection). No Python.

```bash
scripts/download_weights.sh models            # ~3.5 GB from Hugging Face
cargo build --release --features musetalk-cli/metal   # or /cuda, or none for CPU

./target/release/musetalk sync \
  --video base.mp4 --audio speech.wav --output out.mp4 \
  --models models --cache-dir .musetalk-cache --fp16
```

## Pipeline

Matches upstream `scripts/inference.py` (`--version v15`) step by step:

| Stage | Implementation |
|---|---|
| Audio | ffmpeg → 16 kHz mono; Hugging Face `WhisperFeatureExtractor`-equivalent log-mel (30 s windows, Slaney mel, reflect-padded STFT) |
| Audio features | Whisper-tiny encoder, all 5 hidden states, windowed to `[T, 50, 384]` per video frame (±2 frames), sinusoidal positional encoding |
| Face crop | YuNet face detector → MuseTalk crop (jaw width; `nose − (chin − nose)` to chin; `+10 px` margin), temporal smoothing |
| Latents | 256×256 crop → SD-VAE (`sd-vae-ft-mse`): masked-lower-half latents ⊕ reference latents → `[N, 8, 32, 32]` |
| Generation | MuseTalk UNet (SD-1.x UNet, 8→4 channels, 384-d cross-attention), single step at `t = 0` |
| Decode + blend | SD-VAE decode → resize → paste lower face with blurred mask (upstream `get_image`, expand 1.5, upper-boundary 0.5) |
| Output | Ping-pong loops the base frames to the audio length; H.264 CRF 18 + AAC via ffmpeg |

### Commands

| Command | Purpose |
|---|---|
| `sync` | Lip-sync a video or still image to audio |
| `detect` | Face detection only; writes a preview PNG with the crop box (use to check framing / `--bbox-shift`) |
| `bench` | Per-stage timings plus a parity check of the fast VAE against candle's stock `AutoEncoderKL` |
| `inspect` / `convert` | List checkpoint tensors; convert `.pth` → `.safetensors` |

`--cache-dir` stores face boxes and VAE latents per base video, so generating many videos from one base clip skips detection and encoding after the first run.

## Performance (Apple M3 Pro, 18 GB, Metal)

| Stage | ms / frame |
|---|---|
| UNet (batch 8, fp16) | 202 |
| VAE decode, fast path (fp16) | 617 |
| VAE decode, candle stock `AutoEncoderKL` | 1,190–1,400 |
| VAE encode ×2 (prep only; cached) | 655 |
| Whisper | <1 |

End-to-end: **1.2 output fps** with `--fp16` and a warm cache (8 s clip in 167 s). A 60 s video takes about 21 minutes on this machine. See [BENCHMARKS.md](BENCHMARKS.md).

The fast VAE (`fastvae.rs`) computes stride-1 3×3 convolutions as nine contiguous GEMMs over row-offset views of a channels-last padded image. This avoids candle's Metal im2col, which is bound by strided copies. Parity with candle's VAE: max abs diff **9e-6** in fp32 (decode).

## Differences from upstream

- **Face landmarks:** upstream uses DWPose 68-point landmarks and S3FD detection. This port uses YuNet (5 landmarks + box) and approximates landmark 29 (nose bridge) and the chin. Check framing with `musetalk detect`.
- **Blend mask:** upstream uses a BiSeNet face parser ("jaw" mode). This port uses an ellipse inscribed in the face box, with the same lower-half cut and Gaussian feathering. Porting BiSeNet is the main remaining fidelity item.
- **Frame rate:** input video is resampled to 25 fps (MuseTalk's training rate).

## Verification

- `cargo test`: mel filter bank, log-mel normalisation, positional encoding, crop geometry, blend mask, smoothing.
- `musetalk bench`: numerical parity of the fast VAE vs candle's reference VAE on the real weights.
- `cargo run --release -p musetalk-core --example sync_check -- <models> <audio> <base.mp4> <synced.mp4>`: crude audio-loudness ↔ mouth-darkness correlation. It is a weak proxy; real footage scores low on it too, so use it only as a smoke test and review output visually.

## License

MIT (this port). Model weights are under their own licenses: MuseTalk 1.5 (model code is MIT and permits commercial inference; weights were trained on HDTF + private dataset — confirm HDTF terms with the [HDTF project](https://github.com/MRzzm/HDTF) and see upstream [Commercial Use FAQ](https://github.com/TMElyralab/MuseTalk#commercial-use-faq)), SD-VAE (CreativeML OpenRAIL-M), Whisper (MIT), YuNet (MIT).

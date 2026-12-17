# Benchmarks

All numbers measured with real weights, no synthetic shortcuts. Reproduce with:

```bash
./target/release/musetalk bench --models models --fp16       # per-stage + VAE parity
./target/release/musetalk sync ... --fp16 --cache-dir cache   # end-to-end
```

## Apple M3 Pro (18 GB), Metal, 2026-12-16

### Per stage (ms per output frame)

| Stage | fp32 | fp16 |
|---|---|---|
| UNet, batch 8 | 207 | 202 |
| VAE decode, `fastvae` (chunk 1) | 689 | 617 |
| VAE decode, candle `AutoEncoderKL` (chunk 1) | 1,201 | 1,192 |
| VAE encode ×2, `fastvae` (prep only) | 733 | 655 |
| VAE encode ×2, candle (prep only) | 1,171 | 1,153 |
| Whisper-tiny + windowing | 0.4 | 0.4 |

### Parity: `fastvae` vs candle `AutoEncoderKL`, same weights

| | fp32 | fp16 |
|---|---|---|
| decode, max abs diff (output range 0.37) | 9.1e-6 | 8.4e-3 |
| encode (seeded sample), max abs diff | 3.1e-3 | 1.2e-2 |

### End to end (8 s audio, 1080×1080 base, 203 base frames)

| Config | prepare | generate | output fps |
|---|---|---|---|
| fp32, candle VAE, cold cache | 255 s | 297 s | 0.67 |
| fp16, `fastvae`, warm cache | 0.6 s | 167 s | 1.2 |

### Metal op micro-benchmarks (fp16, `examples/opbench.rs`)

| Op (128 ch, 256×256) | ms |
|---|---|
| candle `conv2d` 3×3 | 52.9 |
| channels-last row-offset GEMM conv | 17.5 |
| matmul 65536×128×128 | 0.8 |
| candle `GroupNorm` | 18.9 |
| manual group norm | 4.6 |
| `upsample_nearest2d` 2× | 23.6 |

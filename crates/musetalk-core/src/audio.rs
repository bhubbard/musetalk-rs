//! Audio loading and Whisper log-mel feature extraction.
//!
//! Mirrors Hugging Face `WhisperFeatureExtractor` (used by upstream MuseTalk via
//! `AutoFeatureExtractor.from_pretrained("openai/whisper-tiny")`):
//! 30 s zero padding, periodic Hann window, `n_fft = 400`, `hop = 160`,
//! centered reflect-padded STFT, 80 Slaney mel bins (0–8 kHz), `log10` with
//! a `1e-10` floor, dynamic range clamp of 8, then `(x + 4) / 4`.

use anyhow::{bail, Context, Result};
use rustfft::{num_complex::Complex, FftPlanner};
use std::path::Path;
use std::process::Command;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 80;
/// Samples in one 30 s Whisper window.
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Mel frames in one 30 s Whisper window.
pub const CHUNK_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH;

/// Decode any audio file ffmpeg understands to mono 16 kHz `f32` PCM.
pub fn load_audio_16k(path: &Path) -> Result<Vec<f32>> {
    if !path.exists() {
        bail!("audio file not found: {}", path.display());
    }
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .output()
        .context("failed to run ffmpeg (is it installed and on PATH?)")?;
    if !out.status.success() {
        bail!(
            "ffmpeg failed to decode {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let samples: Vec<f32> = out
        .stdout
        .as_chunks::<4>().0.iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if samples.is_empty() {
        bail!("{} decoded to zero audio samples", path.display());
    }
    Ok(samples)
}

fn hertz_to_mel_slaney(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hertz_slaney(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// Slaney-normalised triangular mel filter bank, shape `[n_freqs][n_mels]`.
pub fn mel_filter_bank(
    n_freqs: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
    sr: f64,
) -> Vec<Vec<f32>> {
    let mel_min = hertz_to_mel_slaney(fmin);
    let mel_max = hertz_to_mel_slaney(fmax);
    let filter_freqs: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            mel_to_hertz_slaney(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64)
        })
        .collect();
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|i| (sr / 2.0) * i as f64 / (n_freqs - 1) as f64)
        .collect();
    let diff: Vec<f64> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();
    let mut bank = vec![vec![0f32; n_mels]; n_freqs];
    for (fi, &f) in fft_freqs.iter().enumerate() {
        for m in 0..n_mels {
            let down = -(filter_freqs[m] - f) / diff[m];
            let up = (filter_freqs[m + 2] - f) / diff[m + 1];
            let v = down.min(up).max(0.0);
            let enorm = 2.0 / (filter_freqs[m + 2] - filter_freqs[m]);
            bank[fi][m] = (v * enorm) as f32;
        }
    }
    bank
}

/// Log-mel spectrogram for one 30 s window, row-major `[N_MELS][CHUNK_FRAMES]`.
///
/// `samples` longer than 30 s are truncated; shorter ones are zero padded.
pub fn log_mel_30s(samples: &[f32], filters: &[Vec<f32>]) -> Vec<f32> {
    let mut wav = vec![0f32; CHUNK_SAMPLES];
    let n = samples.len().min(CHUNK_SAMPLES);
    wav[..n].copy_from_slice(&samples[..n]);

    // Centered STFT with numpy-style reflect padding.
    let pad = N_FFT / 2;
    let mut padded = Vec::with_capacity(CHUNK_SAMPLES + 2 * pad);
    for i in (1..=pad).rev() {
        padded.push(wav[i]);
    }
    padded.extend_from_slice(&wav);
    for i in 0..pad {
        padded.push(wav[CHUNK_SAMPLES - 2 - i]);
    }

    let window: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32)
        .collect();
    let n_freqs = N_FFT / 2 + 1;
    // HF computes 3001 frames and drops the last one.
    let n_frames = CHUNK_FRAMES;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(N_FFT);
    let mut buf = vec![Complex::new(0f32, 0f32); N_FFT];
    let mut mel = vec![0f32; N_MELS * n_frames];
    let mut power = vec![0f32; n_freqs];
    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        for i in 0..N_FFT {
            buf[i] = Complex::new(padded[start + i] * window[i], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..n_freqs {
            power[k] = buf[k].norm_sqr();
        }
        for m in 0..N_MELS {
            let mut acc = 0f32;
            for k in 0..n_freqs {
                acc += filters[k][m] * power[k];
            }
            mel[m * n_frames + t] = acc.max(1e-10).log10();
        }
    }
    let max = mel.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    for v in mel.iter_mut() {
        *v = ((*v).max(max - 8.0) + 4.0) / 4.0;
    }
    mel
}

/// Split audio into 30 s windows and compute a log-mel spectrogram for each,
/// matching upstream `AudioProcessor.get_audio_feature`.
pub fn whisper_mel_chunks(samples: &[f32]) -> Vec<Vec<f32>> {
    let filters = mel_filter_bank(N_FFT / 2 + 1, N_MELS, 0.0, 8000.0, SAMPLE_RATE as f64);
    samples
        .chunks(CHUNK_SAMPLES)
        .map(|seg| log_mel_30s(seg, &filters))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_bank_shape_and_coverage() {
        let bank = mel_filter_bank(201, 80, 0.0, 8000.0, 16000.0);
        assert_eq!(bank.len(), 201);
        assert_eq!(bank[0].len(), 80);
        // Every mel filter must have non-zero support.
        for m in 0..80 {
            assert!(bank.iter().any(|row| row[m] > 0.0), "empty filter {m}");
        }
    }

    #[test]
    fn log_mel_range_is_normalised() {
        let tone: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| {
                (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin() * 0.3
            })
            .collect();
        let chunks = whisper_mel_chunks(&tone);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), N_MELS * CHUNK_FRAMES);
        let max = chunks[0].iter().cloned().fold(f32::MIN, f32::max);
        let min = chunks[0].iter().cloned().fold(f32::MAX, f32::min);
        // After clamp to (max - 8) and (x + 4) / 4 the dynamic range is exactly 2.
        assert!((max - min - 2.0).abs() < 1e-4, "range {}", max - min);
    }
}

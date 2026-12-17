//! Whisper-tiny encoder returning every hidden state, plus MuseTalk's
//! per-video-frame audio prompt windowing (`AudioProcessor.get_whisper_chunk`).

use crate::audio::{whisper_mel_chunks, CHUNK_FRAMES, N_MELS, SAMPLE_RATE};
use anyhow::{ensure, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{
    conv1d, layer_norm, linear, linear_no_bias, Conv1d, Conv1dConfig, LayerNorm, Linear, VarBuilder,
};

pub const D_MODEL: usize = 384;
const N_HEADS: usize = 6;
const N_LAYERS: usize = 4;
/// Whisper encoder output rate: 1500 frames per 30 s.
pub const AUDIO_FPS: usize = 50;
/// Hidden states stacked per audio frame (embeddings + 4 layers).
pub const N_HIDDEN: usize = N_LAYERS + 1;

struct EncoderLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    attn_ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_ln: LayerNorm,
}

impl EncoderLayer {
    fn load(vb: VarBuilder) -> Result<Self> {
        let a = vb.pp("self_attn");
        Ok(Self {
            q: linear(D_MODEL, D_MODEL, a.pp("q_proj"))?,
            k: linear_no_bias(D_MODEL, D_MODEL, a.pp("k_proj"))?,
            v: linear(D_MODEL, D_MODEL, a.pp("v_proj"))?,
            o: linear(D_MODEL, D_MODEL, a.pp("out_proj"))?,
            attn_ln: layer_norm(D_MODEL, 1e-5, vb.pp("self_attn_layer_norm"))?,
            fc1: linear(D_MODEL, 4 * D_MODEL, vb.pp("fc1"))?,
            fc2: linear(4 * D_MODEL, D_MODEL, vb.pp("fc2"))?,
            final_ln: layer_norm(D_MODEL, 1e-5, vb.pp("final_layer_norm"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let hd = D_MODEL / N_HEADS;
        let h = self.attn_ln.forward(x)?;
        let split = |y: Tensor| -> Result<Tensor> {
            Ok(y.reshape((b, t, N_HEADS, hd))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let q = split((self.q.forward(&h)? * (hd as f64).powf(-0.5))?)?;
        let k = split(self.k.forward(&h)?)?;
        let v = split(self.v.forward(&h)?)?;
        let w = candle_nn::ops::softmax_last_dim(&q.matmul(&k.t()?)?)?;
        let a = w.matmul(&v)?.transpose(1, 2)?.reshape((b, t, D_MODEL))?;
        let x = (x + self.o.forward(&a)?)?;
        let h = self.final_ln.forward(&x)?;
        let h = self.fc2.forward(&self.fc1.forward(&h)?.gelu_erf()?)?;
        Ok((x + h)?)
    }
}

/// Hugging Face `WhisperEncoder` (whisper-tiny) that exposes all hidden states,
/// equivalent to `whisper.encoder(x, output_hidden_states=True).hidden_states`.
pub struct WhisperEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: Tensor,
    layers: Vec<EncoderLayer>,
    layer_norm: LayerNorm,
    device: Device,
    dtype: DType,
}

impl WhisperEncoder {
    /// `vb` must point at the encoder root, e.g. `model.encoder` in `openai/whisper-tiny`.
    pub fn load(vb: VarBuilder) -> Result<Self> {
        let c1 = Conv1dConfig {
            padding: 1,
            ..Default::default()
        };
        let c2 = Conv1dConfig {
            padding: 1,
            stride: 2,
            ..Default::default()
        };
        let layers = (0..N_LAYERS)
            .map(|i| EncoderLayer::load(vb.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv1: conv1d(N_MELS, D_MODEL, 3, c1, vb.pp("conv1"))?,
            conv2: conv1d(D_MODEL, D_MODEL, 3, c2, vb.pp("conv2"))?,
            embed_positions: vb.get((CHUNK_FRAMES / 2, D_MODEL), "embed_positions.weight")?,
            layers,
            layer_norm: layer_norm(D_MODEL, 1e-5, vb.pp("layer_norm"))?,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// `mel`: `[1, 80, 3000]`. Returns `[1, 1500, N_HIDDEN, 384]`.
    pub fn hidden_states(&self, mel: &Tensor) -> Result<Tensor> {
        let x = self.conv1.forward(mel)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let mut x = x.transpose(1, 2)?.broadcast_add(&self.embed_positions)?;
        let mut states = Vec::with_capacity(N_HIDDEN);
        for layer in &self.layers {
            states.push(x.clone());
            x = layer.forward(&x)?;
        }
        states.push(self.layer_norm.forward(&x)?);
        Ok(Tensor::stack(&states, 2)?)
    }

    /// Full MuseTalk audio path: PCM -> per-video-frame prompts `[T, 50, 384]`
    /// (10 audio frames x 5 hidden states), before positional encoding.
    pub fn audio_prompts(
        &self,
        samples: &[f32],
        fps: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> Result<Tensor> {
        ensure!(
            fps > 0 && AUDIO_FPS.is_multiple_of(fps),
            "fps {fps} must divide 50; resample the video to 25 fps"
        );
        let mut feats = Vec::new();
        for mel in whisper_mel_chunks(samples) {
            let mel = Tensor::from_vec(mel, (1, N_MELS, CHUNK_FRAMES), &self.device)?
                .to_dtype(self.dtype)?;
            feats.push(self.hidden_states(&mel)?);
        }
        let feats = Tensor::cat(&feats, 1)?; // [1, n*1500, 5, 384]

        let secs = samples.len() as f64 / SAMPLE_RATE as f64;
        let num_frames = (secs * fps as f64).floor() as usize;
        let actual_len = ((secs * AUDIO_FPS as f64).floor() as usize).min(feats.dim(1)?);
        let feats = feats.narrow(1, 0, actual_len)?;

        let mult = AUDIO_FPS as f64 / fps as f64;
        let pad_n = mult.ceil() as usize;
        let per_frame = 2 * (pad_left + pad_right + 1);
        let left = Tensor::zeros(
            (1, pad_n * pad_left, N_HIDDEN, D_MODEL),
            self.dtype,
            &self.device,
        )?;
        let right = Tensor::zeros(
            (1, pad_n * 3 * pad_right, N_HIDDEN, D_MODEL),
            self.dtype,
            &self.device,
        )?;
        let feats = Tensor::cat(&[left, feats, right], 1)?;

        let mut prompts = Vec::with_capacity(num_frames);
        for i in 0..num_frames {
            let idx = (i as f64 * mult).floor() as usize;
            ensure!(
                idx + per_frame <= feats.dim(1)?,
                "audio window out of range at frame {i}"
            );
            prompts.push(feats.narrow(1, idx, per_frame)?);
        }
        let prompts = Tensor::cat(&prompts, 0)?; // [T, 10, 5, 384]
        Ok(prompts.reshape((num_frames, per_frame * N_HIDDEN, D_MODEL))?)
    }
}

/// Sinusoidal positional encoding added to audio prompts (`musetalk.models.unet.PositionalEncoding`).
pub fn positional_encoding(
    seq_len: usize,
    d_model: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let mut pe = vec![0f32; seq_len * d_model];
    for pos in 0..seq_len {
        for i in (0..d_model).step_by(2) {
            let div = (-(10000f64.ln()) * i as f64 / d_model as f64).exp();
            pe[pos * d_model + i] = (pos as f64 * div).sin() as f32;
            pe[pos * d_model + i + 1] = (pos as f64 * div).cos() as f32;
        }
    }
    Ok(Tensor::from_vec(pe, (1, seq_len, d_model), device)?.to_dtype(dtype)?)
}

/// Apply [`positional_encoding`] to a `[B, S, D]` batch.
pub fn add_positional_encoding(x: &Tensor) -> Result<Tensor> {
    let (_, s, d) = x.dims3()?;
    let pe = positional_encoding(s, d, x.device(), x.dtype())?;
    Ok(x.broadcast_add(&pe)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positional_encoding_matches_reference_values() {
        let pe = positional_encoding(3, 4, &Device::Cpu, DType::F32).unwrap();
        let v: Vec<f32> = pe.flatten_all().unwrap().to_vec1().unwrap();
        // pos 0 -> [sin0, cos0, sin0, cos0]
        assert_eq!(&v[0..4], &[0.0, 1.0, 0.0, 1.0]);
        // pos 1, i=0 -> sin(1), cos(1)
        assert!((v[4] - 1f32.sin()).abs() < 1e-6);
        assert!((v[5] - 1f32.cos()).abs() < 1e-6);
        // pos 1, i=2 -> div = exp(-ln(1e4) * 2 / 4) = 0.01
        assert!((v[6] - 0.01f32.sin()).abs() < 1e-6);
    }
}

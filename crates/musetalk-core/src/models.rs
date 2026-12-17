//! SD-VAE (`stabilityai/sd-vae-ft-mse`) and the MuseTalk audio-conditioned UNet.

use crate::fastvae::FastVae;
use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::stable_diffusion::{
    unet_2d::{BlockConfig, UNet2DConditionModel, UNet2DConditionModelConfig},
    vae::{AutoEncoderKL, AutoEncoderKLConfig},
};
use std::path::Path;

/// `vae.config.scaling_factor` for SD 1.x VAEs.
pub const VAE_SCALE: f64 = 0.18215;
/// Face crop resolution fed to the VAE.
pub const FACE_RES: usize = 256;

/// Load a VarBuilder from `.safetensors` or a PyTorch `.pth/.bin` pickle.
pub fn var_builder<'a>(path: &Path, dtype: DType, device: &Device) -> Result<VarBuilder<'a>> {
    if !path.exists() {
        bail!("weights not found: {}", path.display());
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let vb = match ext {
        "safetensors" => unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? },
        "pth" | "pt" | "bin" => VarBuilder::from_pth(path, dtype, device)?,
        other => bail!("unsupported weight format .{other} for {}", path.display()),
    };
    Ok(vb)
}

pub struct Vae {
    model: FastVae,
}

impl Vae {
    pub fn load(path: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let vb = var_builder(path, dtype, device)?;
        let model = FastVae::load(vb).context("loading SD-VAE weights")?;
        Ok(Self { model })
    }

    /// candle's stock `AutoEncoderKL` on the same weights (parity reference for `bench`).
    pub fn load_reference(path: &Path, dtype: DType, device: &Device) -> Result<AutoEncoderKL> {
        let vb = var_builder(path, dtype, device)?;
        let cfg = AutoEncoderKLConfig {
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            latent_channels: 4,
            norm_num_groups: 32,
            use_quant_conv: true,
            use_post_quant_conv: true,
        };
        Ok(AutoEncoderKL::new(vb, 3, 3, cfg)?)
    }

    /// Unscaled posterior mean (deterministic), for parity checks.
    pub fn encode_mean(&self, img: &Tensor) -> Result<Tensor> {
        self.model.encode_mean(img)
    }

    /// `img`: `[B, 3, 256, 256]` RGB in `[-1, 1]`. Returns scaled latents `[B, 4, 32, 32]`
    /// (`scaling_factor * latent_dist.sample()`, as upstream).
    pub fn encode(&self, img: &Tensor) -> Result<Tensor> {
        Ok((self.model.encode_sample(img)? * VAE_SCALE)?)
    }

    /// Raw decoder output in `[-1, 1]` for unscaled latents (parity checks).
    pub fn decode_raw(&self, z: &Tensor) -> Result<Tensor> {
        self.model.decode(z)
    }

    /// `latents`: `[B, 4, 32, 32]`. Returns RGB `[B, 3, 256, 256]` in `[0, 1]`.
    /// Decodes in chunks of `chunk` to bound im2col memory on GPU backends.
    pub fn decode_chunked(&self, latents: &Tensor, chunk: usize) -> Result<Tensor> {
        let b = latents.dim(0)?;
        let mut outs = Vec::new();
        for s in (0..b).step_by(chunk.max(1)) {
            outs.push(self.decode(&latents.narrow(0, s, chunk.min(b - s))?)?);
        }
        Ok(Tensor::cat(&outs, 0)?)
    }

    /// `latents`: `[B, 4, 32, 32]`. Returns RGB `[B, 3, 256, 256]` in `[0, 1]`.
    pub fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        let img = self.model.decode(&(latents / VAE_SCALE)?)?;
        Ok(((img / 2.0)? + 0.5)?.clamp(0f32, 1f32)?)
    }

    /// MuseTalk `get_latents_for_unet`: `[1, 8, 32, 32]` = cat(masked-lower-half, full).
    /// `face_rgb` is a 256x256 RGB crop, row-major u8.
    pub fn latents_for_unet(
        &self,
        face_rgb: &[u8],
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        let full = rgb_to_tensor(face_rgb, FACE_RES, FACE_RES, device)?;
        // Zero the lower half *before* normalisation, as upstream does.
        let mask = half_mask(FACE_RES, device)?;
        let masked = full.broadcast_mul(&mask)?;
        let norm = |t: Tensor| -> Result<Tensor> {
            Ok(((t - 0.5)? / 0.5)?.unsqueeze(0)?.to_dtype(dtype)?)
        };
        let masked_lat = self.encode(&norm(masked)?)?;
        let ref_lat = self.encode(&norm(full)?)?;
        Ok(Tensor::cat(&[masked_lat, ref_lat], 1)?)
    }
}

/// u8 RGB HWC -> f32 CHW in `[0, 1]`.
pub fn rgb_to_tensor(rgb: &[u8], h: usize, w: usize, device: &Device) -> Result<Tensor> {
    let data: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
    Ok(Tensor::from_vec(data, (h, w, 3), device)?
        .permute((2, 0, 1))?
        .contiguous()?)
}

/// f32 CHW `[0, 1]` -> u8 RGB HWC (rounded, as upstream).
pub fn tensor_to_rgb(t: &Tensor) -> Result<Vec<u8>> {
    let t = t.to_dtype(DType::F32)?.permute((1, 2, 0))?.contiguous()?;
    let v: Vec<f32> = t.flatten_all()?.to_vec1()?;
    Ok(v.into_iter()
        .map(|x| (x * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect())
}

fn half_mask(res: usize, device: &Device) -> Result<Tensor> {
    let mut m = vec![0f32; res * res];
    m[..(res / 2) * res].fill(1.0);
    Ok(Tensor::from_vec(m, (1, res, res), device)?)
}

/// MuseTalk UNet (`musetalk.json`): SD-1.x UNet with 8 input channels,
/// 4 output channels and 384-dim cross attention over Whisper features.
pub struct MuseUnet {
    model: UNet2DConditionModel,
}

impl MuseUnet {
    pub fn config() -> UNet2DConditionModelConfig {
        let block = |out_channels, cross: bool| BlockConfig {
            out_channels,
            use_cross_attn: cross.then_some(1),
            attention_head_dim: 8,
        };
        UNet2DConditionModelConfig {
            center_input_sample: false,
            flip_sin_to_cos: true,
            freq_shift: 0.0,
            blocks: vec![
                block(320, true),
                block(640, true),
                block(1280, true),
                block(1280, false),
            ],
            layers_per_block: 2,
            downsample_padding: 1,
            mid_block_scale_factor: 1.0,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            cross_attention_dim: 384,
            sliced_attention_size: None,
            use_linear_projection: false,
        }
    }

    pub fn load(path: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let vb = var_builder(path, dtype, device)?;
        let model = UNet2DConditionModel::new(vb, 8, 4, false, Self::config())
            .context("loading MuseTalk UNet weights")?;
        Ok(Self { model })
    }

    /// Single-step prediction at timestep 0.
    /// `latents`: `[B, 8, 32, 32]`, `audio`: `[B, 50, 384]` (positional encoding applied).
    pub fn forward(&self, latents: &Tensor, audio: &Tensor) -> Result<Tensor> {
        Ok(self.model.forward(latents, 0.0, audio)?)
    }
}

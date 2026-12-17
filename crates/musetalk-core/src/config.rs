use anyhow::Result;
use std::path::{Path, PathBuf};

/// Locations of the four checkpoints MuseTalk needs.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    /// `TMElyralab/MuseTalk` -> `musetalkV15/unet.pth` (or a converted `.safetensors`).
    pub unet: PathBuf,
    /// `stabilityai/sd-vae-ft-mse` -> `diffusion_pytorch_model.safetensors`.
    pub vae: PathBuf,
    /// `openai/whisper-tiny` -> `model.safetensors`.
    pub whisper: PathBuf,
    /// `opencv/face_detection_yunet` -> `face_detection_yunet_2023mar.onnx`.
    pub yunet: PathBuf,
}

impl ModelPaths {
    /// Default layout produced by `scripts/download_weights.sh`.
    pub fn from_dir(dir: &Path) -> Self {
        let unet_st = dir.join("musetalkV15/unet.safetensors");
        Self {
            unet: if unet_st.exists() {
                unet_st
            } else {
                dir.join("musetalkV15/unet.pth")
            },
            vae: dir.join("sd-vae/diffusion_pytorch_model.safetensors"),
            whisper: dir.join("whisper-tiny/model.safetensors"),
            yunet: dir.join("yunet/face_detection_yunet_2023mar.onnx"),
        }
    }

    pub fn check(&self) -> Result<()> {
        let missing: Vec<String> = [&self.unet, &self.vae, &self.whisper, &self.yunet]
            .iter()
            .filter(|p| !p.exists())
            .map(|p| p.display().to_string())
            .collect();
        if !missing.is_empty() {
            anyhow::bail!(
                "missing model files (run scripts/download_weights.sh):\n  {}",
                missing.join("\n  ")
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SyncOptions {
    /// Vertical shift of the nose reference in pixels (+ = down). Upstream v1.5 fixes this at 0.
    pub bbox_shift: i32,
    /// Pixels added below the chin (v1.5 `extra_margin`).
    pub extra_margin: i32,
    pub fps: usize,
    pub batch_size: usize,
    pub audio_pad_left: usize,
    pub audio_pad_right: usize,
    /// Centered moving-average radius for face boxes (0 disables).
    pub smooth_radius: usize,
    /// Only use the first N frames of the base video.
    pub max_frames: Option<usize>,
    /// Directory for cached per-video face boxes + VAE latents (reused across runs).
    pub cache_dir: Option<PathBuf>,
    /// Square YuNet detector input size.
    pub detector_size: usize,
    /// VAE decode sub-batch (bounds GPU memory).
    pub vae_chunk: usize,
}

impl Default for SyncOptions {
    fn default() -> Self {
        Self {
            bbox_shift: 0,
            extra_margin: 10,
            fps: 25,
            batch_size: 8,
            audio_pad_left: 2,
            audio_pad_right: 2,
            smooth_radius: 2,
            max_frames: None,
            cache_dir: None,
            detector_size: 640,
            vae_chunk: 1,
        }
    }
}

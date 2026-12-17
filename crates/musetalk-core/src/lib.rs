//! Pure-Rust MuseTalk v1.5 inference on [candle](https://github.com/huggingface/candle).
//!
//! Pipeline: base video -> YuNet face boxes -> 256x256 crops -> SD-VAE latents
//! (masked lower half + reference) -> Whisper-tiny hidden states windowed per
//! frame -> single-step UNet at t=0 -> VAE decode -> blend back into the frame.

pub mod audio;
pub mod blend;
pub mod config;
pub mod face;
pub mod fastvae;
pub mod models;
pub mod pipeline;
pub mod video;
pub mod weights;
pub mod whisper;

pub use config::{ModelPaths, SyncOptions};
pub use face::FaceBox;
pub use pipeline::{MuseTalk, SyncReport};

use candle_core::Device;

/// Best available device: Metal on Apple Silicon, then CUDA, else CPU.
pub fn default_device() -> Device {
    #[cfg(feature = "metal")]
    if let Ok(d) = Device::new_metal(0) {
        return d;
    }
    #[cfg(feature = "cuda")]
    if let Ok(d) = Device::new_cuda(0) {
        return d;
    }
    Device::Cpu
}

use anyhow::{bail, Result};
use candle_core::{DType, Device};
use clap::{Parser, Subcommand};
use colored::*;
use image::{Rgb, RgbImage};
use musetalk_core::{
    default_device, face::YuNet, pipeline::detect_faces, video::FrameStore, weights, ModelPaths,
    MuseTalk, SyncOptions,
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "musetalk",
    version,
    about = "Pure-Rust MuseTalk v1.5: audio-driven lip-sync for talking-head video"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Re-sync the mouth in a base video (or still image) to a new audio track
    Sync {
        /// Base talking-head video or image
        #[arg(short, long)]
        video: PathBuf,
        /// Driving audio (any format ffmpeg reads)
        #[arg(short, long)]
        audio: PathBuf,
        /// Output MP4
        #[arg(short, long, default_value = "results/musetalk_out.mp4")]
        output: PathBuf,
        /// Model directory (see scripts/download_weights.sh)
        #[arg(short, long, env = "MUSETALK_MODELS", default_value = "models")]
        models: PathBuf,
        /// Vertical shift of the nose reference in px (+ = more mouth opening). v1.5 default 0
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        bbox_shift: i32,
        /// Pixels added below the chin
        #[arg(long, default_value_t = 10)]
        extra_margin: i32,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        /// Face-box temporal smoothing radius in frames (0 = off)
        #[arg(long, default_value_t = 2)]
        smooth: usize,
        /// Use only the first N frames of the base video
        #[arg(long)]
        max_frames: Option<usize>,
        /// Cache face boxes + VAE latents per base video (big speedup for batches)
        #[arg(long, env = "MUSETALK_CACHE")]
        cache_dir: Option<PathBuf>,
        /// cpu | metal | cuda | auto
        #[arg(long, default_value = "auto")]
        device: String,
        /// Run in float16 (faster, slightly lower fidelity)
        #[arg(long)]
        fp16: bool,
        /// VAE decode sub-batch size (lower = less GPU memory)
        #[arg(long, default_value_t = 1)]
        vae_chunk: usize,
    },
    /// List tensors in a .safetensors / .pth checkpoint
    Inspect {
        file: PathBuf,
        /// Number of tensors to print
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Time each model stage on synthetic inputs
    Bench {
        #[arg(short, long, env = "MUSETALK_MODELS", default_value = "models")]
        models: PathBuf,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long)]
        fp16: bool,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 3)]
        iters: usize,
    },
    /// Convert a PyTorch .pth/.bin checkpoint to .safetensors
    Convert { input: PathBuf, output: PathBuf },
    /// Run face detection only and write a preview PNG with the MuseTalk crop box
    Detect {
        #[arg(short, long)]
        video: PathBuf,
        #[arg(short, long, env = "MUSETALK_MODELS", default_value = "models")]
        models: PathBuf,
        /// Frame index to render in the preview
        #[arg(long, default_value_t = 0)]
        frame: usize,
        #[arg(long, default_value = "detect_preview.png")]
        preview: PathBuf,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        bbox_shift: i32,
        #[arg(long)]
        max_frames: Option<usize>,
        /// Print every frame's detection
        #[arg(long)]
        verbose: bool,
    },
}

fn pick_device(s: &str) -> Result<Device> {
    Ok(match s {
        "auto" => default_device(),
        "cpu" => Device::Cpu,
        "metal" => Device::new_metal(0)?,
        "cuda" => Device::new_cuda(0)?,
        other => bail!("unknown device {other}"),
    })
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Commands::Sync {
            video,
            audio,
            output,
            models,
            bbox_shift,
            extra_margin,
            batch_size,
            smooth,
            max_frames,
            cache_dir,
            device,
            fp16,
            vae_chunk,
        } => {
            let device = pick_device(&device)?;
            let dtype = if fp16 { DType::F16 } else { DType::F32 };
            println!(
                "{} device={:?} dtype={:?}",
                "musetalk".bold().cyan(),
                device,
                dtype
            );
            let t = Instant::now();
            let mut mt = MuseTalk::load(&ModelPaths::from_dir(&models), device, dtype)?;
            println!("  models loaded in {:.1}s", t.elapsed().as_secs_f64());
            let opts = SyncOptions {
                bbox_shift,
                extra_margin,
                batch_size,
                smooth_radius: smooth,
                max_frames,
                cache_dir,
                vae_chunk,
                ..Default::default()
            };
            let r = mt.sync(&video, &audio, &output, &opts)?;
            println!(
                "{} {} frames ({:.1}s audio, {} base frames{}) prepare {:.1}s, generate {:.1}s ({:.1} fps) -> {}",
                "done".green().bold(),
                r.frames,
                r.audio_secs,
                r.base_frames,
                if r.used_cache { ", cached" } else { "" },
                r.prepare_secs,
                r.generate_secs,
                r.frames as f64 / r.generate_secs,
                output.display()
            );
        }
        Commands::Inspect { file, limit } => {
            let infos = weights::inspect(&file)?;
            println!("{} tensors in {}", infos.len(), file.display());
            for i in infos.iter().take(limit) {
                println!("  {:<70} {:?} {}", i.name, i.shape, i.dtype);
            }
        }
        Commands::Bench {
            models,
            device,
            fp16,
            batch_size,
            iters,
        } => {
            let device = pick_device(&device)?;
            let dtype = if fp16 { DType::F16 } else { DType::F32 };
            let mt = MuseTalk::load(&ModelPaths::from_dir(&models), device.clone(), dtype)?;
            mt.bench(batch_size, iters)?;
        }
        Commands::Convert { input, output } => {
            let n = weights::convert_to_safetensors(&input, &output)?;
            println!("wrote {n} tensors to {}", output.display());
        }
        Commands::Detect {
            video,
            models,
            frame,
            preview,
            bbox_shift,
            max_frames,
            verbose,
        } => {
            let opts = SyncOptions {
                bbox_shift,
                max_frames,
                ..Default::default()
            };
            let paths = ModelPaths::from_dir(&models);
            let det = YuNet::load(&paths.yunet, opts.detector_size)?;
            let frames = FrameStore::decode(&video, opts.fps, opts.max_frames)?;
            let t = Instant::now();
            let (dets, boxes) = detect_faces(&det, &frames, &opts, false)?;
            let found = dets.iter().filter(|d| d.is_some()).count();
            println!(
                "{found}/{} frames with a face ({:.1} ms/frame)",
                frames.len,
                t.elapsed().as_secs_f64() * 1000.0 / frames.len as f64
            );
            if verbose {
                for (i, (d, b)) in dets.iter().zip(&boxes).enumerate() {
                    match d {
                        Some(d) => println!("  {i:4} score {:.3} box {:?}", d.score, b),
                        None => println!("  {i:4} --        box {:?}", b),
                    }
                }
            }
            let i = frame.min(frames.len - 1);
            let mut buf = Vec::new();
            frames.reader()?.read(i, &mut buf)?;
            let mut img =
                RgbImage::from_raw(frames.info.width as u32, frames.info.height as u32, buf)
                    .unwrap();
            let b = boxes[i];
            let rect = |img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, c: [u8; 3]| {
                for t in 0..3 {
                    for x in x1..x2 {
                        for y in [y1 + t, y2 - 1 - t] {
                            if x >= 0
                                && y >= 0
                                && (x as u32) < img.width()
                                && (y as u32) < img.height()
                            {
                                img.put_pixel(x as u32, y as u32, Rgb(c));
                            }
                        }
                    }
                    for y in y1..y2 {
                        for x in [x1 + t, x2 - 1 - t] {
                            if x >= 0
                                && y >= 0
                                && (x as u32) < img.width()
                                && (y as u32) < img.height()
                            {
                                img.put_pixel(x as u32, y as u32, Rgb(c));
                            }
                        }
                    }
                }
            };
            rect(&mut img, b.x1, b.y1, b.x2, b.y2, [0, 255, 0]);
            if let Some(d) = dets[i] {
                let [x1, y1, x2, y2] = d.bbox.map(|v| v as i32);
                rect(&mut img, x1, y1, x2, y2, [255, 0, 0]);
                for lm in d.landmarks {
                    let (x, y) = (lm[0] as i32, lm[1] as i32);
                    rect(&mut img, x - 4, y - 4, x + 4, y + 4, [255, 255, 0]);
                }
            }
            img.save(&preview)?;
            println!(
                "preview (green = MuseTalk crop, red = YuNet box) -> {}",
                preview.display()
            );
        }
    }
    Ok(())
}

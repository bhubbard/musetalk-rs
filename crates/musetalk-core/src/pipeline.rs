//! End-to-end MuseTalk v1.5 lip-sync (`scripts/inference.py`).

use crate::audio::load_audio_16k;
use crate::blend::{blend_mask, crop_box, paste_face};
use crate::config::{ModelPaths, SyncOptions};
use crate::face::{fill_and_smooth, musetalk_box, Detection, FaceBox, YuNet};
use crate::models::{tensor_to_rgb, MuseUnet, Vae, FACE_RES};
use crate::video::{FrameStore, VideoWriter};
use crate::whisper::{add_positional_encoding, WhisperEncoder};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use image::{imageops, RgbImage};
use indicatif::{ProgressBar, ProgressStyle};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct MuseTalk {
    pub device: Device,
    pub dtype: DType,
    vae: Vae,
    unet: MuseUnet,
    whisper: WhisperEncoder,
    detector: Option<YuNet>,
    yunet_path: PathBuf,
    vae_path: PathBuf,
}

#[derive(Debug, Default, Clone)]
pub struct SyncReport {
    pub frames: usize,
    pub base_frames: usize,
    pub audio_secs: f64,
    pub prepare_secs: f64,
    pub generate_secs: f64,
    pub used_cache: bool,
}

fn bar(len: usize, msg: &'static str) -> ProgressBar {
    let pb = ProgressBar::new(len as u64);
    pb.set_style(
        ProgressStyle::with_template("{msg:>10} [{bar:40}] {pos}/{len} ({per_sec}, eta {eta})")
            .unwrap()
            .progress_chars("=> "),
    );
    pb.set_message(msg);
    pb
}

fn crop_resize(
    frame: &[u8],
    w: usize,
    b: &FaceBox,
    out_w: u32,
    out_h: u32,
    filter: imageops::FilterType,
) -> RgbImage {
    let (bw, bh) = (b.width() as usize, b.height() as usize);
    let mut crop = RgbImage::new(bw as u32, bh as u32);
    for y in 0..bh {
        let src = ((b.y1 as usize + y) * w + b.x1 as usize) * 3;
        crop.as_mut()[y * bw * 3..(y + 1) * bw * 3].copy_from_slice(&frame[src..src + bw * 3]);
    }
    imageops::resize(&crop, out_w, out_h, filter)
}

/// Detect a face in every frame. Returns raw detections and final crop boxes
/// (filled, smoothed, `extra_margin` applied below the chin).
pub fn detect_faces(
    det: &YuNet,
    frames: &FrameStore,
    opts: &SyncOptions,
    progress: bool,
) -> Result<(Vec<Option<Detection>>, Vec<FaceBox>)> {
    let (w, h) = (frames.info.width, frames.info.height);
    let mut reader = frames.reader()?;
    let mut buf = Vec::new();
    let pb = if progress {
        bar(frames.len, "detect")
    } else {
        ProgressBar::hidden()
    };
    let mut dets = Vec::with_capacity(frames.len);
    for i in 0..frames.len {
        reader.read(i, &mut buf)?;
        dets.push(det.detect(&buf, w, h)?);
        pb.inc(1);
    }
    pb.finish();
    let misses = dets.iter().filter(|d| d.is_none()).count();
    if misses > 0 {
        eprintln!(
            "warning: no face in {misses}/{} frames; reusing nearest box",
            frames.len
        );
    }
    let raw: Vec<Option<FaceBox>> = dets
        .iter()
        .map(|d| d.map(|d| musetalk_box(&d, opts.bbox_shift, w, h)))
        .collect();
    let boxes = fill_and_smooth(&raw, opts.smooth_radius)?
        .into_iter()
        .map(|mut b| {
            b.y2 = (b.y2 + opts.extra_margin).min(h as i32);
            b
        })
        .collect();
    Ok((dets, boxes))
}

impl MuseTalk {
    pub fn load(paths: &ModelPaths, device: Device, dtype: DType) -> Result<Self> {
        paths.check()?;
        let vae = Vae::load(&paths.vae, dtype, &device)?;
        let unet = MuseUnet::load(&paths.unet, dtype, &device)?;
        let wvb = crate::models::var_builder(&paths.whisper, dtype, &device)?;
        let whisper = WhisperEncoder::load(wvb.pp("model.encoder"))
            .context("loading Whisper-tiny encoder")?;
        Ok(Self {
            device,
            dtype,
            vae,
            unet,
            whisper,
            detector: None,
            yunet_path: paths.yunet.clone(),
            vae_path: paths.vae.clone(),
        })
    }

    fn detector(&mut self, size: usize) -> Result<&YuNet> {
        if self.detector.is_none() {
            self.detector = Some(YuNet::load(&self.yunet_path, size)?);
        }
        Ok(self.detector.as_ref().unwrap())
    }

    fn cache_path(dir: &Path, video: &Path, opts: &SyncOptions) -> Result<PathBuf> {
        let meta = std::fs::metadata(video)?;
        let mtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs();
        let stem = video
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        Ok(dir.join(format!(
            "{stem}-{}-{mtime}-s{}-m{}-f{}-n{}.safetensors",
            meta.len(),
            opts.bbox_shift,
            opts.extra_margin,
            opts.fps,
            opts.max_frames.map_or("all".into(), |n| n.to_string())
        )))
    }

    /// Detect faces and VAE-encode every base frame. Returns per-frame crop boxes
    /// (extra margin applied) and UNet input latents `[N, 8, 32, 32]`.
    fn prepare(
        &mut self,
        frames: &FrameStore,
        opts: &SyncOptions,
    ) -> Result<(Vec<FaceBox>, Tensor)> {
        let w = frames.info.width;
        let det = self.detector(opts.detector_size)?;
        let (_, boxes) = detect_faces(det, frames, opts, true)?;
        let mut reader = frames.reader()?;
        let mut buf = Vec::new();

        let pb = bar(frames.len, "encode");
        let mut latents = Vec::with_capacity(frames.len);
        for (i, b) in boxes.iter().enumerate() {
            reader.read(i, &mut buf)?;
            let face = crop_resize(
                &buf,
                w,
                b,
                FACE_RES as u32,
                FACE_RES as u32,
                imageops::FilterType::Lanczos3,
            );
            latents.push(
                self.vae
                    .latents_for_unet(face.as_raw(), &self.device, self.dtype)?,
            );
            pb.inc(1);
        }
        pb.finish();
        Ok((boxes, Tensor::cat(&latents, 0)?))
    }

    fn prepare_cached(
        &mut self,
        video: &Path,
        frames: &FrameStore,
        opts: &SyncOptions,
    ) -> Result<(Vec<FaceBox>, Tensor, bool)> {
        let Some(dir) = &opts.cache_dir else {
            let (b, l) = self.prepare(frames, opts)?;
            return Ok((b, l, false));
        };
        std::fs::create_dir_all(dir)?;
        let path = Self::cache_path(dir, video, opts)?;
        if path.exists() {
            let t = candle_core::safetensors::load(&path, &self.device)?;
            let lat = t
                .get("latents")
                .context("cache missing latents")?
                .to_dtype(self.dtype)?;
            let bx: Vec<Vec<i64>> = t.get("boxes").context("cache missing boxes")?.to_vec2()?;
            if bx.len() == frames.len && lat.dim(0)? == frames.len {
                let boxes = bx
                    .iter()
                    .map(|v| FaceBox {
                        x1: v[0] as i32,
                        y1: v[1] as i32,
                        x2: v[2] as i32,
                        y2: v[3] as i32,
                    })
                    .collect();
                return Ok((boxes, lat, true));
            }
        }
        let (boxes, lat) = self.prepare(frames, opts)?;
        let flat: Vec<i64> = boxes
            .iter()
            .flat_map(|b| [b.x1 as i64, b.y1 as i64, b.x2 as i64, b.y2 as i64])
            .collect();
        let mut map = HashMap::new();
        map.insert("latents".to_string(), lat.to_dtype(DType::F32)?);
        map.insert(
            "boxes".to_string(),
            Tensor::from_vec(flat, (boxes.len(), 4), &Device::Cpu)?,
        );
        candle_core::safetensors::save(&map, &path)?;
        Ok((boxes, lat, false))
    }

    /// Per-frame timings of each stage on synthetic inputs: `(stage, seconds/frame)`.
    pub fn bench(&self, batch: usize, iters: usize) -> Result<Vec<(String, f64)>> {
        let dev = &self.device;
        let sync = |t: &Tensor| -> Result<()> {
            // Force GPU completion by reading one scalar back.
            t.flatten_all()?
                .narrow(0, 0, 1)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            Ok(())
        };
        let lat = Tensor::randn(0f32, 1f32, (batch, 8, 32, 32), dev)?.to_dtype(self.dtype)?;
        let aud = Tensor::randn(0f32, 1f32, (batch, 50, 384), dev)?.to_dtype(self.dtype)?;
        let img = Tensor::randn(0f32, 1f32, (1, 3, 256, 256), dev)?.to_dtype(self.dtype)?;
        let mut out = Vec::new();
        let mut time = |name: &str, frames: usize, f: &dyn Fn() -> Result<Tensor>| -> Result<()> {
            sync(&f()?)?; // warm-up
            let t = Instant::now();
            for _ in 0..iters {
                sync(&f()?)?;
            }
            let per = t.elapsed().as_secs_f64() / (iters * frames) as f64;
            eprintln!("  {name:<28} {:>8.1} ms/frame", per * 1000.0);
            out.push((name.to_string(), per));
            Ok(())
        };
        time("vae encode (x2 per frame)", 1, &|| {
            Ok(Tensor::cat(
                &[self.vae.encode(&img)?, self.vae.encode(&img)?],
                1,
            )?)
        })?;
        time(&format!("unet (batch {batch})"), batch, &|| {
            self.unet.forward(&lat, &aud)
        })?;
        let pred = self
            .unet
            .forward(&lat, &aud)?
            .narrow(1, 0, 4)?
            .contiguous()?;
        for chunk in [1usize, 2, 4, 8] {
            if chunk <= batch {
                time(&format!("vae decode (chunk {chunk})"), batch, &|| {
                    self.vae.decode_chunked(&pred, chunk)
                })?;
            }
        }
        let secs = vec![0.1f32; 16_000 * 8];
        time("whisper (8 s audio)", 200, &|| {
            self.whisper.audio_prompts(&secs, 25, 2, 2)
        })?;

        // Parity: fast VAE vs candle's stock AutoEncoderKL on the same weights.
        let reference = Vae::load_reference(&self.vae_path, self.dtype, dev)?;
        let z = (pred.narrow(0, 0, 1)? * 0.2)?;
        let a = self.vae.decode_raw(&z)?.to_dtype(DType::F32)?;
        let b = reference.decode(&z)?.to_dtype(DType::F32)?;
        let diff = (a - &b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        let range = b.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        eprintln!("  parity decode: max |fast - candle| = {diff:.2e} (output range {range:.2})");
        dev.set_seed(7)?;
        let a = self.vae.encode(&img)?.to_dtype(DType::F32)?;
        dev.set_seed(7)?;
        let b =
            (reference.encode(&img)?.sample()? * crate::models::VAE_SCALE)?.to_dtype(DType::F32)?;
        let diff = (a - &b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        eprintln!("  parity encode: max |fast - candle| = {diff:.2e} (seeded sample)");
        let t = Instant::now();
        for _ in 0..iters {
            sync(&reference.decode(&pred)?)?;
        }
        eprintln!(
            "  candle vae decode (ref)       {:>8.1} ms/frame",
            t.elapsed().as_secs_f64() * 1000.0 / (iters * batch) as f64
        );
        Ok(out)
    }

    /// Lip-sync `video` to `audio`, writing an H.264/AAC MP4 to `output`.
    pub fn sync(
        &mut self,
        video: &Path,
        audio: &Path,
        output: &Path,
        opts: &SyncOptions,
    ) -> Result<SyncReport> {
        let t0 = Instant::now();
        let samples = load_audio_16k(audio)?;
        let frames = FrameStore::decode(video, opts.fps, opts.max_frames)?;
        let (w, h) = (frames.info.width, frames.info.height);
        let (boxes, latents, used_cache) = self.prepare_cached(video, &frames, opts)?;

        let prompts = self.whisper.audio_prompts(
            &samples,
            opts.fps,
            opts.audio_pad_left,
            opts.audio_pad_right,
        )?;
        let prompts = add_positional_encoding(&prompts)?;
        let n_out = prompts.dim(0)?;
        let prepare_secs = t0.elapsed().as_secs_f64();

        // Ping-pong through the base frames: 0..N then N-1..0.
        let n = frames.len;
        let cycle: Vec<usize> = (0..n).chain((0..n).rev()).collect();

        let t1 = Instant::now();
        let mut writer = VideoWriter::create(output, frames.info, opts.fps, audio)?;
        let mut reader = frames.reader()?;
        let mut frame = Vec::new();
        let pb = bar(n_out, "generate");
        for start in (0..n_out).step_by(opts.batch_size) {
            let bs = opts.batch_size.min(n_out - start);
            let idx: Vec<usize> = (start..start + bs)
                .map(|i| cycle[i % cycle.len()])
                .collect();
            let idx_t = Tensor::from_vec(
                idx.iter().map(|&i| i as u32).collect::<Vec<_>>(),
                bs,
                &self.device,
            )?;
            let lat = latents.index_select(&idx_t, 0)?;
            let aud = prompts.narrow(0, start, bs)?;
            let pred = self.unet.forward(&lat, &aud)?;
            let imgs = self.vae.decode_chunked(&pred, opts.vae_chunk)?;
            for (j, &fi) in idx.iter().enumerate() {
                let b = &boxes[fi];
                let face = tensor_to_rgb(&imgs.get(j)?)?;
                let face = RgbImage::from_raw(FACE_RES as u32, FACE_RES as u32, face)
                    .context("decoded face size")?;
                let face = imageops::resize(
                    &face,
                    b.width() as u32,
                    b.height() as u32,
                    imageops::FilterType::Triangle,
                );
                reader.read(fi, &mut frame)?;
                let cb = crop_box(b, 1.5);
                let mask = blend_mask(b, cb, 0.5);
                paste_face(&mut frame, w, h, face.as_raw(), b, &mask, cb);
                writer.write(&frame)?;
            }
            pb.inc(bs as u64);
        }
        pb.finish();
        writer.finish()?;
        Ok(SyncReport {
            frames: n_out,
            base_frames: n,
            audio_secs: samples.len() as f64 / 16_000.0,
            prepare_secs,
            generate_secs: t1.elapsed().as_secs_f64(),
            used_cache,
        })
    }
}

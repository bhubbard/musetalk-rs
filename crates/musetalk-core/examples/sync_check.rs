//! Objective lip-sync sanity check.
//!
//! Correlates per-frame audio loudness (RMS over each 40 ms video frame) with a
//! mouth-openness proxy (fraction of dark pixels in the mouth region) for two
//! videos driven by the same audio. A lip-synced video should correlate clearly
//! better than the untouched base video.
//!
//! ```text
//! cargo run --release --example sync_check -- <models> <audio> <base.mp4> <synced.mp4>
//! ```

use anyhow::{Context, Result};
use musetalk_core::{
    audio::load_audio_16k, face::YuNet, pipeline::detect_faces, video::FrameStore, ModelPaths,
    SyncOptions,
};
use std::path::{Path, PathBuf};

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    cov / (va.sqrt() * vb.sqrt() + 1e-12)
}

/// Best correlation over lags of +-`max_lag` frames (video shifted vs audio).
fn best_lag_corr(audio: &[f64], mouth: &[f64], max_lag: i32) -> (i32, f64) {
    let mut best = (0, f64::MIN);
    for lag in -max_lag..=max_lag {
        let (a, m): (Vec<f64>, Vec<f64>) = (0..audio.len() as i32)
            .filter_map(|i| {
                let j = i + lag;
                (j >= 0 && (j as usize) < mouth.len())
                    .then(|| (audio[i as usize], mouth[j as usize]))
            })
            .unzip();
        let c = pearson(&a, &m);
        if c > best.1 {
            best = (lag, c);
        }
    }
    best
}

fn mouth_series(models: &Path, video: &Path, frames: usize) -> Result<Vec<f64>> {
    let opts = SyncOptions {
        max_frames: Some(frames),
        ..Default::default()
    };
    let det = YuNet::load(&ModelPaths::from_dir(models).yunet, opts.detector_size)?;
    let store = FrameStore::decode(video, opts.fps, opts.max_frames)?;
    let (_, boxes) = detect_faces(&det, &store, &opts, false)?;
    let w = store.info.width;
    let mut reader = store.reader()?;
    let mut buf = Vec::new();
    let mut out = Vec::with_capacity(store.len);
    for (i, b) in boxes.iter().enumerate() {
        reader.read(i, &mut buf)?;
        // Mouth region: central 50% width, 62-90% of the crop height.
        let (bw, bh) = (b.width(), b.height());
        let (x1, x2) = (b.x1 + bw / 4, b.x2 - bw / 4);
        let (y1, y2) = (b.y1 + bh * 62 / 100, b.y1 + bh * 90 / 100);
        let (mut dark, mut total) = (0usize, 0usize);
        for y in y1..y2 {
            for x in x1..x2 {
                let p = (y as usize * w + x as usize) * 3;
                let lum =
                    0.299 * buf[p] as f64 + 0.587 * buf[p + 1] as f64 + 0.114 * buf[p + 2] as f64;
                dark += (lum < 70.0) as usize;
                total += 1;
            }
        }
        out.push(dark as f64 / total.max(1) as f64);
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let [models, audio, base, synced] = args.as_slice() else {
        anyhow::bail!("usage: sync_check <models> <audio> <base.mp4> <synced.mp4>");
    };
    let pcm = load_audio_16k(audio)?;
    let per = 16_000 / 25;
    let rms: Vec<f64> = pcm
        .chunks(per)
        .map(|c| (c.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / c.len() as f64).sqrt())
        .collect();
    let n = rms.len();
    let base_m = mouth_series(models, base, n).context("base video")?;
    let sync_m = mouth_series(models, synced, n).context("synced video")?;
    let (lb, cb) = best_lag_corr(&rms, &base_m, 3);
    let (ls, cs) = best_lag_corr(&rms, &sync_m, 3);
    println!("audio frames: {n}");
    println!("base   video: corr {cb:+.3} (best lag {lb:+} frames)");
    println!("synced video: corr {cs:+.3} (best lag {ls:+} frames)");
    Ok(())
}

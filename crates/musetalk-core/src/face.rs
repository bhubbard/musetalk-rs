//! Face detection (YuNet ONNX via pure-Rust `tract`) and MuseTalk v1.5 crop geometry.
//!
//! Upstream MuseTalk derives the crop from 68 DWPose face landmarks:
//! `x` spans the jaw, `y` spans from `nose - (chin - nose)` down to the chin,
//! then v1.5 adds `extra_margin` pixels below the chin. YuNet provides a face
//! box plus 5 landmarks (eyes, nose tip, mouth corners); we approximate the
//! landmark-29 nose reference and chin from those. See README for details.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tract_onnx::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

impl FaceBox {
    pub fn width(&self) -> i32 {
        self.x2 - self.x1
    }
    pub fn height(&self) -> i32 {
        self.y2 - self.y1
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Detection {
    pub score: f32,
    /// x1, y1, x2, y2 in source pixels.
    pub bbox: [f32; 4],
    /// right eye, left eye, nose tip, right mouth corner, left mouth corner.
    pub landmarks: [[f32; 2]; 5],
}

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct YuNet {
    plan: Plan,
    size: usize,
    /// Output index for (cls, obj, bbox, kps) per stride 8/16/32.
    heads: [[usize; 4]; 3],
    /// Minimum detection confidence (OpenCV default 0.9; we use a looser 0.5).
    pub score_threshold: f32,
}

const STRIDES: [usize; 3] = [8, 16, 32];

impl YuNet {
    /// Load `face_detection_yunet_2023mar.onnx`. `size` is the square detector
    /// input (multiple of 32); frames are letterboxed into it.
    pub fn load(path: &Path, size: usize) -> Result<Self> {
        if !path.exists() {
            bail!("YuNet model not found: {}", path.display());
        }
        if !size.is_multiple_of(32) {
            bail!("YuNet input size must be a multiple of 32");
        }
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("parsing {}", path.display()))?
            .with_input_fact(0, f32::fact([1, 3, size, size]).into())?;
        // Prefer ONNX graph output names (outlet labels); fall back to the
        // documented 2023mar order: cls_*, obj_*, bbox_*, kps_* for strides 8/16/32.
        let names: Vec<String> = model
            .outputs
            .iter()
            .map(|o| {
                model
                    .outlet_label(*o)
                    .map(str::to_string)
                    .unwrap_or_else(|| model.node(o.node).name.clone())
            })
            .collect();
        let find = |prefix: &str, stride: usize| -> Result<usize> {
            let key = format!("{prefix}_{stride}");
            if let Some(i) = names.iter().position(|n| n == &key) {
                return Ok(i);
            }
            if names.len() != 12 {
                bail!("YuNet output {key} not found in {names:?}");
            }
            let group = ["cls", "obj", "bbox", "kps"]
                .iter()
                .position(|p| *p == prefix)
                .unwrap();
            Ok(group * 3 + STRIDES.iter().position(|s| *s == stride).unwrap())
        };
        let mut heads = [[0usize; 4]; 3];
        for (i, &s) in STRIDES.iter().enumerate() {
            heads[i] = [
                find("cls", s)?,
                find("obj", s)?,
                find("bbox", s)?,
                find("kps", s)?,
            ];
        }
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(Self {
            plan,
            size,
            heads,
            score_threshold: 0.5,
        })
    }

    /// Detect the highest-scoring face in an RGB frame.
    pub fn detect(&self, rgb: &[u8], width: usize, height: usize) -> Result<Option<Detection>> {
        let scale = self.size as f32 / width.max(height) as f32;
        let (sw, sh) = (
            ((width as f32 * scale).round() as usize).min(self.size),
            ((height as f32 * scale).round() as usize).min(self.size),
        );
        let small = image::imageops::resize(
            &image::RgbImage::from_raw(width as u32, height as u32, rgb.to_vec())
                .context("frame buffer size mismatch")?,
            sw as u32,
            sh as u32,
            image::imageops::FilterType::Triangle,
        );
        let n = self.size;
        // YuNet expects BGR, 0..255, NCHW, no normalisation.
        let input = tract_ndarray::Array4::<f32>::from_shape_fn((1, 3, n, n), |(_, c, y, x)| {
            if x < sw && y < sh {
                small.get_pixel(x as u32, y as u32)[2 - c] as f32
            } else {
                0.0
            }
        });
        let out = self.plan.run(tvec!(Tensor::from(input).into()))?;

        let mut best: Option<Detection> = None;
        for (si, &stride) in STRIDES.iter().enumerate() {
            let [ci, oi, bi, ki] = self.heads[si];
            let cls = out[ci].as_slice::<f32>()?;
            let obj = out[oi].as_slice::<f32>()?;
            let bb = out[bi].as_slice::<f32>()?;
            let kp = out[ki].as_slice::<f32>()?;
            let cols = n / stride;
            for idx in 0..cls.len() {
                let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
                if score < self.score_threshold || best.is_some_and(|b| b.score >= score) {
                    continue;
                }
                let (r, c) = ((idx / cols) as f32, (idx % cols) as f32);
                let s = stride as f32;
                let cx = (c + bb[idx * 4]) * s;
                let cy = (r + bb[idx * 4 + 1]) * s;
                let w = bb[idx * 4 + 2].exp() * s;
                let h = bb[idx * 4 + 3].exp() * s;
                let mut landmarks = [[0f32; 2]; 5];
                for (j, lm) in landmarks.iter_mut().enumerate() {
                    lm[0] = (kp[idx * 10 + 2 * j] + c) * s / scale;
                    lm[1] = (kp[idx * 10 + 2 * j + 1] + r) * s / scale;
                }
                best = Some(Detection {
                    score,
                    bbox: [
                        (cx - w / 2.0) / scale,
                        (cy - h / 2.0) / scale,
                        (cx + w / 2.0) / scale,
                        (cy + h / 2.0) / scale,
                    ],
                    landmarks,
                });
            }
        }
        Ok(best)
    }
}

/// MuseTalk crop box from a detection.
///
/// `bbox_shift` moves the nose reference (positive = down, more mouth opening),
/// matching upstream semantics. The v1.5 `extra_margin` is applied separately.
pub fn musetalk_box(det: &Detection, bbox_shift: i32, frame_w: usize, frame_h: usize) -> FaceBox {
    let [x1, _y1, x2, y2] = det.bbox;
    let eyes_y = (det.landmarks[0][1] + det.landmarks[1][1]) / 2.0;
    let nose_tip_y = det.landmarks[2][1];
    // 68-pt landmark 29 sits ~3/4 of the way from the eye line to the nose tip.
    let half_face_y = eyes_y + 0.75 * (nose_tip_y - eyes_y) + bbox_shift as f32;
    let chin_y = y2;
    let upper = (half_face_y - (chin_y - half_face_y)).max(0.0);
    FaceBox {
        x1: (x1.round() as i32).clamp(0, frame_w as i32 - 1),
        y1: (upper.round() as i32).clamp(0, frame_h as i32 - 1),
        x2: (x2.round() as i32).clamp(1, frame_w as i32),
        y2: (chin_y.round() as i32).clamp(1, frame_h as i32),
    }
}

/// Fill frames without a detection from the nearest detected frame, then apply a
/// centered moving average (`radius` frames each side) to suppress crop jitter.
pub fn fill_and_smooth(boxes: &[Option<FaceBox>], radius: usize) -> Result<Vec<FaceBox>> {
    let first = boxes
        .iter()
        .position(|b| b.is_some())
        .context("no face detected in any frame")?;
    let mut filled = Vec::with_capacity(boxes.len());
    let mut last = boxes[first].unwrap();
    for b in boxes {
        if let Some(b) = b {
            last = *b;
        }
        filled.push(last);
    }
    if radius == 0 {
        return Ok(filled);
    }
    let n = filled.len();
    Ok((0..n)
        .map(|i| {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius + 1).min(n);
            let k = (hi - lo) as f32;
            let avg = |f: fn(&FaceBox) -> i32| {
                (filled[lo..hi].iter().map(|b| f(b) as f32).sum::<f32>() / k).round() as i32
            };
            FaceBox {
                x1: avg(|b| b.x1),
                y1: avg(|b| b.y1),
                x2: avg(|b| b.x2),
                y2: avg(|b| b.y2),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_fills_gaps_and_averages() {
        let b = |x| {
            Some(FaceBox {
                x1: x,
                y1: 0,
                x2: x + 10,
                y2: 10,
            })
        };
        let out = fill_and_smooth(&[None, b(0), None, b(6)], 1).unwrap();
        assert_eq!(out.len(), 4);
        // Frame 0 inherits frame 1; frame 2 inherits frame 1.
        assert_eq!(out[0].x1, 0);
        assert_eq!(out[3].x1, 3); // avg(0, 6)
    }

    #[test]
    fn musetalk_box_spans_nose_mirror_to_chin() {
        let det = Detection {
            score: 0.9,
            bbox: [100.0, 100.0, 200.0, 300.0],
            landmarks: [
                [130.0, 160.0],
                [170.0, 160.0],
                [150.0, 200.0],
                [135.0, 240.0],
                [165.0, 240.0],
            ],
        };
        let fb = musetalk_box(&det, 0, 1000, 1000);
        // half face = 160 + 0.75 * 40 = 190; chin = 300; upper = 190 - 110 = 80
        assert_eq!(
            fb,
            FaceBox {
                x1: 100,
                y1: 80,
                x2: 200,
                y2: 300
            }
        );
    }
}

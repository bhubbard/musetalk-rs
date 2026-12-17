//! Paste the generated face back into the frame (`musetalk.utils.blending.get_image`).
//!
//! Upstream builds the blend mask with a BiSeNet face parser ("jaw" mode). Until
//! BiSeNet is ported, the mask is an ellipse inscribed in the face box. The rest
//! of the procedure matches upstream: square crop expanded 1.5x around the face
//! box, keep only the lower half of that crop, Gaussian blur with
//! `k = int(0.05 * W // 2 * 2) + 1`, then alpha-composite.

use crate::face::FaceBox;

/// `get_crop_box(box, expand)`: square box around the face centre.
pub fn crop_box(b: &FaceBox, expand: f32) -> [i32; 4] {
    let (xc, yc) = ((b.x1 + b.x2).div_euclid(2), (b.y1 + b.y2).div_euclid(2));
    let s = ((b.width().max(b.height()) / 2) as f32 * expand) as i32;
    [xc - s, yc - s, xc + s, yc + s]
}

/// Blend mask over the expanded crop, values in `[0, 1]`, row-major `side x side`.
pub fn blend_mask(face: &FaceBox, crop: [i32; 4], upper_boundary_ratio: f32) -> Vec<f32> {
    let side = (crop[2] - crop[0]) as usize;
    let mut m = vec![0f32; side * side];
    let (fx1, fy1) = (face.x1 - crop[0], face.y1 - crop[1]);
    let (fw, fh) = (face.width() as f32, face.height() as f32);
    let (cx, cy) = (fx1 as f32 + fw / 2.0, fy1 as f32 + fh / 2.0);
    let top = (side as f32 * upper_boundary_ratio) as usize;
    for y in top..side {
        for x in 0..side {
            let dx = (x as f32 + 0.5 - cx) / (fw / 2.0);
            let dy = (y as f32 + 0.5 - cy) / (fh / 2.0);
            if dx * dx + dy * dy <= 1.0 {
                m[y * side + x] = 1.0;
            }
        }
    }
    let k = ((0.05 * side as f32) as usize / 2) * 2 + 1;
    gaussian_blur(&mut m, side, side, k);
    m
}

/// OpenCV-compatible separable Gaussian blur (sigma derived from `k`, BORDER_REFLECT_101).
pub fn gaussian_blur(img: &mut [f32], w: usize, h: usize, k: usize) {
    if k <= 1 {
        return;
    }
    let sigma = 0.3 * ((k as f32 - 1.0) * 0.5 - 1.0) + 0.8;
    let r = (k / 2) as isize;
    let mut kern: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f32 = kern.iter().sum();
    kern.iter_mut().for_each(|v| *v /= sum);
    let reflect = |i: isize, n: isize| -> usize {
        let mut i = i;
        if n == 1 {
            return 0;
        }
        while i < 0 || i >= n {
            i = if i < 0 { -i } else { 2 * (n - 1) - i };
        }
        i as usize
    };
    let mut tmp = vec![0f32; img.len()];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, kv) in kern.iter().enumerate() {
                acc += kv * img[y * w + reflect(x as isize + j as isize - r, w as isize)];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, kv) in kern.iter().enumerate() {
                acc += kv * tmp[reflect(y as isize + j as isize - r, h as isize) * w + x];
            }
            img[y * w + x] = acc;
        }
    }
}

/// Composite `face_rgb` (already resized to the face box) into `frame` in place.
pub fn paste_face(
    frame: &mut [u8],
    fw: usize,
    fh: usize,
    face_rgb: &[u8],
    face: &FaceBox,
    mask: &[f32],
    crop: [i32; 4],
) {
    let side = (crop[2] - crop[0]) as usize;
    let bw = face.width() as usize;
    for y in face.y1.max(0)..face.y2.min(fh as i32) {
        for x in face.x1.max(0)..face.x2.min(fw as i32) {
            let (mx, my) = ((x - crop[0]) as usize, (y - crop[1]) as usize);
            if mx >= side || my >= side {
                continue;
            }
            let a = mask[my * side + mx];
            if a <= 0.0 {
                continue;
            }
            let fi = ((y - face.y1) as usize * bw + (x - face.x1) as usize) * 3;
            let oi = (y as usize * fw + x as usize) * 3;
            for c in 0..3 {
                let v = a * face_rgb[fi + c] as f32 + (1.0 - a) * frame[oi + c] as f32;
                frame[oi + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_box_is_square_and_expanded() {
        let b = FaceBox {
            x1: 100,
            y1: 100,
            x2: 200,
            y2: 300,
        };
        let c = crop_box(&b, 1.5);
        assert_eq!(c, [0, 50, 300, 350]);
    }

    #[test]
    fn mask_only_covers_lower_half_of_crop() {
        let b = FaceBox {
            x1: 100,
            y1: 100,
            x2: 200,
            y2: 300,
        };
        let c = crop_box(&b, 1.5);
        let m = blend_mask(&b, c, 0.5);
        let side = 300;
        // Well above the boundary (beyond blur radius) stays zero.
        assert!(m[(100) * side + 150] == 0.0);
        // Centre of the lower face is fully replaced.
        assert!(m[(200) * side + 150] > 0.99);
    }

    #[test]
    fn blur_preserves_constant_image() {
        let mut img = vec![0.5f32; 25];
        gaussian_blur(&mut img, 5, 5, 3);
        assert!(img.iter().all(|v| (v - 0.5).abs() < 1e-6));
    }
}

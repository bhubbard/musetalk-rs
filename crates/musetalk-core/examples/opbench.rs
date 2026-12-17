//! Micro-benchmark of the VAE's hot ops on the default device.
#![allow(clippy::needless_range_loop)]
use anyhow::Result;
use candle_core::{DType, Module, Tensor};
use std::time::Instant;

fn main() -> Result<()> {
    let dev = musetalk_core::default_device();
    let dtype = if std::env::args().any(|a| a == "--fp16") {
        DType::F16
    } else {
        DType::F32
    };
    println!("device {dev:?} {dtype:?}");
    let sync = |t: &Tensor| -> Result<()> {
        t.flatten_all()?
            .narrow(0, 0, 1)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        Ok(())
    };
    let time = |name: &str, f: &dyn Fn() -> Result<Tensor>| -> Result<()> {
        sync(&f()?)?;
        let t = Instant::now();
        let n = 5;
        for _ in 0..n {
            sync(&f()?)?;
        }
        println!(
            "  {name:<40} {:>8.2} ms",
            t.elapsed().as_secs_f64() * 1000.0 / n as f64
        );
        Ok(())
    };
    for (c, hw) in [(128usize, 256usize), (256, 128), (512, 64)] {
        let x = Tensor::randn(0f32, 1., (1, c, hw, hw), &dev)?.to_dtype(dtype)?;
        let w = Tensor::randn(0f32, 0.02, (c, c, 3, 3), &dev)?.to_dtype(dtype)?;
        time(&format!("conv2d 3x3 {c}ch {hw}x{hw}"), &|| {
            Ok(x.conv2d(&w, 1, 1, 1, 1)?)
        })?;
        // 3x3 conv as 9 shifted 1x1 matmuls over a zero-padded input.
        let wt: Vec<Tensor> = (0..9)
            .map(|k| {
                w.narrow(2, k / 3, 1)
                    .unwrap()
                    .narrow(3, k % 3, 1)
                    .unwrap()
                    .reshape((c, c))
                    .unwrap()
                    .contiguous()
                    .unwrap()
            })
            .collect();
        time(&format!("conv2d 9-tap matmul {c}ch {hw}x{hw}"), &|| {
            let xp = x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?;
            let mut acc: Option<Tensor> = None;
            for k in 0..9 {
                let xs = xp
                    .narrow(2, k / 3, hw)?
                    .narrow(3, k % 3, hw)?
                    .contiguous()?
                    .reshape((c, hw * hw))?;
                let y = wt[k].matmul(&xs)?;
                acc = Some(match acc {
                    None => y,
                    Some(a) => (a + y)?,
                });
            }
            Ok(acc.unwrap().reshape((1, c, hw, hw))?)
        })?;
        time(&format!("upsample via broadcast {c}ch {hw}"), &|| {
            Ok(x.reshape((c, hw, 1, hw, 1))?
                .broadcast_as((c, hw, 2, hw, 2))?
                .contiguous()?
                .reshape((1, c, hw * 2, hw * 2))?)
        })?;
        // Channels-last flattened-padded conv: a shift is a row offset into a contiguous
        // [P, C] matrix, so each tap is a plain contiguous matmul.
        let pw = hw + 2;
        let l = hw * pw;
        let wt_t: Vec<Tensor> = wt
            .iter()
            .map(|w| w.t().unwrap().contiguous().unwrap())
            .collect(); // [Cin, Cout]
        time(&format!("conv2d channels-last offsets {c}ch {hw}"), &|| {
            let xcl = x
                .reshape((c, hw * hw))?
                .t()?
                .contiguous()?
                .reshape((hw, hw, c))?; // [H, W, C]
            let xp = xcl
                .pad_with_zeros(0, 1, 1)?
                .pad_with_zeros(1, 1, 1)?
                .reshape((pw * pw, c))?
                .pad_with_zeros(0, 0, 2)?;
            let mut acc: Option<Tensor> = None;
            for k in 0..9 {
                let off = (k / 3) * pw + (k % 3);
                let y = xp.narrow(0, off, l)?.matmul(&wt_t[k])?;
                acc = Some(match acc {
                    None => y,
                    Some(a) => (a + y)?,
                });
            }
            let y = acc.unwrap().reshape((hw, pw, c))?.narrow(1, 0, hw)?; // [H, W, C] strided
            Ok(y.reshape((hw * hw, c))
                .or_else(|_| y.contiguous()?.reshape((hw * hw, c)))?
                .t()?
                .contiguous()?)
        })?;
        time(
            &format!("transpose copy [C,HW]->[HW,C] {c}ch {hw}"),
            &|| Ok(x.reshape((c, hw * hw))?.t()?.contiguous()?),
        )?;
        // Vertical-only padding + column masks + one [HW, 9C] x [9C, C] GEMM.
        let wcat_t = Tensor::cat(&wt_t, 0)?; // [9C, Cout]
        let mut ml = vec![1f32; hw];
        ml[hw - 1] = 0.0; // source column W-1 must not wrap into column 0 (dx = -1)
        let mut mr = vec![1f32; hw];
        mr[0] = 0.0; // source column 0 must not wrap into column W-1 (dx = +1)
        let ml = Tensor::from_vec(ml, (1, hw, 1), &dev)?.to_dtype(dtype)?;
        let mr = Tensor::from_vec(mr, (1, hw, 1), &dev)?.to_dtype(dtype)?;
        let conv_cat = |x: &Tensor| -> Result<Tensor> {
            let xt = x.reshape((c, hw * hw))?.t()?.contiguous()?; // [HW, C]
            let x3 = xt.reshape((hw, hw, c))?;
            let srcs = [
                x3.broadcast_mul(&ml)?.reshape((hw * hw, c))?, // dx = -1
                xt.clone(),                                    // dx = 0
                x3.broadcast_mul(&mr)?.reshape((hw * hw, c))?, // dx = +1
            ];
            // pad hw+1 zero rows top and bottom so every offset is in range
            let padded: Vec<Tensor> = srcs
                .iter()
                .map(|s| s.pad_with_zeros(0, hw + 1, hw + 1).unwrap())
                .collect();
            let mut cols = Vec::with_capacity(9);
            for dy in 0..3 {
                for dx in 0..3 {
                    let off = dy * hw + dx; // (hw+1) + (dy-1)*hw + (dx-1)
                    cols.push(padded[dx].narrow(0, off, hw * hw)?);
                }
            }
            let x9 = Tensor::cat(&cols, 1)?; // [HW, 9C]
            Ok(x9.matmul(&wcat_t)?.t()?.contiguous()?)
        };
        time(&format!("conv2d masked-cat gemm {c}ch {hw}"), &|| {
            conv_cat(&x)
        })?;
        if hw == 64 {
            let r = x
                .conv2d(&w, 1, 1, 1, 1)?
                .reshape((c, hw * hw))?
                .to_dtype(DType::F32)?;
            let m = conv_cat(&x)?.to_dtype(DType::F32)?;
            let d = (r - m)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            println!("  masked-cat vs conv2d max abs diff: {d:.2e}");
        }
        time(&format!("pad_with_zeros 2d {c}ch {hw}"), &|| {
            Ok(x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?)
        })?;
        time(&format!("group_norm manual {c}ch {hw}x{hw}"), &|| {
            let g = x.reshape((32, c / 32 * hw * hw))?;
            let mean = g.mean_keepdim(1)?;
            let xc = g.broadcast_sub(&mean)?;
            let var = xc.sqr()?.mean_keepdim(1)?;
            Ok(xc
                .broadcast_div(&(var + 1e-6)?.sqrt()?)?
                .reshape((1, c, hw, hw))?)
        })?;
        let gn = candle_nn::GroupNorm::new(
            Tensor::ones(c, dtype, &dev)?,
            Tensor::zeros(c, dtype, &dev)?,
            c,
            32,
            1e-6,
        )?;
        time(&format!("group_norm {c}ch {hw}x{hw}"), &|| {
            Ok(gn.forward(&x)?)
        })?;
        time(&format!("silu {c}ch {hw}x{hw}"), &|| {
            Ok(candle_nn::ops::silu(&x)?)
        })?;
        let a = x.reshape((c, hw * hw))?.t()?.contiguous()?;
        let b = Tensor::randn(0f32, 0.02, (c, c), &dev)?.to_dtype(dtype)?;
        time(
            &format!("matmul {}x{c}x{c}", hw * hw),
            &|| Ok(a.matmul(&b)?),
        )?;
        time(&format!("upsample_nearest2d {c}ch {hw}"), &|| {
            Ok(x.upsample_nearest2d(hw * 2, hw * 2)?)
        })?;
    }
    Ok(())
}

//! SD-VAE (`AutoencoderKL`, sd-vae-ft-mse) with Metal-friendly convolutions.
//!
//! candle's Metal `conv2d` lowers to im2col, which is dominated by slow strided
//! copies. Here a stride-1 3x3 conv is computed in channels-last layout as nine
//! matmuls over row-offset views of one zero-padded, flattened `[rows, C]`
//! matrix; every view is contiguous, so only the fast GEMM path runs. Measured
//! ~3x faster than `conv2d` at 256x256 on an M3 Pro. Weights and numerics are
//! identical to diffusers / candle's `AutoEncoderKL` (see `bench` parity check).

use anyhow::Result;
use candle_core::{DType, Module, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};

const GN_GROUPS: usize = 32;
const GN_EPS: f64 = 1e-6;

/// 3x3, stride 1, padding 1 convolution via channels-last row-offset matmuls.
struct Conv3x3 {
    /// Nine `[Cin, Cout]` taps, row-major over (ky, kx).
    taps: Vec<Tensor>,
    bias: Tensor,
    cout: usize,
}

impl Conv3x3 {
    fn load(cin: usize, cout: usize, vb: VarBuilder) -> Result<Self> {
        let w = vb.get((cout, cin, 3, 3), "weight")?;
        let taps = (0..9)
            .map(|k| -> Result<Tensor> {
                Ok(w.narrow(2, k / 3, 1)?
                    .narrow(3, k % 3, 1)?
                    .reshape((cout, cin))?
                    .t()?
                    .contiguous()?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            taps,
            bias: vb.get(cout, "bias")?,
            cout,
        })
    }

    /// `x`: NCHW. Returns NCHW. Images are processed one at a time so every
    /// layout change is a 2-D transpose (fast) rather than a 4-D permute (slow on Metal).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let b = x.dim(0)?;
        if b == 1 {
            return self.forward_one(x);
        }
        let outs = (0..b)
            .map(|i| self.forward_one(&x.narrow(0, i, 1)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&outs, 0)?)
    }

    fn forward_one(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let pw = w + 2;
        let l = h * pw;
        // [C, HW] -> [HW, C] -> [H, W, C] -> pad -> [(H+2)(W+2) + 2, C]
        let xcl = x
            .reshape((c, h * w))?
            .t()?
            .contiguous()?
            .reshape((h, w, c))?;
        let xp = xcl
            .pad_with_zeros(0, 1, 1)?
            .pad_with_zeros(1, 1, 1)?
            .reshape(((h + 2) * pw, c))?
            .pad_with_zeros(0, 0, 2)?;
        let mut acc: Option<Tensor> = None;
        for (k, tap) in self.taps.iter().enumerate() {
            let off = (k / 3) * pw + (k % 3);
            let y = xp.narrow(0, off, l)?.matmul(tap)?;
            acc = Some(match acc {
                None => y,
                Some(a) => (a + y)?,
            });
        }
        // Row i*pw + j holds output pixel (i, j) for j < w.
        let y = acc.unwrap().reshape((h, pw, self.cout))?.narrow(1, 0, w)?;
        let y = y
            .contiguous()?
            .reshape((h * w, self.cout))?
            .broadcast_add(&self.bias)?;
        Ok(y.t()?.contiguous()?.reshape((1, self.cout, h, w))?)
    }
}

/// 1x1 convolution as a matmul over channels.
struct Conv1x1 {
    w: Tensor,
    b: Tensor,
}

impl Conv1x1 {
    fn load(cin: usize, cout: usize, vb: VarBuilder) -> Result<Self> {
        let w = vb.get((cout, cin, 1, 1), "weight")?.reshape((cout, cin))?;
        Ok(Self {
            w,
            b: vb.get(cout, "bias")?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let y = self.w.broadcast_matmul(&x.reshape((b, c, h * w))?)?;
        Ok(y.broadcast_add(&self.b.reshape((1, (), 1))?)?
            .reshape((b, (), h, w))?)
    }
}

struct GroupNorm {
    w: Tensor,
    b: Tensor,
}

impl GroupNorm {
    fn load(c: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            w: vb.get(c, "weight")?,
            b: vb.get(c, "bias")?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let dt = x.dtype();
        // Statistics in f32 for stability under f16.
        let g = x
            .to_dtype(DType::F32)?
            .reshape((b, GN_GROUPS, (c / GN_GROUPS) * h * w))?;
        let mean = g.mean_keepdim(D::Minus1)?;
        let xc = g.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let y = xc
            .broadcast_div(&(var + GN_EPS)?.sqrt()?)?
            .reshape((b, c, h, w))?
            .to_dtype(dt)?;
        Ok(y.broadcast_mul(&self.w.reshape((1, c, 1, 1))?)?
            .broadcast_add(&self.b.reshape((1, c, 1, 1))?)?)
    }
}

struct Resnet {
    norm1: GroupNorm,
    conv1: Conv3x3,
    norm2: GroupNorm,
    conv2: Conv3x3,
    shortcut: Option<Conv1x1>,
}

impl Resnet {
    fn load(cin: usize, cout: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: GroupNorm::load(cin, vb.pp("norm1"))?,
            conv1: Conv3x3::load(cin, cout, vb.pp("conv1"))?,
            norm2: GroupNorm::load(cout, vb.pp("norm2"))?,
            conv2: Conv3x3::load(cout, cout, vb.pp("conv2"))?,
            shortcut: if cin != cout {
                Some(Conv1x1::load(cin, cout, vb.pp("conv_shortcut"))?)
            } else {
                None
            },
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self
            .conv1
            .forward(&candle_nn::ops::silu(&self.norm1.forward(x)?)?)?;
        let h = self
            .conv2
            .forward(&candle_nn::ops::silu(&self.norm2.forward(&h)?)?)?;
        let s = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        Ok((s + h)?)
    }
}

/// Single-head spatial self-attention of the VAE mid block.
struct Attention {
    norm: GroupNorm,
    q: candle_nn::Linear,
    k: candle_nn::Linear,
    v: candle_nn::Linear,
    o: candle_nn::Linear,
    c: usize,
}

impl Attention {
    fn load(c: usize, vb: VarBuilder) -> Result<Self> {
        // sd-vae-ft-mse uses the legacy names; newer exports use to_q/to_k/to_v/to_out.0.
        let legacy = vb.contains_tensor("query.weight");
        let (q, k, v, o) = if legacy {
            ("query", "key", "value", "proj_attn")
        } else {
            ("to_q", "to_k", "to_v", "to_out.0")
        };
        Ok(Self {
            norm: GroupNorm::load(c, vb.pp("group_norm"))?,
            q: candle_nn::linear(c, c, vb.pp(q))?,
            k: candle_nn::linear(c, c, vb.pp(k))?,
            v: candle_nn::linear(c, c, vb.pp(v))?,
            o: candle_nn::linear(c, c, vb.pp(o))?,
            c,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let t = self
            .norm
            .forward(x)?
            .reshape((b, c, h * w))?
            .transpose(1, 2)?
            .contiguous()?; // [B, HW, C]
        let q = self.q.forward(&t)?;
        let k = self.k.forward(&t)?;
        let v = self.v.forward(&t)?;
        let scale = 1.0 / (self.c as f64).sqrt();
        let att =
            candle_nn::ops::softmax_last_dim(&(q.matmul(&k.t()?)? * scale)?.to_dtype(DType::F32)?)?
                .to_dtype(x.dtype())?;
        let y = self.o.forward(&att.matmul(&v)?)?; // [B, HW, C]
        let y = y.transpose(1, 2)?.reshape((b, c, h, w))?;
        Ok((x + y)?)
    }
}

struct Mid {
    r0: Resnet,
    attn: Attention,
    r1: Resnet,
}

impl Mid {
    fn load(c: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            r0: Resnet::load(c, c, vb.pp("resnets.0"))?,
            attn: Attention::load(c, vb.pp("attentions.0"))?,
            r1: Resnet::load(c, c, vb.pp("resnets.1"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.r1.forward(&self.attn.forward(&self.r0.forward(x)?)?)
    }
}

const CH: [usize; 4] = [128, 256, 512, 512];

struct DownBlock {
    resnets: Vec<Resnet>,
    /// Stride-2 conv with diffusers' asymmetric (0, 1, 0, 1) padding.
    down: Option<Conv2d>,
}

pub struct Encoder {
    conv_in: Conv3x3,
    blocks: Vec<DownBlock>,
    mid: Mid,
    norm_out: GroupNorm,
    conv_out: Conv3x3,
    quant: Conv1x1,
}

impl Encoder {
    fn load(vb: VarBuilder, quant: VarBuilder) -> Result<Self> {
        let mut blocks = Vec::new();
        let mut cin = CH[0];
        for (i, &cout) in CH.iter().enumerate() {
            let bvb = vb.pp(format!("down_blocks.{i}"));
            let resnets = (0..2)
                .map(|j| {
                    Resnet::load(
                        if j == 0 { cin } else { cout },
                        cout,
                        bvb.pp(format!("resnets.{j}")),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let down = if i < CH.len() - 1 {
                let cfg = Conv2dConfig {
                    stride: 2,
                    ..Default::default()
                };
                Some(candle_nn::conv2d(
                    cout,
                    cout,
                    3,
                    cfg,
                    bvb.pp("downsamplers.0.conv"),
                )?)
            } else {
                None
            };
            blocks.push(DownBlock { resnets, down });
            cin = cout;
        }
        Ok(Self {
            conv_in: Conv3x3::load(3, CH[0], vb.pp("conv_in"))?,
            blocks,
            mid: Mid::load(512, vb.pp("mid_block"))?,
            norm_out: GroupNorm::load(512, vb.pp("conv_norm_out"))?,
            conv_out: Conv3x3::load(512, 8, vb.pp("conv_out"))?,
            quant: Conv1x1::load(8, 8, quant)?,
        })
    }

    /// Returns the posterior `(mean, std)`.
    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut h = self.conv_in.forward(x)?;
        for b in &self.blocks {
            for r in &b.resnets {
                h = r.forward(&h)?;
            }
            if let Some(d) = &b.down {
                h = d.forward(&h.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?)?;
            }
        }
        let h = self.mid.forward(&h)?;
        let h = self
            .conv_out
            .forward(&candle_nn::ops::silu(&self.norm_out.forward(&h)?)?)?;
        let moments = self.quant.forward(&h)?;
        let mean = moments.narrow(1, 0, 4)?;
        let logvar = moments.narrow(1, 4, 4)?.clamp(-30f32, 20f32)?;
        let std = (logvar * 0.5)?.exp()?;
        Ok((mean, std))
    }
}

struct UpBlock {
    resnets: Vec<Resnet>,
    up: Option<Conv3x3>,
}

pub struct Decoder {
    post_quant: Conv1x1,
    conv_in: Conv3x3,
    mid: Mid,
    blocks: Vec<UpBlock>,
    norm_out: GroupNorm,
    conv_out: Conv3x3,
}

/// Nearest-neighbour 2x upsampling (candle's kernel; faster than broadcast+copy on Metal).
fn upsample2x(x: &Tensor) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    Ok(x.upsample_nearest2d(2 * h, 2 * w)?)
}

impl Decoder {
    fn load(vb: VarBuilder, post_quant: VarBuilder) -> Result<Self> {
        let rev: Vec<usize> = CH.iter().rev().cloned().collect();
        let mut blocks = Vec::new();
        let mut cin = rev[0];
        for (i, &cout) in rev.iter().enumerate() {
            let bvb = vb.pp(format!("up_blocks.{i}"));
            let resnets = (0..3)
                .map(|j| {
                    Resnet::load(
                        if j == 0 { cin } else { cout },
                        cout,
                        bvb.pp(format!("resnets.{j}")),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let up = if i < rev.len() - 1 {
                Some(Conv3x3::load(cout, cout, bvb.pp("upsamplers.0.conv"))?)
            } else {
                None
            };
            blocks.push(UpBlock { resnets, up });
            cin = cout;
        }
        Ok(Self {
            post_quant: Conv1x1::load(4, 4, post_quant)?,
            conv_in: Conv3x3::load(4, 512, vb.pp("conv_in"))?,
            mid: Mid::load(512, vb.pp("mid_block"))?,
            blocks,
            norm_out: GroupNorm::load(CH[0], vb.pp("conv_norm_out"))?,
            conv_out: Conv3x3::load(CH[0], 3, vb.pp("conv_out"))?,
        })
    }

    fn forward(&self, z: &Tensor) -> Result<Tensor> {
        let h = self.conv_in.forward(&self.post_quant.forward(z)?)?;
        let mut h = self.mid.forward(&h)?;
        for b in &self.blocks {
            for r in &b.resnets {
                h = r.forward(&h)?;
            }
            if let Some(up) = &b.up {
                h = up.forward(&upsample2x(&h)?)?;
            }
        }
        self.conv_out
            .forward(&candle_nn::ops::silu(&self.norm_out.forward(&h)?)?)
    }
}

/// `AutoencoderKL` with the fast conv path.
pub struct FastVae {
    encoder: Encoder,
    decoder: Decoder,
}

impl FastVae {
    pub fn load(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            encoder: Encoder::load(vb.pp("encoder"), vb.pp("quant_conv"))?,
            decoder: Decoder::load(vb.pp("decoder"), vb.pp("post_quant_conv"))?,
        })
    }

    /// Posterior sample `mean + std * eps` (unscaled latents).
    pub fn encode_sample(&self, x: &Tensor) -> Result<Tensor> {
        let (mean, std) = self.encoder.forward(x)?;
        Ok((&mean + std * mean.randn_like(0., 1.)?)?)
    }

    /// Posterior mean (deterministic, unscaled latents).
    pub fn encode_mean(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.encoder.forward(x)?.0)
    }

    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        self.decoder.forward(z)
    }
}

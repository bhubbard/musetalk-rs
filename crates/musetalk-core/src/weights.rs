//! Checkpoint inspection and `.pth` -> `.safetensors` conversion.

use anyhow::{bail, Context, Result};
use candle_core::Device;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
}

/// List tensors in a `.safetensors` or PyTorch `.pth/.pt/.bin` checkpoint.
pub fn inspect(path: &Path) -> Result<Vec<TensorInfo>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let mut out: Vec<TensorInfo> = match ext {
        "safetensors" => {
            let t = candle_core::safetensors::load(path, &Device::Cpu)?;
            t.into_iter()
                .map(|(name, t)| TensorInfo {
                    name,
                    shape: t.dims().to_vec(),
                    dtype: format!("{:?}", t.dtype()),
                })
                .collect()
        }
        "pth" | "pt" | "bin" => candle_core::pickle::read_pth_tensor_info(path, false, None)?
            .into_iter()
            .map(|i| TensorInfo {
                name: i.name,
                shape: i.layout.shape().dims().to_vec(),
                dtype: format!("{:?}", i.dtype),
            })
            .collect(),
        other => bail!("unsupported checkpoint format .{other}"),
    };
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Convert a PyTorch pickle checkpoint to safetensors (faster, mmap-able loading).
pub fn convert_to_safetensors(input: &Path, output: &Path) -> Result<usize> {
    let tensors = candle_core::pickle::read_all(input)
        .with_context(|| format!("reading {}", input.display()))?;
    let n = tensors.len();
    let map: HashMap<String, candle_core::Tensor> = tensors.into_iter().collect();
    candle_core::safetensors::save(&map, output)?;
    Ok(n)
}

//! Video I/O through the `ffmpeg`/`ffprobe` CLIs (raw RGB24 pipes).

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

#[derive(Debug, Clone, Copy)]
pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
}

pub fn probe(path: &Path) -> Result<VideoInfo> {
    if !path.exists() {
        bail!("video not found: {}", path.display());
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("failed to run ffprobe")?;
    if !out.status.success() {
        bail!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let s = &v["streams"][0];
    let width = s["width"].as_u64().context("no video stream width")? as usize;
    let height = s["height"].as_u64().context("no video stream height")? as usize;
    Ok(VideoInfo { width, height })
}

/// Frames decoded to a temporary raw RGB24 file for random access (ping-pong looping
/// a long base clip would not fit in RAM).
pub struct FrameStore {
    pub info: VideoInfo,
    pub len: usize,
    path: PathBuf,
    _dir: tempfile::TempDir,
}

impl FrameStore {
    /// Decode `path` at `fps` (MuseTalk is trained at 25 fps) into a raw frame file.
    /// Accepts a still image too (yields a single frame).
    pub fn decode(path: &Path, fps: usize, max_frames: Option<usize>) -> Result<Self> {
        let info = probe(path)?;
        let dir = tempfile::tempdir()?;
        let raw = dir.path().join("frames.rgb");
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-nostdin", "-i"]).arg(path);
        cmd.args([
            "-vf",
            &format!("fps={fps}"),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
        ]);
        if let Some(n) = max_frames {
            cmd.args(["-frames:v", &n.to_string()]);
        }
        let status = cmd
            .arg("-y")
            .arg(&raw)
            .status()
            .context("failed to run ffmpeg")?;
        if !status.success() {
            bail!("ffmpeg failed to decode {}", path.display());
        }
        let bytes = std::fs::metadata(&raw)?.len() as usize;
        let frame = info.width * info.height * 3;
        let len = bytes / frame;
        if len == 0 {
            bail!("{} decoded to zero frames", path.display());
        }
        Ok(Self {
            info,
            len,
            path: raw,
            _dir: dir,
        })
    }

    pub fn frame_bytes(&self) -> usize {
        self.info.width * self.info.height * 3
    }

    pub fn reader(&self) -> Result<FrameReader> {
        Ok(FrameReader {
            file: BufReader::new(File::open(&self.path)?),
            size: self.frame_bytes(),
        })
    }
}

pub struct FrameReader {
    file: BufReader<File>,
    size: usize,
}

impl FrameReader {
    pub fn read(&mut self, index: usize, buf: &mut Vec<u8>) -> Result<()> {
        buf.resize(self.size, 0);
        self.file
            .seek(SeekFrom::Start((index * self.size) as u64))?;
        self.file.read_exact(buf)?;
        Ok(())
    }
}

/// Streams RGB24 frames into ffmpeg (H.264, yuv420p, CRF 18) and muxes the driving audio.
pub struct VideoWriter {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
}

impl VideoWriter {
    pub fn create(output: &Path, info: VideoInfo, fps: usize, audio: &Path) -> Result<Self> {
        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args([
                "-s",
                &format!("{}x{}", info.width, info.height),
                "-r",
                &fps.to_string(),
                "-i",
                "-",
            ])
            .arg("-i")
            .arg(audio)
            .args([
                "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "18", "-pix_fmt",
                "yuv420p",
            ])
            .args([
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
            ])
            .arg(output)
            .stdin(Stdio::piped())
            .spawn()
            .context("failed to spawn ffmpeg encoder")?;
        let stdin = child.stdin.take().map(BufWriter::new);
        Ok(Self { child, stdin })
    }

    pub fn write(&mut self, rgb: &[u8]) -> Result<()> {
        self.stdin
            .as_mut()
            .context("encoder closed")?
            .write_all(rgb)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if let Some(mut s) = self.stdin.take() {
            s.flush()?;
        }
        let status = self.child.wait()?;
        if !status.success() {
            bail!("ffmpeg encoder exited with {status}");
        }
        Ok(())
    }
}

#!/usr/bin/env bash
# Download the checkpoints musetalk-rs needs into ${1:-models}.
# Requires the Hugging Face CLI (`brew install huggingface-cli` or `pipx install huggingface_hub`).
set -euo pipefail
DIR="${1:-models}"
hf download TMElyralab/MuseTalk musetalkV15/unet.pth musetalkV15/musetalk.json --local-dir "$DIR"
hf download stabilityai/sd-vae-ft-mse config.json diffusion_pytorch_model.safetensors --local-dir "$DIR/sd-vae"
hf download openai/whisper-tiny config.json model.safetensors --local-dir "$DIR/whisper-tiny"
hf download opencv/face_detection_yunet face_detection_yunet_2023mar.onnx --local-dir "$DIR/yunet"
echo "Weights ready in $DIR. Optional: musetalk convert $DIR/musetalkV15/unet.pth $DIR/musetalkV15/unet.safetensors"

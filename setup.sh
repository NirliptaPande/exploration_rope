#!/usr/bin/env bash
set -e
export HF_HOME=/workspace/hf_cache
mkdir -p /workspace/rope/results && cd /workspace/rope
pip install -U pip
pip install -U "git+https://github.com/huggingface/diffusers.git" transformers accelerate safetensors sentencepiece protobuf matplotlib
python -c "import torch, diffusers, transformers; print(torch.__version__, diffusers.__version__, transformers.__version__, torch.cuda.get_device_name())"
#!/usr/bin/env bash
# 박스에서 실행: 환경 설치 + 모델 내려받기.
# /workspace 아래만 박스를 꺼도 남으므로 모든 것을 여기에 둔다.
set -euo pipefail

ROOT=/workspace/qwen-real-lora
export HF_HOME=/workspace/hf          # 모델 캐시(약 33GB)를 영구 저장소에 둔다
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$ROOT"/{data,out,logs,compare} "$HF_HOME"
cd "$ROOT"

nvidia-smi --query-gpu=name,memory.total --format=csv
python3 --version

if [ ! -d venv ]; then
  python3 -m venv venv
fi
source venv/bin/activate
pip install -q --upgrade pip
# SimpleTuner: Qwen-Image-2.1 전용 문서와 80GB 프리셋이 있는 학습 도구
pip install -q 'simpletuner[cuda]' hf_transfer pillow
python - <<'PY'
import torch, diffusers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("diffusers", diffusers.__version__)
from diffusers import QwenImage21Pipeline  # 없으면 여기서 실패 -> diffusers 업그레이드 필요
print("QwenImage21Pipeline OK")
PY

# 모델 가중치 (text_encoder 17.5GB + transformer 14.2GB + vae 1.4GB)
huggingface-cli download Qwen/Qwen-Image-2.1 --quiet
du -sh "$HF_HOME"
echo SETUP_DONE

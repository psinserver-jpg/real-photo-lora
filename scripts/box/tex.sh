#!/usr/bin/env bash
# 질감 시험: 해상도(1024/2048) x (base, basevae, pub1024, r12000), 프롬프트 3개
cd /workspace/qwen-real-lora
export PATH=/root/st/bin:$PATH
while pgrep -f "pip install" >/dev/null; do sleep 3; done
echo "[$(date +%T)] tex: pip done" >> logs/run_all.log
python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download("SimpleTuner/Qwen-Image-2.1-LoRA-photo-aesthetics-v3", "checkpoints/1024px/step-10000/pytorch_lora_weights.safetensors", local_dir="pub"))
PY
P=pub/checkpoints/1024px/step-10000::pytorch_lora_weights.safetensors
R=out/real512/checkpoint-12000::pytorch_lora_weights.safetensors
python kit/gen.py --size 1024 --nprompts 3 --out compare/tex1024 --variants base=base basevae=basevae pub1024=$P r12000=$R > logs/gen_tex1024.log 2>&1
echo "[$(date +%T)] tex: 1024 exit $?" >> logs/run_all.log
python kit/gen.py --size 2048 --nprompts 3 --out compare/tex2048 --variants base=base basevae=basevae pub1024=$P r12000=$R > logs/gen_tex2048.log 2>&1
echo "[$(date +%T)] tex: 2048 exit $?" >> logs/run_all.log
echo TEX_DONE >> logs/run_all.log

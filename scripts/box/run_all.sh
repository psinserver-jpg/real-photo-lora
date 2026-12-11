#!/usr/bin/env bash
# 설치 완료 대기 -> 게임 캐릭터 시험 생성 -> 실사 LoRA 학습
cd /workspace/qwen-real-lora
export PATH=/root/st/bin:$PATH
while pgrep -f "pip install simpletuner" >/dev/null; do sleep 3; done
echo "[$(date +%T)] pip done"
L=SimpleTuner/Qwen-Image-2.1-LoRA-photo-aesthetics-v3
python kit/gen.py --prompts kit/prompts_game.json --out compare/game --variants base=base pub512="$L::pytorch_lora_weights.safetensors" > logs/gen_game.log 2>&1
python kit/sheet.py compare/game compare/game_sheet.jpg 768 base pub512
echo "[$(date +%T)] game gen done"
simpletuner train --env real512 > logs/train.log 2>&1
echo "[$(date +%T)] train exited $?"

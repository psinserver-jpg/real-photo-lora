#!/usr/bin/env bash
# 실사 LoRA 학습 (박스에서 실제로 돌린 버전).
# 사전 조건: /root/st venv에 `pip install 'simpletuner[cuda]'`(4.11.0), 데이터는 data/images/*.jpg + *.txt,
#           설정은 config/real512/{config,dataloader,prompts}.json
#
# 이 박스에서 겪은 문제와 설정으로 피한 방법:
#  - torch.compile(inductor)이 C++ 헤더 컴파일에 실패 -> config의 "dynamo_backend": "no"
#  - 기본 attention(kohaku-fa-auto)이 네이티브 확장 빌드에 실패 -> "attention_mechanism": "diffusers"
#  - simpletuner/helpers/models/mageflow/.../text_encoder.py 가 transformers의 바뀐 클래스 이름을
#    import하다 실패 -> Qwen3VLCausalLMOutputWithPast 를 MultimodalCausalLMOutputWithPast 로 대체 import
export PATH=/root/st/bin:$PATH
cd /workspace/qwen-real-lora
mkdir -p logs
simpletuner train --env real512 > logs/train.log 2>&1
echo "[$(date +%T)] train exited $?" >> logs/run_all.log

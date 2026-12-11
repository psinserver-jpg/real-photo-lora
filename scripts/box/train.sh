#!/usr/bin/env bash
export PATH=/root/st/bin:$PATH
cd /workspace/qwen-real-lora
# torch.compile(inductor)에 C++ 컴파일러가 필요하다. 설치 실패 시 컴파일 없이 학습한다.
if ! command -v g++ >/dev/null; then
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq g++ python3-dev) > logs/apt.log 2>&1
fi
if ! command -v g++ >/dev/null; then
  python - <<'PY'
import json; p="config/real512/config.json"; c=json.load(open(p)); c["dynamo_backend"]="no"; json.dump(c,open(p,"w"),indent=1); print("dynamo disabled")
PY
fi
echo "[$(date +%T)] g++: $(command -v g++ || echo none); train start" >> logs/run_all.log
simpletuner train --env real512 > logs/train.log 2>&1
echo "[$(date +%T)] train exited $?" >> logs/run_all.log

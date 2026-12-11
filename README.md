# real-photo-lora

**Built with Qwen** — Qwen-Image-2.1을 사람이 찍은 사진으로 파인튜닝한 실사 LoRA입니다
(fine-tuned from Qwen-Image-2.1).

목표는 생성 이미지의 "AI 티", 특히 피부·옷감에 생기는 자글자글한 미세 질감을 없애는 것이었습니다.

> 비상업 용도 전용입니다. 원본 모델의 Qwen Research License를 따릅니다([LICENSE](LICENSE), [NOTICE](NOTICE)).

## 결론부터

- **이 LoRA는 질감 개선에 거의 효과가 없었습니다.** 구도와 색감이 조금 차분해지는 정도입니다.
- **질감 문제의 주된 원인은 생성 해상도였습니다.** 이 모델의 기본 해상도는 2048×2048인데,
  1536 이하로 생성하면 피부와 옷감이 까슬까슬해집니다. 2048로 생성하면 LoRA 없이도 크게 줄어듭니다.
- 2048로 생성한 뒤 1024로 축소한 결과가 가장 깨끗했습니다.

표본은 작습니다(프롬프트 3~6개, seed 42 하나). 일반화하기 전에 직접 확인해 보세요.

| 비교 | 파일 |
|---|---|
| 해상도별 4배 확대 (1024 / 1536 / 2048 / 2048→1024) | [results/09_resolution_texture.jpg](results/09_resolution_texture.jpg) |
| 1536과 2048의 전체 모습 | [results/10_resolution_overview.jpg](results/10_resolution_overview.jpg) |
| 1536에서 원본 / 공개 LoRA / 학습 단계별 | [results/05_final_overview.jpg](results/05_final_overview.jpg) |
| 1536 원본 크기 크롭 | [results/06_final_crops.jpg](results/06_final_crops.jpg) |
| 1536 질감 3배 확대 | [results/08_texture_zoom.jpg](results/08_texture_zoom.jpg) |
| 게임 캐릭터 6종 (1536) | [results/07_final_game.jpg](results/07_final_game.jpg) |

## 들어 있는 것

| 경로 | 내용 |
|---|---|
| `weights/pytorch_lora_weights.safetensors` | 최종 LoRA (12,000스텝, 약 67MB) |
| `scripts/01_setup.sh` | 환경 설치와 모델 내려받기 |
| `scripts/02_prepare_data.py` | 학습 데이터 수집·캡션 준비 |
| `scripts/03_train.sh`, `scripts/config/real512/` | SimpleTuner 학습 설정 |
| `scripts/04_compare.py` | 원본·LoRA 비교 이미지 생성 |
| `scripts/box/` | 박스에서 실제로 돌린 보조 스크립트(캡션 생성, 비교 시트, 실행 순서) |
| `results/` | 비교 이미지 |

학습 사진은 들어 있지 않습니다. 원본 데이터셋의 재배포 조건 때문에 준비 스크립트만 넣었습니다.

## 학습 조건

| 항목 | 값 |
|---|---|
| 원본 모델 | `Qwen/Qwen-Image-2.1` |
| 학습 도구 | SimpleTuner 4.11.0 |
| LoRA | rank 32, alpha 32 |
| 학습률 / 배치 | 1e-4 / 1 |
| 해상도 | 512px (pixel area) |
| 스텝 | 12,000 |
| 데이터 | 사진 3,000장 (Unsplash Lite, Google HDR+, DOCCI) |
| 캡션 접두어 | `a casual smartphone photo` 또는 `a photo` |
| 장비 | H100 80GB 1대, 약 2시간 |

512px로 학습한 것이 한계였습니다. 문제의 질감은 픽셀 단위 무늬라서 512px 학습으로는 배울 수 없습니다.

## 사용법

```python
import torch
from diffusers import QwenImage21Pipeline

pipe = QwenImage21Pipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16
).to("cuda")
pipe.load_lora_weights("weights", weight_name="pytorch_lora_weights.safetensors")

image = pipe(
    prompt="a photo of a woman in her 30s waiting at a bus stop on an overcast afternoon",
    width=2048, height=2048,          # 기본 해상도. 낮추면 질감이 거칠어집니다
    num_inference_steps=40,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("out.jpg", quality=95)
```

H100에서 2048 한 장에 약 31초, VRAM 약 57GB를 씁니다(1536은 약 16초, 46GB).

## 라이선스

- 원본 모델과 이 LoRA(파생물)는 Qwen Research License를 따르며 **비상업 용도로만** 쓸 수 있습니다.
- 이 저장소의 가중치는 원본 모델을 수정(LoRA 파인튜닝)해 만든 것입니다.

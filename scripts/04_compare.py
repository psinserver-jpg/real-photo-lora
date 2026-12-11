"""비교 이미지 생성 (박스의 kit/gen.py와 동일).
variants: name=spec  (spec: base | basevae | <lora path or repo>[::weight_name][@strength])
예) python 04_compare.py --out compare/final --variants base=base \
      r12000=out/real512/checkpoint-12000::pytorch_lora_weights.safetensors
    python 04_compare.py --prompts prompts_game.json --out compare/game --variants base=base
"""
import argparse, json, time, pathlib, torch
from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline
PROMPTS = [
 "a photo of a woman in her 30s waiting at a bus stop on an overcast afternoon",
 "a candid photo of two friends laughing at a small restaurant table, phone camera",
 "a photo of an old man reading a newspaper on a park bench, late autumn",
 "a photo of a messy home office desk by a window in the morning",
 "a photo of a bowl of ramen on a wooden counter under fluorescent light",
 "a street photo of a rainy city crossing at night with neon signs",
 "a photo of a child riding a bicycle on a suburban street at golden hour",
 "a close-up portrait photo of a man with freckles, natural window light",
]
ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", required=True)
ap.add_argument("--out", default="compare/run")
ap.add_argument("--size", type=int, default=2048)  # 모델 기본 해상도. 1536 이하는 미세 질감이 거칠어짐
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--nprompts", type=int, default=6)
ap.add_argument("--prompts", default="")
a = ap.parse_args()
if a.prompts: PROMPTS = json.load(open(a.prompts))
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16).to("cuda")
orig_vae = pipe.vae
fix_vae = AutoencoderKLQwenImage21.from_pretrained("madebyollin/texture-fix-vae-for-qwen-image-2.1", torch_dtype=torch.bfloat16).to("cuda")
for v in a.variants:
    name, spec = v.split("=", 1)
    pipe.unload_lora_weights()
    pipe.vae = orig_vae if spec == "base" else fix_vae
    if spec not in ("base", "basevae"):
        strength = 1.0
        if "@" in spec: spec, s = spec.rsplit("@", 1); strength = float(s)
        kw = {}
        if "::" in spec: spec, kw["weight_name"] = spec.split("::", 1)
        pipe.load_lora_weights(spec, adapter_name="a", **kw)
        pipe.set_adapters(["a"], adapter_weights=[strength])
    for i, p in enumerate(PROMPTS[:a.nprompts]):
        f = out / f"p{i:02d}_{name}.jpg"
        if f.exists(): continue
        t = time.time()
        im = pipe(prompt=p, width=a.size, height=a.size, num_inference_steps=a.steps,
                  generator=torch.Generator("cuda").manual_seed(a.seed)).images[0].convert("RGB")
        im.save(f, quality=95)
        print(f"{f.name} {time.time()-t:.1f}s vram={torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
print("GEN_DONE", flush=True)

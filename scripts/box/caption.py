"""캡션 없는 사진(Unsplash, HDR+)에 캡션을 만든다. 모델에 들어 있는 Qwen3-VL(텍스트 인코더)을 그대로 쓴다."""
import argparse, glob, pathlib, time, torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
S = glob.glob("/root/.cache/huggingface/hub/models--Qwen--Qwen-Image-2.1/snapshots/*")[0]
proc = AutoProcessor.from_pretrained(S, subfolder="processor"); proc.tokenizer.padding_side = "left"
model = Qwen3VLForConditionalGeneration.from_pretrained(S, subfolder="text_encoder", dtype=torch.bfloat16).to("cuda").eval()
Q = ("Describe this photograph in one or two plain sentences: the main subject, the setting, and the lighting. "
     "Be literal and concrete. Do not mention the camera, the photographer, or image quality.")
PREFIX = {"unsplash": "a photo. ", "hdrplus": "a casual smartphone photo. "}
todo = [p for p in sorted(pathlib.Path("data/images").glob("*.jpg")) if not p.with_suffix(".txt").exists()]
if a.limit: todo = todo[:a.limit]
print("to caption:", len(todo), flush=True)
def load(p):
    im = Image.open(p).convert("RGB"); im.thumbnail((512, 512)); return im
t0 = time.time()
for i in range(0, len(todo), a.bs):
    batch = todo[i:i+a.bs]
    msgs = [[{"role": "user", "content": [{"type": "image", "image": load(p)}, {"type": "text", "text": Q}]}] for p in batch]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=72, do_sample=False)
    txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
    for p, t in zip(batch, txt):
        t = " ".join(t.split())
        if a.limit: print(p.name, "=>", t, flush=True)
        else: p.with_suffix(".txt").write_text(PREFIX[p.name.split("_")[0]] + t)
    if (i // a.bs) % 10 == 0: print(i + len(batch), f"{time.time()-t0:.0f}s", flush=True)
print("CAPTION_DONE", flush=True)

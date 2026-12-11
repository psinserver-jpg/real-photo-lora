"""사람이 찍은 실사 사진 약 3,000장을 모은다 (박스에서 실행).

구성 (AI 이미지 혼입을 피하려고 2022년 이전 + 카메라 EXIF 기준으로 고른다):
  - Unsplash Lite 1,500장 : 전문가풍. 인물 600 + 비인물 900
  - HDR+ (Google)   800장 : 2014~2016년 폰카 일상 사진 -> "스냅 사진" 느낌 담당
  - DOCCI (Google)  700장 : 사물/실내/거리. 얼굴이 블러 처리돼 있어 사람 언급 캡션은 제외

결과: data/images/<source>_<id>.jpg (+ 캡션이 있으면 같은 이름의 .txt)
짧은 변을 1536px로 줄여 저장한다 (업스케일 없음).

사용: python 02_prepare_data.py [--root /workspace/qwen-real-lora/data]
"""
import argparse
import io
import json
import pathlib
import random
import re
import subprocess
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image

S = 1536
PEOPLE = re.compile(
    r"\b(?:man|woman|person|people|girl|boy|men|women|child|children|baby|couple|"
    r"face|lady|guy|kid|kids|someone)\b", re.I)


def save(img, path):
    img = img.convert("RGB")
    w, h = img.size
    k = S / min(w, h)
    if k < 1:
        img = img.resize((round(w * k), round(h * k)), Image.LANCZOS)
    img.save(path, quality=95)


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/qwen-real-lora/data")
    ap.add_argument("--unsplash-people", type=int, default=600)
    ap.add_argument("--unsplash-other", type=int, default=900)
    ap.add_argument("--hdrplus", type=int, default=800)
    ap.add_argument("--docci", type=int, default=700)
    args = ap.parse_args()

    random.seed(0)
    root = pathlib.Path(args.root)
    meta, out = root / "meta", root / "images"
    meta.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    failed = []

    # ---------- 1) Unsplash Lite ----------
    if not (meta / "photos.tsv000").exists():
        sh(f"curl -fsSL -o {meta}/unsplash-lite.zip https://unsplash.com/data/lite/latest")
        with zipfile.ZipFile(meta / "unsplash-lite.zip") as z:  # 박스에 unzip이 없다
            z.extract("photos.tsv000", meta)
    df = pd.read_csv(meta / "photos.tsv000", sep="\t")
    df = df[(df.photo_submitted_at < "2022-01-01") & df.exif_camera_make.notna()
            & (df[["photo_width", "photo_height"]].min(axis=1) >= S)]
    ppl = df.ai_description.fillna("").str.contains(PEOPLE)
    sel = pd.concat([
        df[ppl].sample(min(args.unsplash_people, ppl.sum()), random_state=0),
        df[~ppl].sample(args.unsplash_other, random_state=0),
    ])

    def unsplash(r):
        dst = out / f"unsplash_{r.photo_id}.jpg"
        if dst.exists():
            return
        try:
            side = "w" if r.photo_width <= r.photo_height else "h"
            b = requests.get(f"{r.photo_image_url}?{side}={S}&q=95&fm=jpg&fit=max", timeout=60)
            b.raise_for_status()
            Image.open(io.BytesIO(b.content)).verify()
            dst.write_bytes(b.content)
        except Exception as e:  # 실패는 모아서 마지막에 보고
            failed.append(("unsplash", r.photo_id, repr(e)))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(unsplash, sel.itertuples()))
    print("unsplash done", len(list(out.glob("unsplash_*.jpg"))), flush=True)

    # ---------- 2) HDR+ ----------
    api = "https://storage.googleapis.com/storage/v1/b/hdrplusdata/o"
    pfx, tok = [], None
    while True:
        params = {"prefix": "20171106/results_20171023/", "delimiter": "/", "maxResults": 1000}
        if tok:
            params["pageToken"] = tok
        d = requests.get(api, params=params, timeout=60).json()
        pfx += d.get("prefixes", [])
        tok = d.get("nextPageToken")
        if not tok:
            break
    # 버스트 이름이 <id>_<YYYYMMDD>_... 형태. 테스트 차트/날짜 이상치는 연도로 걸러진다.
    good = []
    for p in pfx:
        parts = p.rstrip("/").split("/")[-1].split("_")
        if len(parts) > 1 and parts[1][:4] in ("2014", "2015", "2016"):
            good.append(p)

    def hdr(p):
        name = p.rstrip("/").split("/")[-1]
        dst = out / f"hdrplus_{name}.jpg"
        if dst.exists():
            return
        try:
            b = requests.get(f"https://storage.googleapis.com/hdrplusdata/{p}final.jpg", timeout=120)
            b.raise_for_status()
            save(Image.open(io.BytesIO(b.content)), dst)
        except Exception as e:
            failed.append(("hdrplus", name, repr(e)))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(hdr, random.sample(good, min(args.hdrplus, len(good)))))
    print("hdrplus done", len(list(out.glob("hdrplus_*.jpg"))), "of", len(good), flush=True)

    # ---------- 3) DOCCI ----------
    base = "https://storage.googleapis.com/docci/data"
    for f in ("docci_descriptions.jsonlines", "docci_metadata.jsonlines", "docci_images.tar.gz"):
        if not (meta / f).exists():
            sh(f"curl -fsSL -o {meta}/{f} {base}/{f}")
    ok = {m["example_id"] for m in map(json.loads, open(meta / "docci_metadata.jsonlines"))
          if min(m["image_width"], m["image_height"]) >= 1024}
    rows = [r for r in map(json.loads, open(meta / "docci_descriptions.jsonlines"))
            if r["example_id"] in ok and not PEOPLE.search(r["description"])]
    pick = {r["image_file"]: r["description"] for r in random.sample(rows, min(args.docci, len(rows)))}
    with tarfile.open(meta / "docci_images.tar.gz") as tf:
        for m in tf:
            name = pathlib.Path(m.name).name
            if name in pick:
                dst = out / f"docci_{name}"
                save(Image.open(tf.extractfile(m)), dst)
                dst.with_suffix(".txt").write_text(pick[name])
    print("docci done", len(list(out.glob("docci_*.jpg"))), flush=True)

    print("TOTAL", len(list(out.glob("*.jpg"))), "images;", len(failed), "failed")
    for f in failed[:20]:
        print("  FAILED", *f)
    print("DATA_DONE")


if __name__ == "__main__":
    main()

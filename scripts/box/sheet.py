"""비교 시트: 행=프롬프트, 열=variant. 사용: python sheet.py <dir> <out.jpg> <cell> name1 name2 ..."""
import sys, pathlib
from PIL import Image, ImageDraw
d, out, cell, names = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
rows = sorted({p.name.split("_")[0] for p in d.glob("p*_*.jpg")})
H = 28
sheet = Image.new("RGB", (cell*len(names), H + cell*len(rows)), "white")
dr = ImageDraw.Draw(sheet)
for j, n in enumerate(names): dr.text((j*cell+8, 8), n, fill="black")
for i, r in enumerate(rows):
    for j, n in enumerate(names):
        f = d / f"{r}_{n}.jpg"
        if f.exists(): sheet.paste(Image.open(f).resize((cell, cell), Image.LANCZOS), (j*cell, H + i*cell))
sheet.save(out, quality=88); print(out, sheet.size)

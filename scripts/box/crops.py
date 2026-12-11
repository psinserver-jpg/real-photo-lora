"""원본 해상도 크롭 시트(질감 확인용): python crops.py <dir> <out.jpg> <rows: p00,p01,..> name1 name2 ..."""
import sys, pathlib
from PIL import Image, ImageDraw
d, out, rows, names = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(","), sys.argv[4:]
C, H = 704, 28
sheet = Image.new("RGB", (C*len(names), H + C*len(rows)), "white"); dr = ImageDraw.Draw(sheet)
for j, n in enumerate(names): dr.text((j*C+8, 8), n, fill="black")
for i, r in enumerate(rows):
    for j, n in enumerate(names):
        f = d / f"{r}_{n}.jpg"
        if f.exists():
            im = Image.open(f); x = (im.width - C)//2; y = int(im.height*0.14)
            sheet.paste(im.crop((x, y, x+C, y+C)), (j*C, H + i*C))
sheet.save(out, quality=90); print(out, sheet.size)

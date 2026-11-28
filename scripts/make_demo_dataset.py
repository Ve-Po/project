"""Create a tiny synthetic image dataset for a code smoke-test only."""
from pathlib import Path
import csv, random
from PIL import Image, ImageDraw, ImageFilter

random.seed(123)
OUT = Path("data/demo")
IMG = OUT / "images"
IMG.mkdir(parents=True, exist_ok=True)
rows = []
classes = ["CELL_A", "CELL_B", "CELL_C"]
for c_idx, cls in enumerate(classes):
    for i in range(36):
        size = 96
        im = Image.new("L", (size, size), color=random.randint(55, 85))
        d = ImageDraw.Draw(im)
        if c_idx == 0:
            d.rectangle((15, 20, 80, 75), outline=190, width=3)
            for x in range(24, 76, 12): d.line((x, 25, x, 70), fill=130, width=2)
        elif c_idx == 1:
            d.ellipse((18, 18, 78, 78), outline=210, width=4)
            d.line((20, 48, 76, 48), fill=135, width=3)
            d.line((48, 20, 48, 76), fill=135, width=3)
        else:
            d.polygon([(48, 12), (82, 48), (48, 84), (14, 48)], outline=220, fill=90)
            d.line((22, 48, 74, 48), fill=170, width=3)
        for _ in range(60):
            x, y = random.randrange(size), random.randrange(size)
            v = random.randrange(70, 180)
            d.point((x, y), fill=v)
        im = im.filter(ImageFilter.GaussianBlur(radius=random.choice([0, 0.2, 0.4])))
        path = IMG / f"{cls.lower()}_{i:03d}.png"
        im.save(path)
        split = "train" if i < 24 else "val" if i < 30 else "test"
        rows.append({"image_path": str(path), "cell_type": cls, "split": split,
                     "group_id": f"{cls}_group_{i//6}", "expected_type": cls, "is_tampered": 0,
                     "cell_id": f"{cls}_{i:03d}"})
with (OUT / "cells.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
print(f"Created {len(rows)} synthetic demo images: {OUT / 'cells.csv'}")
print("WARNING: synthetic data is for software smoke-tests only, not for scientific claims.")

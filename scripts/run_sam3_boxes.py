import argparse
from pathlib import Path
import pandas as pd
from semguard.data import load_manifest
from semguard.sam3_adapter import Sam3BoxSegmenter

p = argparse.ArgumentParser(description="Apply official SAM 3 box prompts to selected aligned cells.")
p.add_argument("--csv", required=True)
p.add_argument("--output-dir", required=True)
p.add_argument("--limit", type=int, default=50)
p.add_argument("--device", default="cuda")
p.add_argument("--confidence-threshold", type=float, default=0.25)
a = p.parse_args()
df = load_manifest(a.csv)
need = {"x1", "y1", "x2", "y2"}
if not need.issubset(df.columns): raise SystemExit(f"CSV должен содержать координаты {sorted(need)}")
segmenter = Sam3BoxSegmenter(a.device, a.confidence_threshold)
out_dir = Path(a.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
rows = []
for i, row in df.head(a.limit).iterrows():
    bbox = tuple(int(round(float(row[c]))) for c in ("x1", "y1", "x2", "y2"))
    mask, score, roi_image, local_bbox = segmenter.segment_box(str(row.image_path), bbox)
    item = row.to_dict(); item["sam3_score"] = score
    if mask is None:
        item["sam3_mask_path"] = ""; item["sam3_image_path"] = ""
    else:
        prefix = out_dir / f"cell_{i:07d}"
        mp, ip = segmenter.save_masked_crop(roi_image, mask, local_bbox, str(prefix))
        item["sam3_mask_path"] = mp; item["sam3_image_path"] = ip
    rows.append(item)
    print(f"{i}: score={score:.3f}")
pd.DataFrame(rows).to_csv(out_dir / "sam3_manifest.csv", index=False)
print(f"Saved: {out_dir / 'sam3_manifest.csv'}")

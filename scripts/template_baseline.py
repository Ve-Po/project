import argparse
from pathlib import Path
import pandas as pd
from semguard.data import load_manifest
from semguard.baseline import build_templates, score_against_expected

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True)
p.add_argument("--output", required=True)
p.add_argument("--split", default="test")
p.add_argument("--image-size", type=int, default=128)
p.add_argument("--max-per-class", type=int, default=100)
a = p.parse_args()
df = load_manifest(a.csv)
if "split" not in df: raise SystemExit("CSV должен содержать split")
templates = build_templates(df, a.image_size, a.max_per_class)
test = df[df.split.astype(str).str.lower() == a.split.lower()].copy()
result = score_against_expected(test, templates, a.image_size)
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
result.to_csv(a.output, index=False)
print(f"Saved template scores for {len(result)} rows: {a.output}")

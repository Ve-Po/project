import argparse
from pathlib import Path
from semguard.data import load_manifest
from semguard.geometry import crop_manifest_rows

p = argparse.ArgumentParser(description="Crop cell images using already aligned SEM pixel boxes.")
p.add_argument("--csv", required=True)
p.add_argument("--output-dir", required=True)
p.add_argument("--write-updated-csv", default=None)
a = p.parse_args()
df = load_manifest(a.csv)
out = crop_manifest_rows(df, a.output_dir)
if a.write_updated_csv:
    Path(a.write_updated_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.write_updated_csv, index=False)
print(f"Saved {len(out)} crops to {a.output_dir}")

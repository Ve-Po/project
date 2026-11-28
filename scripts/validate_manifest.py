import argparse
from semguard.data import load_manifest, validate_manifest

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True)
p.add_argument("--skip-file-check", action="store_true")
a = p.parse_args()
df = load_manifest(a.csv)
errors = validate_manifest(df, check_files=not a.skip_file_check)
print(f"Rows: {len(df)}")
print(f"Classes: {df.cell_type.nunique()}")
print(df.cell_type.value_counts().to_string())
if "split" in df:
    print("\nSplit counts:")
    print(df.split.value_counts().to_string())
if errors:
    for e in errors: print("ERROR:", e)
    raise SystemExit(1)
print("Manifest OK")

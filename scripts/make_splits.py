import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from semguard.data import load_manifest

p = argparse.ArgumentParser(description="Group-aware train/val/test split.")
p.add_argument("--csv", required=True)
p.add_argument("--group-column", default="group_id")
p.add_argument("--output", required=True)
p.add_argument("--test-size", type=float, default=0.15)
p.add_argument("--val-size", type=float, default=0.15)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
df = load_manifest(a.csv)
if a.group_column not in df:
    raise SystemExit(f"Нет group column {a.group_column}; нельзя гарантировать group split")
groups = df[a.group_column].fillna(df.index.astype(str)).astype(str)
if groups.nunique() < 3:
    raise SystemExit("Нужно минимум 3 независимые группы для train/val/test. Не делайте случайный split по ячейкам одного тайла.")
gss1 = GroupShuffleSplit(n_splits=1, test_size=a.test_size, random_state=a.seed)
trainval_idx, test_idx = next(gss1.split(df, groups=groups))
trainval = df.iloc[trainval_idx].copy()
test = df.iloc[test_idx].copy()
relative_val = a.val_size / (1.0 - a.test_size)
gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=a.seed + 1)
train_idx2, val_idx2 = next(gss2.split(trainval, groups=groups.iloc[trainval_idx]))
train = trainval.iloc[train_idx2].copy()
val = trainval.iloc[val_idx2].copy()
for part, name in [(train, "train"), (val, "val"), (test, "test")]:
    part["split"] = name
out = pd.concat([train, val, test]).sort_index()
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.output, index=False)
print(out.groupby("split")[a.group_column].nunique())
print(out.groupby("split").size())
print("Class counts by split:")
print(pd.crosstab(out["cell_type"], out["split"]))

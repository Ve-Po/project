import argparse
from pathlib import Path
import pandas as pd
from semguard.metrics import binary_metrics, threshold_for_target_recall


def load_scores(path, score_col, label="is_tampered"):
    df = pd.read_csv(path)
    required = {score_col, label}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: need columns {sorted(required)}")
    df = df[df[score_col].notna() & df[label].notna()].copy()
    return df[label].astype(int).tolist(), df[score_col].astype(float).tolist()


def main():
    p = argparse.ArgumentParser(description="Calibrate each detector on validation, compare once on test.")
    p.add_argument("--nn-val", required=True)
    p.add_argument("--nn-test", required=True)
    p.add_argument("--template-val", required=True)
    p.add_argument("--template-test", required=True)
    p.add_argument("--target-recall", type=float, default=0.95)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    methods = {
        "neural_expected_class": (a.nn_val, a.nn_test, "anomaly_score"),
        "median_template": (a.template_val, a.template_test, "template_anomaly_score"),
    }
    rows = []
    for name, (val_path, test_path, col) in methods.items():
        yv, sv = load_scores(val_path, col)
        yt, st = load_scores(test_path, col)
        threshold = threshold_for_target_recall(yv, sv, a.target_recall)
        metrics = binary_metrics(yt, st, threshold)
        rows.append({"method": name, "target_recall_on_val": a.target_recall, **metrics})
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score, average_precision_score
from .data import CellDataset
from .models import create_model


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = create_model(checkpoint["model_name"], len(checkpoint["class_to_idx"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def evaluate_manifest(frame: pd.DataFrame, checkpoint_path: str, split: str, output_dir: str,
                      batch_size: int = 32, num_workers: int = 0):
    if "split" not in frame:
        raise ValueError("В манифесте нет split")
    df = frame[frame["split"].astype(str).str.lower() == split.lower()].copy()
    if df.empty:
        raise ValueError(f"Нет строк для split={split}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_labels = list(range(len(class_to_idx)))
    class_names = [idx_to_class[i] for i in class_labels]
    unknown = set(df["cell_type"].astype(str)) - set(class_to_idx)
    if unknown:
        raise ValueError(f"В выборке есть классы, отсутствующие при обучении: {sorted(unknown)}")
    ds = CellDataset(df, class_to_idx, ckpt.get("image_size", 128), train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    probs_all, preds_all = [], []
    with torch.inference_mode():
        for images, _ in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_all.extend(probs)
            preds_all.extend(probs.argmax(1).tolist())
    y_true = [class_to_idx[str(x)] for x in df["cell_type"]]
    y_pred = preds_all
    report = classification_report(
        y_true, y_pred, labels=class_labels, target_names=class_names,
        output_dict=True, zero_division=0
    )
    metrics = {
        "split": split,
        "n": len(df),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_labels).tolist(),
        "class_order": class_names,
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred = df.copy().reset_index(drop=True)
    pred["predicted_type"] = [idx_to_class[i] for i in y_pred]
    pred["confidence"] = [float(p.max()) for p in probs_all]
    pred["anomaly_score"] = np.nan
    if "expected_type" in pred.columns:
        scores = []
        for row, probs in zip(pred.itertuples(), probs_all):
            expected = getattr(row, "expected_type")
            if pd.isna(expected) or str(expected) not in class_to_idx:
                scores.append(np.nan)
            else:
                scores.append(float(1.0 - probs[class_to_idx[str(expected)]]))
        pred["anomaly_score"] = scores
    pred.to_csv(out / "predictions.csv", index=False)
    if "is_tampered" in pred.columns and pred["anomaly_score"].notna().all():
        valid = pred["is_tampered"].notna()
        y = pred.loc[valid, "is_tampered"].astype(int).to_numpy()
        scores = pred.loc[valid, "anomaly_score"].astype(float).to_numpy()
        if len(np.unique(y)) == 2:
            metrics["tamper_detection"] = {
                "roc_auc": float(roc_auc_score(y, scores)),
                "average_precision": float(average_precision_score(y, scores)),
                "warning": "Choose detection threshold on validation split; do not optimize it on test."
            }
    (out / "classification_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("split", "n", "accuracy", "macro_f1")}, indent=2))
    return pred, metrics

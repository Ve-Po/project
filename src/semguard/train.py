from __future__ import annotations
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from .data import CellDataset, build_class_mapping
from .models import create_model


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, y_true, y_pred = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        losses.append(float(loss.item()))
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().tolist())
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0,
    }


def train_from_manifest(frame, model_name: str, output_dir: str | Path, epochs=30, batch_size=32,
                        image_size=128, lr=1e-4, weight_decay=1e-4, pretrained=True,
                        num_workers=0, seed=42):
    seed_everything(seed)
    if "split" not in frame.columns:
        raise ValueError("В манифесте нет split. Сначала запустите scripts/make_splits.py")
    train_df = frame[frame["split"].astype(str).str.lower() == "train"].copy()
    val_df = frame[frame["split"].astype(str).str.lower().isin(["val", "validation"])].copy()
    if train_df.empty or val_df.empty:
        raise ValueError("Нужны непустые train и val split")
    class_to_idx = build_class_mapping(train_df)
    unknown = set(val_df["cell_type"].astype(str)) - set(class_to_idx)
    if unknown:
        raise ValueError(f"В val есть классы, отсутствующие в train: {sorted(unknown)}")
    train_ds = CellDataset(train_df, class_to_idx, image_size=image_size, train=True)
    val_ds = CellDataset(val_df, class_to_idx, image_size=image_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(model_name, len(class_to_idx), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        tr = _run_epoch(model, train_loader, criterion, device, optimizer)
        va = _run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train": tr, "val": va})
        print(f"Epoch {epoch:03d}/{epochs} | train loss={tr['loss']:.4f} f1={tr['macro_f1']:.4f} | val loss={va['loss']:.4f} f1={va['macro_f1']:.4f}")
        if va["macro_f1"] > best_f1:
            best_f1 = va["macro_f1"]
            torch.save({
                "model_name": model_name,
                "state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "image_size": image_size,
                "pretrained": pretrained,
                "best_val_macro_f1": best_f1,
                "seed": seed,
            }, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {out / 'best.pt'}")
    return out / "best.pt"

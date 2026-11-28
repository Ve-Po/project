from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from .data import pad_to_square


def _read_gray(path: str, size: int) -> np.ndarray:
    with Image.open(path) as im:
        gray = pad_to_square(im.convert("L"), size)
        return np.asarray(gray, dtype=np.uint8)


def build_templates(frame: pd.DataFrame, image_size: int = 128, max_per_class: int = 100) -> dict[str, np.ndarray]:
    train = frame[frame["split"].astype(str).str.lower() == "train"]
    templates = {}
    for class_name, group in train.groupby("cell_type"):
        imgs = [_read_gray(p, image_size) for p in group["image_path"].astype(str).head(max_per_class)]
        if not imgs:
            continue
        templates[str(class_name)] = np.median(np.stack(imgs), axis=0).astype(np.uint8)
    return templates


def score_against_expected(frame: pd.DataFrame, templates: dict[str, np.ndarray], image_size=128) -> pd.DataFrame:
    if "expected_type" not in frame:
        raise ValueError("Для baseline нужен столбец expected_type")
    rows = []
    for row in frame.itertuples(index=False):
        expected = str(getattr(row, "expected_type"))
        if expected not in templates:
            score = np.nan
        else:
            img = _read_gray(str(getattr(row, "image_path")), image_size)
            # Mean absolute intensity difference normalized to [0,1]. It is a
            # transparent baseline, not a full reproduction of ChipSuite.
            score = float(np.mean(cv2.absdiff(img, templates[expected])) / 255.0)
        rows.append(score)
    out = frame.copy().reset_index(drop=True)
    out["template_anomaly_score"] = rows
    return out

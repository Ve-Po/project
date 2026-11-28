from pathlib import Path
import cv2
import pandas as pd


def crop_manifest_rows(frame: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
    needed = {"image_path", "x1", "y1", "x2", "y2"}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"Для crop отсутствуют колонки: {sorted(missing)}")
    out_dir = Path(output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    result = frame.copy()
    new_paths = []
    for i, row in result.iterrows():
        img = cv2.imread(str(row["image_path"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Не удалось прочитать SEM-тайл: {row['image_path']}")
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(float(row[c]))) for c in ("x1", "y1", "x2", "y2")]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Некорректный bbox в строке {i}: {(x1,y1,x2,y2)}")
        crop = img[y1:y2, x1:x2]
        target = out_dir / f"cell_{i:07d}.png"
        if not cv2.imwrite(str(target), crop):
            raise IOError(f"Не удалось сохранить {target}")
        new_paths.append(str(target.resolve()))
    result["source_tile_path"] = result["image_path"]
    result["image_path"] = new_paths
    return result

import numpy as np
import pandas as pd
import cv2
from semguard.geometry import crop_manifest_rows


def test_crop_manifest_rows(tmp_path):
    img = np.zeros((40, 50, 3), dtype=np.uint8)
    img[10:30, 15:35] = 255
    source = tmp_path / "tile.png"
    cv2.imwrite(str(source), img)
    df = pd.DataFrame([{"image_path": str(source), "x1": 15, "y1": 10, "x2": 35, "y2": 30, "cell_type": "A"}])
    result = crop_manifest_rows(df, tmp_path / "crops")
    crop = cv2.imread(result.iloc[0].image_path)
    assert crop.shape[:2] == (20, 20)
    assert crop.mean() == 255

"""Optional SAM 3 adapter. Import this only inside the dedicated SAM 3 environment."""
from pathlib import Path
import numpy as np
from PIL import Image


class Sam3BoxSegmenter:
    def __init__(self, device: str = "cuda", confidence_threshold: float = 0.25, context_scale: float = 2.5):
        try:
            import torch
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:
            raise RuntimeError(
                "SAM 3 не установлен в текущем окружении. Установите официальный "
                "facebookresearch/sam3 в отдельное Python 3.12+ окружение."
            ) from exc
        self.torch = torch
        self.device = device if device == "cpu" or torch.cuda.is_available() else "cpu"
        self.context_scale = max(float(context_scale), 1.2)
        self.model = build_sam3_image_model()
        self.model.eval()
        self.processor = Sam3Processor(self.model, device=self.device, confidence_threshold=confidence_threshold)

    def segment_box(self, image_path: str, box_xyxy: tuple[float, float, float, float]):
        full_image = Image.open(image_path).convert("RGB")
        width, height = full_image.size
        x1, y1, x2, y2 = box_xyxy
        x1 = max(0, min(width, int(round(x1))))
        x2 = max(0, min(width, int(round(x2))))
        y1 = max(0, min(height, int(round(y1))))
        y2 = max(0, min(height, int(round(y2))))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Некорректный box_xyxy")

        # Use a local context ROI so a small standard cell does not disappear
        # when SAM 3 resizes a large stitched SEM tile to its inference resolution.
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        roi_w = min(width, max(bw, int(round(bw * self.context_scale))))
        roi_h = min(height, max(bh, int(round(bh * self.context_scale))))
        rx1 = max(0, int(round(cx - roi_w / 2)))
        ry1 = max(0, int(round(cy - roi_h / 2)))
        rx2 = min(width, rx1 + roi_w)
        ry2 = min(height, ry1 + roi_h)
        rx1 = max(0, rx2 - roi_w)
        ry1 = max(0, ry2 - roi_h)
        roi = full_image.crop((rx1, ry1, rx2, ry2))
        roi_width, roi_height = roi.size
        lx1, ly1, lx2, ly2 = x1-rx1, y1-ry1, x2-rx1, y2-ry1

        # SAM3 image processor expects [center_x, center_y, width, height],
        # with all values normalized to [0,1].
        box_cxcywh = [
            ((lx1 + lx2) / 2) / roi_width,
            ((ly1 + ly2) / 2) / roi_height,
            (lx2 - lx1) / roi_width,
            (ly2 - ly1) / roi_height,
        ]
        state = self.processor.set_image(roi)
        output = self.processor.add_geometric_prompt(box_cxcywh, True, state)
        masks = output.get("masks")
        scores = output.get("scores")
        if masks is None or masks.shape[0] == 0:
            return None, 0.0, roi, (lx1, ly1, lx2, ly2)
        masks_np = masks.detach().cpu().numpy()
        if masks_np.ndim == 4:
            masks_np = masks_np[:, 0]
        scores_np = scores.detach().cpu().numpy() if scores is not None else np.ones(len(masks_np))
        idx = int(np.argmax(scores_np))
        mask = masks_np[idx].astype(bool)
        return mask, float(scores_np[idx]), roi, (lx1, ly1, lx2, ly2)

    @staticmethod
    def save_masked_crop(roi_image: Image.Image, mask: np.ndarray,
                         cell_bbox_in_roi: tuple[int, int, int, int], output_prefix: str):
        x1, y1, x2, y2 = cell_bbox_in_roi
        mask_crop = mask[y1:y2, x1:x2]
        image_crop = np.asarray(roi_image.convert("RGB"))[y1:y2, x1:x2].copy()
        if image_crop.size == 0 or mask_crop.size == 0:
            raise ValueError("Маска не пересекается с bbox")
        fill = np.median(image_crop.reshape(-1, 3), axis=0).astype(np.uint8)
        image_crop[~mask_crop] = fill
        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask_crop.astype(np.uint8) * 255).save(str(prefix) + "_mask.png")
        Image.fromarray(image_crop).save(str(prefix) + "_sam3.png")
        return str(prefix) + "_mask.png", str(prefix) + "_sam3.png"

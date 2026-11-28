from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

REQUIRED_COLUMNS = {"image_path", "cell_type"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_manifest(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {sorted(missing)}")
    if df.empty:
        raise ValueError("CSV пустой")
    df = df.copy()

    def resolve_path(value):
        p = Path(str(value))
        if p.is_absolute():
            return str(p)
        candidates = [Path.cwd() / p, csv_path.resolve().parent / p]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate.resolve())
        return str((Path.cwd() / p).resolve())

    df["image_path"] = df["image_path"].map(resolve_path)
    df["cell_type"] = df["cell_type"].astype(str)
    return df


def validate_manifest(df: pd.DataFrame, check_files: bool = True) -> list[str]:
    errors = []
    for col in REQUIRED_COLUMNS:
        if col not in df:
            errors.append(f"missing column: {col}")
    if df.empty:
        errors.append("manifest is empty")
        return errors
    if df["cell_type"].isna().any():
        errors.append("cell_type contains empty values")
    if check_files:
        missing = [p for p in df["image_path"].astype(str) if not Path(p).is_file()]
        if missing:
            errors.append(f"{len(missing)} image file(s) missing; first: {missing[0]}")
    return errors


def pad_to_square(image: Image.Image, size: int = 128) -> Image.Image:
    image = ImageOps.grayscale(image)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    corners = [(0, 0), (image.width-1, 0), (0, image.height-1), (image.width-1, image.height-1)]
    background = int(sum(image.getpixel(point) for point in corners) / len(corners))
    canvas = Image.new("L", (size, size), color=background)
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


class CellDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, class_to_idx: dict[str, int], image_size: int = 128, train: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            # Torchvision ImageNet weights and DINOv2 expect ImageNet normalization.
            # SEM input is grayscale, duplicated into RGB channels.
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        self.train_transform = transforms.Compose([
            transforms.RandomApply([transforms.RandomRotation(degrees=5)], p=0.35),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply([transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05))], p=0.35),
        ]) if train else None
        self.image_size = image_size

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        path = Path(str(row["image_path"]))
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as im:
            image = pad_to_square(im.convert("L"), self.image_size).convert("RGB")
        if self.train_transform is not None:
            image = self.train_transform(image)
        x = self.to_tensor(image)
        y = self.class_to_idx[str(row["cell_type"])]
        return x, y


def build_class_mapping(frame: pd.DataFrame) -> dict[str, int]:
    names = sorted(frame["cell_type"].astype(str).unique().tolist())
    if len(names) < 2:
        raise ValueError("Для классификации нужны минимум два класса")
    return {name: idx for idx, name in enumerate(names)}

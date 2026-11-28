import argparse
from semguard.data import load_manifest, validate_manifest
from semguard.train import train_from_manifest
from semguard.models import MODEL_NAMES

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True)
p.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--image-size", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--weight-decay", type=float, default=1e-4)
p.add_argument("--output-dir", required=True)
p.add_argument("--no-pretrained", action="store_true")
p.add_argument("--num-workers", type=int, default=0)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
df = load_manifest(a.csv)
errs = validate_manifest(df)
if errs: raise SystemExit("\n".join(errs))
train_from_manifest(df, a.model, a.output_dir, a.epochs, a.batch_size, a.image_size, a.lr,
                    a.weight_decay, not a.no_pretrained, a.num_workers, a.seed)

import argparse
from pathlib import Path
from semguard.data import load_manifest, validate_manifest
from semguard.models import MODEL_NAMES
from semguard.train import train_from_manifest
from semguard.evaluate import evaluate_manifest


def main():
    p = argparse.ArgumentParser(description="Train/evaluate several classifier architectures on the same split.")
    p.add_argument("--csv", required=True)
    p.add_argument("--models", nargs="+", default=["resnet18", "efficientnet_b0", "convnext_tiny"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output-dir", default="runs/benchmark")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    a = p.parse_args()
    for name in a.models:
        if name not in MODEL_NAMES:
            raise SystemExit(f"Unknown model {name}; choices: {MODEL_NAMES}")
    frame = load_manifest(a.csv)
    errors = validate_manifest(frame)
    if errors: raise SystemExit("\n".join(errors))
    summary = []
    for name in a.models:
        out = Path(a.output_dir) / name
        checkpoint = train_from_manifest(
            frame, name, out, epochs=a.epochs, batch_size=a.batch_size,
            pretrained=not a.no_pretrained, num_workers=a.num_workers, seed=a.seed
        )
        _, metrics = evaluate_manifest(frame, str(checkpoint), "test", out / "test", num_workers=a.num_workers)
        summary.append({"model": name, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "checkpoint": str(checkpoint)})
    import pandas as pd
    result = pd.DataFrame(summary).sort_values("macro_f1", ascending=False)
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    result.to_csv(Path(a.output_dir) / "benchmark_summary.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

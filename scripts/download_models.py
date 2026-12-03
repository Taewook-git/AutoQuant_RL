from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and save pretrained encoder checkpoints for PTQ evaluation")
    parser.add_argument("--out", type=Path, default=Path("outputs/models"))
    parser.add_argument("--models", nargs="*", default=["bert", "vit", "clip"], choices=["bert", "vit", "clip"])
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForSequenceClassification, ViTForImageClassification, CLIPModel  # type: ignore

    if "bert" in args.models:
        path = args.out / "bert-base-uncased"
        model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
        model.save_pretrained(path)
        print(f"Saved BERT to {path}")
    if "vit" in args.models:
        path = args.out / "vit-base-patch16-224"
        model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")
        model.save_pretrained(path)
        print(f"Saved ViT to {path}")
    if "clip" in args.models:
        path = args.out / "clip-vit-base-patch16"
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")
        model.save_pretrained(path)
        print(f"Saved CLIP to {path}")


if __name__ == "__main__":
    main()


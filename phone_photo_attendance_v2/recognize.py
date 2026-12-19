"""Rank enrolled identities for a single already-cropped face image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from model import ScratchArcFace


def load_crop(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.fit(source.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()


def main():
    parser = argparse.ArgumentParser(description="Rank classes for one cropped face; score is cosine similarity, not probability.")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "scratch_arcface.pt")
    parser.add_argument("--image", type=Path, required=True, help="Image containing one already-cropped face")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not args.image.is_file():
        raise SystemExit("Checkpoint or input face crop does not exist.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device)
    names = checkpoint["class_names"]
    model = ScratchArcFace(
        num_classes=len(names),
        embedding_dim=checkpoint["embedding_dim"],
        scale=checkpoint["arcface_scale"],
        margin=checkpoint["arcface_margin"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.inference_mode():
        crop = load_crop(args.image, checkpoint["image_size"]).to(device)
        embedding = model.encoder(crop)
        scores = F.linear(embedding, F.normalize(model.arcface.weight))
        k = min(max(1, args.top_k), len(names))
        values, indices = scores.topk(k, dim=1)
    for index, score in zip(indices[0].tolist(), values[0].tolist()):
        print(f"{names[index]}\tcosine_similarity={score:.4f}")
    print("Scores are not calibrated probabilities. Set an unknown/review threshold using separate validation captures.")


if __name__ == "__main__":
    main()

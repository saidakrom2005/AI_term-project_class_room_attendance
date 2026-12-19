"""Train the scratch ArcFace recognizer from folder-labeled face crops."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import FaceCropDataset, identity_folders
from model import ScratchArcFace


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> int:
    return int((logits.argmax(dim=1) == labels).sum().item())


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            _, logits = model(images, labels if training else None)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        batch = labels.size(0)
        total_loss += float(loss.item()) * batch
        total_correct += accuracy(logits.detach(), labels)
        total_samples += batch
    return total_loss / max(1, total_samples), total_correct / max(1, total_samples)


def main():
    parser = argparse.ArgumentParser(description="Train a face recognizer from scratch with an ArcFace margin head.")
    parser.add_argument("--train-dir", type=Path, required=True, help="Identity folders of already-cropped faces")
    parser.add_argument("--val-dir", type=Path, help="Optional separate-session validation folders")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "scratch_arcface.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    args = parser.parse_args()

    if not args.train_dir.is_dir():
        raise SystemExit(f"Training folder does not exist: {args.train_dir}")
    if args.val_dir and not args.val_dir.is_dir():
        raise SystemExit(f"Validation folder does not exist: {args.val_dir}")
    if args.epochs < 1 or args.batch_size < 2:
        raise SystemExit("Use at least one epoch and a batch size of 2 or more.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    class_names = [path.name for path in identity_folders(args.train_dir)]
    if len(class_names) < 2:
        raise SystemExit("ArcFace training needs at least two identity folders with face crops.")

    train_data = FaceCropDataset(args.train_dir, class_names, args.image_size, augment=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=len(train_data) % args.batch_size == 1)
    val_loader = None
    if args.val_dir:
        val_data = FaceCropDataset(args.val_dir, class_names, args.image_size, augment=False)
        val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ScratchArcFace(len(class_names), args.embedding_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_metric = float("inf") if val_loader is None else -1.0

    print(f"Training from random initialization on {len(class_names)} identities / {len(train_data)} face crops using {device}.")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        if val_loader:
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
            metric = val_acc
            print(f"epoch {epoch:03d}/{args.epochs}  train loss {train_loss:.4f} acc {train_acc:.3f}  val loss {val_loss:.4f} acc {val_acc:.3f}")
        else:
            metric = train_loss
            print(f"epoch {epoch:03d}/{args.epochs}  train loss {train_loss:.4f} acc {train_acc:.3f}  (no validation set)")
        improved = metric > best_metric if val_loader else metric < best_metric
        if improved:
            best_metric = metric
            torch.save({
                "state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "embedding_dim": args.embedding_dim,
                "arcface_scale": 32.0,
                "arcface_margin": 0.5,
                "trained_from_scratch": True,
            }, args.output)
    print(f"Saved best checkpoint to {args.output}")
    if val_loader is None:
        print("Training accuracy is not a generalization result. Capture a separate session for validation before relying on this model.")


if __name__ == "__main__":
    main()

"""Train a closed-set scratch ArcFace recognizer from labeled face crops."""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler

from recognition import ArcFaceHead, FaceCropDataset, ScratchFaceEncoder, list_labeled_faces, split_samples


def evaluate(encoder,head,loader,device):
    encoder.eval(); head.eval(); total=correct=0; loss_sum=0.0
    with torch.inference_mode():
        for images,labels in loader:
            images=images.to(device); labels=labels.to(device)
            embeddings=encoder(images); logits=head(embeddings)
            loss_sum+=nn.functional.cross_entropy(logits,labels,reduction="sum").item()
            correct+=(logits.argmax(1)==labels).sum().item(); total+=labels.numel()
    return loss_sum/max(total,1),correct/max(total,1)


def main():
    parser=argparse.ArgumentParser(description="Train random-initialized CNN + ArcFace on face crops.")
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parent.parent/"datasets"/"faces",help="Parent folder containing the selected identity folders")
    parser.add_argument("--identity-folders",nargs="+",required=True,help="Selected direct child folders in the private dataset; provide their local folder names")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_arcface_students.pt")
    parser.add_argument("--epochs",type=int,default=50); parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--image-size",type=int,default=112); parser.add_argument("--embedding-dim",type=int,default=256)
    parser.add_argument("--learning-rate",type=float,default=.001); parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--workers",type=int,default=0); parser.add_argument("--device",default="auto")
    args=parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    samples=list_labeled_faces(args.data,args.identity_folders)
    class_names=sorted({identity for _,identity in samples})
    class_to_index={name:i for i,name in enumerate(class_names)}
    train_samples,val_samples,test_samples=split_samples(samples,args.seed)
    counts=Counter(identity for _,identity in samples)
    print(f"Images: {len(samples)} across {len(class_names)} identities")
    print("Training identities (only these folders):",", ".join(class_names))
    print(f"Split: train {len(train_samples)}, validation {len(val_samples)}, test {len(test_samples)} (test is not used for model selection)")
    print("Per-identity images:",", ".join(f"{name}={counts[name]}" for name in class_names))
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    train_counts=Counter(identity for _,identity in train_samples)
    sample_weights=[1.0/train_counts[identity] for _,identity in train_samples]
    sampler=WeightedRandomSampler(sample_weights,num_samples=len(train_samples),replacement=True)
    train_loader=DataLoader(FaceCropDataset(train_samples,class_to_index,args.image_size,True),batch_size=args.batch_size,sampler=sampler,num_workers=args.workers,pin_memory=device.type=="cuda")
    val_loader=DataLoader(FaceCropDataset(val_samples,class_to_index,args.image_size),batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=device.type=="cuda")
    encoder=ScratchFaceEncoder(args.embedding_dim).to(device)
    head=ArcFaceHead(args.embedding_dim,len(class_names)).to(device)
    optimizer=torch.optim.AdamW([*encoder.parameters(),*head.parameters()],lr=args.learning_rate,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    best_accuracy=-1.0
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,args.epochs+1):
        encoder.train(); head.train(); loss_total=correct=seen=0
        for images,labels in train_loader:
            images=images.to(device); labels=labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            embeddings=encoder(images); logits=head(embeddings,labels)
            loss=nn.functional.cross_entropy(logits,labels)
            loss.backward(); nn.utils.clip_grad_norm_([*encoder.parameters(),*head.parameters()],5.0)
            optimizer.step()
            loss_total+=loss.item()*labels.size(0); correct+=(logits.argmax(1)==labels).sum().item(); seen+=labels.size(0)
        scheduler.step()
        val_loss,val_accuracy=evaluate(encoder,head,val_loader,device)
        print(f"epoch {epoch:03d}/{args.epochs} train_loss={loss_total/max(seen,1):.4f} train_acc={correct/max(seen,1):.3f} val_loss={val_loss:.4f} val_acc={val_accuracy:.3f}")
        if val_accuracy>best_accuracy:
            best_accuracy=val_accuracy
            torch.save({"state_dict":encoder.state_dict(),"head_state_dict":head.state_dict(),
                "class_names":class_names,"embedding_dim":args.embedding_dim,"image_size":args.image_size,
                "arcface_scale":head.scale,"arcface_margin":head.margin,"seed":args.seed,
                "test_files":[str(path.resolve()) for path,_identity in test_samples],
                "split_counts":{"train":len(train_samples),"validation":len(val_samples),"test":len(test_samples)},
                "best_validation_accuracy":best_accuracy},args.output)
    print(f"Best validation accuracy: {best_accuracy:.3f}; checkpoint: {args.output}")
    print("Use the held-out test split once after model/threshold choices are fixed; it was not evaluated during training.")


if __name__=="__main__": main()

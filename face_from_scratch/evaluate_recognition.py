"""One-shot top-1 evaluation on the deterministic held-out test split."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from recognition import ArcFaceHead,FaceCropDataset,ScratchFaceEncoder,list_labeled_faces


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parent.parent/"datasets"/"faces")
    parser.add_argument("--checkpoint",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_arcface_students.pt")
    parser.add_argument("--batch-size",type=int,default=32);parser.add_argument("--device",default="auto")
    args=parser.parse_args();device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=True)
    samples=list_labeled_faces(args.data,checkpoint["class_names"])
    saved_test=set(checkpoint["test_files"])
    test=[sample for sample in samples if str(sample[0].resolve()) in saved_test]
    if len(test)!=len(saved_test):raise SystemExit("The dataset no longer matches the checkpoint's saved test split; retrain or restore the same files.")
    class_to_index={name:i for i,name in enumerate(checkpoint["class_names"])}
    loader=DataLoader(FaceCropDataset(test,class_to_index,int(checkpoint["image_size"])),batch_size=args.batch_size,shuffle=False)
    encoder=ScratchFaceEncoder(int(checkpoint["embedding_dim"])).to(device);encoder.load_state_dict(checkpoint["state_dict"]);encoder.eval()
    head=ArcFaceHead(int(checkpoint["embedding_dim"]),len(checkpoint["class_names"]),float(checkpoint["arcface_scale"]),float(checkpoint["arcface_margin"])).to(device)
    head.load_state_dict(checkpoint["head_state_dict"]);head.eval()
    correct=total=0;by_identity=defaultdict(lambda:[0,0])
    with torch.inference_mode():
        for images,labels in loader:
            images=images.to(device);labels=labels.to(device);predictions=head(encoder(images)).argmax(1)
            correct+=(predictions==labels).sum().item();total+=labels.numel()
            for truth,prediction in zip(labels.tolist(),predictions.tolist()):
                by_identity[truth][1]+=1;by_identity[truth][0]+=int(truth==prediction)
    print(f"Held-out test top-1 accuracy: {correct/max(total,1):.4f} ({correct}/{total})")
    print("Per-identity accuracy:")
    for index,name in enumerate(checkpoint["class_names"]):
        hits,count=by_identity[index];print(f"  {name}: {hits}/{count} ({hits/max(count,1):.3f})")
    print("This is closed-set accuracy on the included identities; it does not measure unknown-person rejection.")


if __name__=="__main__":main()

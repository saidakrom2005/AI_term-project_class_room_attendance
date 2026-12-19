"""Rank a single face crop against identities learned by scratch ArcFace."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageOps
from torch.nn import functional as F

from recognition import ScratchFaceEncoder


def main():
    parser=argparse.ArgumentParser(description="Rank identities for one already-cropped face.")
    parser.add_argument("--checkpoint",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_arcface_students.pt")
    parser.add_argument("--image",type=Path,required=True);parser.add_argument("--top-k",type=int,default=5);parser.add_argument("--device",default="auto")
    args=parser.parse_args();device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=True)
    model=ScratchFaceEncoder(checkpoint["embedding_dim"]).to(device);model.load_state_dict(checkpoint["state_dict"]);model.eval()
    size=int(checkpoint["image_size"])
    with Image.open(args.image) as source: image=ImageOps.fit(source.convert("RGB"),(size,size),method=Image.Resampling.BILINEAR)
    array=np.asarray(image,dtype=np.float32)/255.;array=(array-.5)/.5
    tensor=torch.from_numpy(array).permute(2,0,1).unsqueeze(0).to(device)
    with torch.inference_mode():
        embedding=model(tensor)
        similarities=F.linear(embedding,F.normalize(model_weight(checkpoint,device),dim=1))[0]
        values,indices=similarities.topk(min(args.top_k,len(checkpoint["class_names"])))
    for rank,(value,index) in enumerate(zip(values.tolist(),indices.tolist()),1):
        print(f"{rank}. {checkpoint['class_names'][index]} cosine={value:.4f}")
    print("Cosine similarity is a ranking score, not a probability; unknown-person thresholds need separate validation.")


def model_weight(checkpoint,device):
    # ArcFace's learned class directions act as the closed-set identity prototypes.
    return checkpoint["head_state_dict"]["weight"].to(device)


if __name__=="__main__":main()

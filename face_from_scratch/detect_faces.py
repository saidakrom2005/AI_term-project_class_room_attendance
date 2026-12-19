"""Run the scratch detector on one image and save a boxed preview."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw

from detection import ScratchFaceDetector,decode_predictions


def main():
    parser=argparse.ArgumentParser(description="Detect faces using the trained from-scratch CNN.")
    parser.add_argument("--checkpoint",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_detector.pt")
    parser.add_argument("--image",type=Path,required=True);parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"runs"/"detection_preview.jpg")
    parser.add_argument("--confidence",type=float,default=.50,help="Hide detections below this score (default: 0.50)");parser.add_argument("--device",default="auto")
    args=parser.parse_args();device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=True);size=int(checkpoint["image_size"])
    model=ScratchFaceDetector().to(device);model.load_state_dict(checkpoint["state_dict"]);model.eval()
    with Image.open(args.image) as source: original=source.convert("RGB")
    resized=original.resize((size,size),Image.Resampling.BILINEAR);array=np.asarray(resized,dtype=np.float32)/255.;array=(array-.5)/.5
    tensor=torch.from_numpy(array).permute(2,0,1).unsqueeze(0).to(device)
    with torch.inference_mode(): detections=decode_predictions(model(tensor)[0],size,args.confidence)
    sx=original.width/size;sy=original.height/size;draw=ImageDraw.Draw(original)
    for x1,y1,x2,y2,score in detections:
        box=(int(x1*sx),int(y1*sy),int(x2*sx),int(y2*sy));draw.rectangle(box,outline="#25c77a",width=max(5,original.width//500))
        draw.text((box[0],max(0,box[1]-18)),f"face {score:.2f}",fill="#25c77a")
    args.output.parent.mkdir(parents=True,exist_ok=True);original.save(args.output)
    print(f"Found {len(detections)} face candidate(s). Saved preview: {args.output}")


if __name__=="__main__":main()

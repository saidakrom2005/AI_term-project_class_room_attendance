"""End-to-end custom detector + custom ArcFace recognizer for one classroom photo."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps
from torch.nn import functional as F

from detection import ScratchFaceDetector,decode_predictions
from recognition import ScratchFaceEncoder


def tensor_for(image,size,face_crop=False):
    image=image.convert("RGB")
    image=ImageOps.fit(image,(size,size),method=Image.Resampling.BILINEAR) if face_crop else image.resize((size,size),Image.Resampling.BILINEAR)
    array=np.asarray(image,dtype=np.float32)/255.;array=(array-.5)/.5
    return torch.from_numpy(array).permute(2,0,1).contiguous()


def main():
    parser=argparse.ArgumentParser(description="Detect and rank faces with both from-scratch models.")
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--detector-checkpoint",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_detector.pt")
    parser.add_argument("--recognizer-checkpoint",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_arcface_students.pt")
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent/"runs"/"photo_review")
    parser.add_argument("--confidence",type=float,default=.50,help="Hide detections below this score (default: 0.50)");parser.add_argument("--device",default="auto")
    args=parser.parse_args();device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    det_ckpt=torch.load(args.detector_checkpoint,map_location=device,weights_only=True)
    rec_ckpt=torch.load(args.recognizer_checkpoint,map_location=device,weights_only=True)
    detector=ScratchFaceDetector().to(device);detector.load_state_dict(det_ckpt["state_dict"]);detector.eval()
    encoder=ScratchFaceEncoder(int(rec_ckpt["embedding_dim"])).to(device);encoder.load_state_dict(rec_ckpt["state_dict"]);encoder.eval()
    class_names=rec_ckpt["class_names"];class_weights=F.normalize(rec_ckpt["head_state_dict"]["weight"].to(device),dim=1)
    with Image.open(args.image) as source: original=source.convert("RGB")
    det_size=int(det_ckpt["image_size"]);det_tensor=tensor_for(original,det_size).unsqueeze(0).to(device)
    with torch.inference_mode(): detections=decode_predictions(detector(det_tensor)[0],det_size,args.confidence)
    sx=original.width/det_size;sy=original.height/det_size;draw=ImageDraw.Draw(original);rows=[]
    with torch.inference_mode():
        for number,(x1,y1,x2,y2,det_score) in enumerate(detections,1):
            left=max(0,int(x1*sx));top=max(0,int(y1*sy));right=min(original.width,int(x2*sx));bottom=min(original.height,int(y2*sy))
            if right<=left or bottom<=top:continue
            pad_x=int((right-left)*.12);pad_y=int((bottom-top)*.12)
            crop=original.crop((max(0,left-pad_x),max(0,top-pad_y),min(original.width,right+pad_x),min(original.height,bottom+pad_y)))
            rec_size=int(rec_ckpt["image_size"]);embedding=encoder(tensor_for(crop,rec_size,face_crop=True).unsqueeze(0).to(device))
            similarities=F.linear(embedding,class_weights)[0];score,index=similarities.max(0)
            identity=class_names[int(index)];score=float(score);label=f"{identity} {score:.2f}"
            draw.rectangle((left,top,right,bottom),outline="#20bf72",width=max(2,original.width//500))
            draw.text((left,max(0,top-18)),label,fill="#20bf72")
            rows.append({"face_number":number,"candidate_identity":identity,"cosine_similarity":f"{score:.4f}",
                         "detector_score":f"{det_score:.4f}","bbox_xyxy":f"{left},{top},{right},{bottom}","decision":"review_required"})
    args.output_dir.mkdir(parents=True,exist_ok=True);annotated_path=args.output_dir/(args.image.stem+"_review.jpg");original.save(annotated_path)
    csv_path=args.output_dir/(args.image.stem+"_faces.csv")
    with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
        fields=["face_number","candidate_identity","cosine_similarity","detector_score","bbox_xyxy","decision"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    print(f"Detected {len(rows)} face(s). Annotated preview: {annotated_path}; review CSV: {csv_path}")
    print("All identity labels are suggestions. Scores are not probabilities; calibrate unknown rejection separately.")


if __name__=="__main__":main()

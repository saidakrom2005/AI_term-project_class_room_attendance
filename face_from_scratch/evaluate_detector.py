"""Evaluate detector precision/recall with greedy IoU matching on held-out boxes."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from detection import ScratchFaceDetector,YoloBoxDataset,build_targets,decode_predictions,detection_collate,detector_loss


def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1]);area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(area_a+area_b-inter,1e-9)


def main():
    parser=argparse.ArgumentParser(description="Evaluate the scratch detector on its held-out validation boxes.")
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_detector.pt")
    parser.add_argument("--confidence",type=float,default=.35);parser.add_argument("--iou",type=float,default=.5)
    parser.add_argument("--device",default="auto");args=parser.parse_args()
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=True)
    size=int(checkpoint["image_size"]);model=ScratchFaceDetector().to(device);model.load_state_dict(checkpoint["state_dict"]);model.eval()
    data=YoloBoxDataset(args.data_root/"images"/"val",args.data_root/"labels"/"val",size,False)
    loader=DataLoader(data,batch_size=1,shuffle=False,collate_fn=detection_collate)
    tp=fp=fn=gt_total=pred_total=0
    with torch.inference_mode():
        for image,box_batches,_ in loader:
            predictions=model(image.to(device))[0]
            predictions=decode_predictions(predictions,size,args.confidence)
            gt=[]
            for cx,cy,w,h in box_batches[0].tolist():
                gt.append([(cx-w/2)*size,(cy-h/2)*size,(cx+w/2)*size,(cy+h/2)*size])
            gt_total+=len(gt);pred_total+=len(predictions);used=set()
            for prediction in predictions:
                candidates=[(iou(prediction[:4],truth),index) for index,truth in enumerate(gt) if index not in used]
                if candidates:
                    overlap,index=max(candidates)
                    if overlap>=args.iou: tp+=1;used.add(index);continue
                fp+=1
            fn+=len(gt)-len(used)
    precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1)
    print(f"images={len(data)} ground_truth_faces={gt_total} predictions={pred_total}")
    print(f"IoU >= {args.iou:.2f}, confidence >= {args.confidence:.2f}: precision={precision:.4f}, recall={recall:.4f}, TP={tp}, FP={fp}, FN={fn}")


if __name__=="__main__":main()

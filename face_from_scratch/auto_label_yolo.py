"""Use the existing YOLO face model offline to create provisional detector boxes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path

from detection import IMAGE_EXTENSIONS


def output_paths(source,source_root,output_root,seed):
    relative=source.relative_to(source_root)
    group=source.parent.name
    digest=hashlib.sha1(group.encode("utf-8")).hexdigest()[:8]
    rng=random.Random(seed+int(digest,16))
    group_images=sorted(p for p in source.parent.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    rng.shuffle(group_images)
    validation=set(group_images[:max(1,int(len(group_images)*.15))]) if len(group_images)>5 else set()
    split="val" if source in validation else "train"
    flat_name=(relative.parent.name+"__"+relative.name) if str(relative.parent)!="." else relative.name
    return split,output_root/"images"/split/flat_name,output_root/"labels"/split/(Path(flat_name).stem+".txt")


def main():
    parser=argparse.ArgumentParser(description="Generate provisional YOLO-format face labels for training the scratch detector.")
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parent.parent/"datasets"/"faces"/"Original Images"/"Original Images")
    parser.add_argument("--weights",type=Path,default=Path(__file__).resolve().parent.parent/"YOLO+OPENCV+LBPHFR"/"yolov8m-face.pt")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent.parent/"datasets"/"face_boxes")
    parser.add_argument("--confidence",type=float,default=.30);parser.add_argument("--image-size",type=int,default=960)
    parser.add_argument("--batch-size",type=int,default=4,help="Images per YOLO inference batch; lower if memory is limited")
    parser.add_argument("--seed",type=int,default=42);parser.add_argument("--limit",type=int,help="Optional small pilot count")
    parser.add_argument("--overwrite",action="store_true",help="Replace labels already present in output")
    args=parser.parse_args();source_root=args.source.resolve();output_root=args.output.resolve()
    if not source_root.is_dir():raise SystemExit(f"Source image folder does not exist: {source_root}")
    if not args.weights.is_file():raise SystemExit(f"YOLO face weights not found: {args.weights}")
    paths=sorted(p for p in source_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if args.limit:paths=paths[:args.limit]
    if not paths:raise SystemExit(f"No supported images found under {source_root}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is required only for this offline labeling step. Install it with: python -m pip install ultralytics") from exc
    teacher=YOLO(str(args.weights));output_root.mkdir(parents=True,exist_ok=True)
    report_path=output_root/"teacher_label_report.csv"
    report=[];created=skipped=0;pending=[]
    for source in paths:
        _split,image_path,label_path=output_paths(source,source_root,output_root,args.seed)
        if label_path.exists() and image_path.exists() and not args.overwrite:skipped+=1
        else:pending.append(source)
    for start in range(0,len(pending),max(1,args.batch_size)):
        batch_paths=pending[start:start+max(1,args.batch_size)]
        results=teacher.predict(source=[str(p) for p in batch_paths],conf=args.confidence,
                                imgsz=args.image_size,batch=len(batch_paths),verbose=False)
        for source,result in zip(batch_paths,results):
            split,image_path,label_path=output_paths(source,source_root,output_root,args.seed)
            height,width=result.orig_shape;boxes=[];scores=[]
            if result.boxes is not None:
                xyxy=result.boxes.xyxy.cpu().numpy();scores=result.boxes.conf.cpu().numpy().tolist()
                for x1,y1,x2,y2 in xyxy:
                    cx=((x1+x2)/2)/width;cy=((y1+y2)/2)/height;bw=(x2-x1)/width;bh=(y2-y1)/height
                    boxes.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            image_path.parent.mkdir(parents=True,exist_ok=True);label_path.parent.mkdir(parents=True,exist_ok=True)
            if not image_path.exists():
                try:os.link(source,image_path)
                except OSError:shutil.copy2(source,image_path)
            label_path.write_text("\n".join(boxes)+("\n" if boxes else ""),encoding="utf-8")
            report.append({"source":str(source),"split":split,"detected_faces":len(boxes),
                           "mean_teacher_confidence":f"{sum(scores)/len(scores):.4f}" if scores else "",
                           "review_status":"needs_manual_review"})
            created+=1
        print(f"Processed {min(start+len(batch_paths),len(pending))}/{len(pending)} new images",flush=True)
    with report_path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["source","split","detected_faces","mean_teacher_confidence","review_status"])
        writer.writeheader();writer.writerows(report)
    print(f"Created/updated labels for {created} images; skipped {skipped} existing images.")
    print(f"Provisional labels: {output_root}; review report: {report_path}")
    print("These are pseudo-labels from YOLO. Review/correct them before treating the scratch detector's results as ground truth.")


if __name__=="__main__":main()

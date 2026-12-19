"""Train a small random-initialized face detector using YOLO-format box labels."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from detection import ScratchFaceDetector,YoloBoxDataset,build_targets,detection_collate,detector_loss


def check_annotations(dataset,split_name):
    missing=[];face_boxes=0
    for image_path in dataset.paths:
        label_path=dataset.label_dir/(image_path.stem+".txt")
        if not label_path.exists(): missing.append(image_path.name)
        else: face_boxes+=sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if len(line.split())>=5)
    if missing:
        raise SystemExit(f"{split_name}: {len(missing)} images are missing label files (first: {', '.join(missing[:5])}). Label every image; use an empty file for a confirmed no-face image.")
    if face_boxes==0: raise SystemExit(f"{split_name}: no face boxes found. Add YOLO-format annotations before training.")
    return face_boxes


def run_epoch(model,loader,optimizer,device,image_size,train):
    model.train(train); total=0.0; object_total=0.0; box_total=0.0; positives=0
    context=torch.enable_grad() if train else torch.inference_mode()
    with context:
        for images,boxes,_names in loader:
            images=images.to(device); grid_size=image_size//model.stride
            objects,targets=build_targets(boxes,grid_size,device)
            positives+=int(objects.sum().item())
            if train: optimizer.zero_grad(set_to_none=True)
            predictions=model(images); loss,obj_loss,box_loss=detector_loss(predictions,objects,targets)
            if train:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
            total+=loss.item()*images.size(0); object_total+=obj_loss.item()*images.size(0); box_total+=box_loss.item()*images.size(0)
    denominator=max(len(loader.dataset),1)
    return total/denominator,object_total/denominator,box_total/denominator,positives


def main():
    parser=argparse.ArgumentParser(description="Train a from-scratch anchor-free CNN detector.")
    parser.add_argument("--data-root",type=Path,required=True,help="Contains images/train, labels/train, images/val, labels/val")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"checkpoints"/"scratch_detector.pt")
    parser.add_argument("--history",type=Path,help="CSV path for per-epoch metrics; defaults beside --output")
    parser.add_argument("--image-size",type=int,default=320);parser.add_argument("--epochs",type=int,default=80)
    parser.add_argument("--batch-size",type=int,default=16);parser.add_argument("--learning-rate",type=float,default=.001)
    parser.add_argument("--workers",type=int,default=0);parser.add_argument("--device",default="auto")
    args=parser.parse_args()
    if args.image_size%8: raise SystemExit("--image-size must be divisible by detector stride 8")
    train_data=YoloBoxDataset(args.data_root/"images"/"train",args.data_root/"labels"/"train",args.image_size,True)
    val_data=YoloBoxDataset(args.data_root/"images"/"val",args.data_root/"labels"/"val",args.image_size,False)
    train_box_count=check_annotations(train_data,"train")
    val_box_count=check_annotations(val_data,"validation")
    print(f"Annotated face boxes: train={train_box_count}, validation={val_box_count}")
    train_loader=DataLoader(train_data,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,collate_fn=detection_collate)
    val_loader=DataLoader(val_data,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,collate_fn=detection_collate)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    model=ScratchFaceDetector().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    best=float("inf");best_epoch=0;args.output.parent.mkdir(parents=True,exist_ok=True)
    history_path=args.history or args.output.with_suffix(".history.csv")
    history_path.parent.mkdir(parents=True,exist_ok=True)
    history_file=history_path.open("w",encoding="utf-8",newline="")
    history_writer=csv.DictWriter(history_file,fieldnames=["epoch","train_loss","val_loss","train_obj_loss","train_box_loss","val_obj_loss","val_box_loss","train_labelled_faces","val_labelled_faces","learning_rate"])
    history_writer.writeheader();history_file.flush()
    for epoch in range(1,args.epochs+1):
        learning_rate=optimizer.param_groups[0]["lr"]
        train_loss,train_obj,train_box,train_faces=run_epoch(model,train_loader,optimizer,device,args.image_size,True)
        val_loss,val_obj,val_box,val_faces=run_epoch(model,val_loader,optimizer,device,args.image_size,False)
        scheduler.step()
        history_writer.writerow({"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
            "train_obj_loss":train_obj,"train_box_loss":train_box,"val_obj_loss":val_obj,"val_box_loss":val_box,
            "train_labelled_faces":train_faces,"val_labelled_faces":val_faces,"learning_rate":learning_rate})
        history_file.flush()
        print(f"epoch {epoch:03d}/{args.epochs} train={train_loss:.4f} val={val_loss:.4f} val_obj={val_obj:.4f} val_box={val_box:.4f} labelled_faces={train_faces}/{val_faces}")
        if val_loss<best:
            best=val_loss;best_epoch=epoch
            torch.save({"state_dict":model.state_dict(),"image_size":args.image_size,"stride":model.stride,
                        "best_validation_loss":best,"best_epoch":best_epoch},args.output)
    history_file.close()
    print(f"Best validation loss: {best:.4f} at epoch {best_epoch}; checkpoint: {args.output}")
    print(f"Training history: {history_path}")


if __name__=="__main__":main()

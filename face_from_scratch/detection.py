"""Small anchor-free face detector initialized entirely from random weights."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch import nn
from torch.nn import functional as F

IMAGE_EXTENSIONS={".jpg",".jpeg",".png",".webp",".bmp"}


class ConvBNAct(nn.Sequential):
    def __init__(self,in_channels,out_channels,stride=1):
        super().__init__(nn.Conv2d(in_channels,out_channels,3,stride,1,bias=False),nn.BatchNorm2d(out_channels),nn.SiLU(inplace=True))


class DetectorResidual(nn.Module):
    def __init__(self,channels):
        super().__init__(); self.block=nn.Sequential(ConvBNAct(channels,channels,1),nn.Conv2d(channels,channels,3,1,1,bias=False),nn.BatchNorm2d(channels))
        self.act=nn.SiLU(inplace=True)
    def forward(self,x): return self.act(x+self.block(x))


class ScratchFaceDetector(nn.Module):
    """One face-box prediction per stride-8 grid cell (objectness + cx,cy,w,h)."""
    stride=8
    def __init__(self):
        super().__init__()
        self.backbone=nn.Sequential(ConvBNAct(3,24,2),ConvBNAct(24,48,2),DetectorResidual(48),
            ConvBNAct(48,96,2),DetectorResidual(96),DetectorResidual(96),ConvBNAct(96,128,1))
        self.head=nn.Sequential(ConvBNAct(128,128,1),nn.Conv2d(128,5,1))
        self.apply(self._init)
    @staticmethod
    def _init(module):
        if isinstance(module,nn.Conv2d): nn.init.kaiming_normal_(module.weight,mode="fan_out",nonlinearity="relu")
        elif isinstance(module,nn.BatchNorm2d): nn.init.ones_(module.weight);nn.init.zeros_(module.bias)
    def forward(self,images): return self.head(self.backbone(images)).permute(0,2,3,1).contiguous()


class YoloBoxDataset(torch.utils.data.Dataset):
    """Reads images and standard YOLO text boxes: class cx cy width height, normalized."""
    def __init__(self,image_dir:Path,label_dir:Path,image_size=320,augment=False):
        self.image_dir=image_dir; self.label_dir=label_dir; self.image_size=image_size; self.augment=augment
        self.paths=sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.paths: raise ValueError(f"No images found under {image_dir}")
    def __len__(self): return len(self.paths)
    def __getitem__(self,index):
        path=self.paths[index]
        with Image.open(path) as src: image=src.convert("RGB").resize((self.image_size,self.image_size),Image.Resampling.BILINEAR)
        label_path=self.label_dir/(path.stem+".txt")
        boxes=[]
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values=line.split()
                if len(values)>=5:
                    _,cx,cy,w,h=map(float,values[:5]); boxes.append([cx,cy,w,h])
        if self.augment:
            if random.random()<.5:
                image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                boxes=[[1.0-cx,cy,w,h] for cx,cy,w,h in boxes]
            # Scale/translate the image and transform its boxes with the same affine map.
            if random.random()<.65:
                scale=random.uniform(.85,1.15)
                offset_x=.5*(1.0-scale)+random.uniform(-.07,.07)
                offset_y=.5*(1.0-scale)+random.uniform(-.07,.07)
                inverse=(1.0/scale,0.0,-offset_x*self.image_size/scale,
                         0.0,1.0/scale,-offset_y*self.image_size/scale)
                image=image.transform((self.image_size,self.image_size),Image.Transform.AFFINE,inverse,
                    resample=Image.Resampling.BILINEAR,fillcolor=(114,114,114))
                transformed=[]
                for cx,cy,w,h in boxes:
                    x1=scale*(cx-w/2)+offset_x;x2=scale*(cx+w/2)+offset_x
                    y1=scale*(cy-h/2)+offset_y;y2=scale*(cy+h/2)+offset_y
                    x1=max(0.0,min(1.0,x1));x2=max(0.0,min(1.0,x2))
                    y1=max(0.0,min(1.0,y1));y2=max(0.0,min(1.0,y2))
                    if x2>x1 and y2>y1: transformed.append([(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
                boxes=transformed
            if random.random()<.5: image=ImageEnhance.Brightness(image).enhance(random.uniform(.75,1.25))
            if random.random()<.4: image=ImageEnhance.Contrast(image).enhance(random.uniform(.75,1.25))
            if random.random()<.3: image=ImageEnhance.Color(image).enhance(random.uniform(.8,1.2))
            if random.random()<.1: image=image.filter(ImageFilter.GaussianBlur(radius=random.uniform(.3,.9)))
        array=np.asarray(image,dtype=np.float32)/255.0; array=(array-.5)/.5
        image_tensor=torch.from_numpy(array).permute(2,0,1).contiguous()
        return image_tensor,torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),path.name


def detection_collate(batch):
    images,boxes,names=zip(*batch)
    return torch.stack(images),list(boxes),list(names)


def build_targets(boxes_batch,grid_size,device):
    batch=len(boxes_batch)
    objects=torch.zeros((batch,grid_size,grid_size),device=device)
    targets=torch.zeros((batch,grid_size,grid_size,4),device=device)
    for batch_index,boxes in enumerate(boxes_batch):
        for cx,cy,w,h in boxes.tolist():
            if not (0<=cx<=1 and 0<=cy<=1 and 0<w<=1 and 0<h<=1): continue
            gx=min(grid_size-1,int(cx*grid_size)); gy=min(grid_size-1,int(cy*grid_size))
            # A collision means two face centers landed in the same cell; keep the larger face.
            if objects[batch_index,gy,gx]>0:
                old=targets[batch_index,gy,gx,2]*targets[batch_index,gy,gx,3]
                if w*h<=old: continue
            objects[batch_index,gy,gx]=1
            targets[batch_index,gy,gx]=torch.tensor([cx*grid_size-gx,cy*grid_size-gy,w,h],device=device)
    return objects,targets


def detector_loss(predictions,objects,targets):
    logits=predictions[...,0]
    pos_weight=torch.tensor(30.0,device=predictions.device)
    object_loss=F.binary_cross_entropy_with_logits(logits,objects,pos_weight=pos_weight)
    positive=objects.bool()
    if positive.any():
        box_predictions=torch.sigmoid(predictions[...,1:][positive])
        box_loss=F.smooth_l1_loss(box_predictions,targets[positive])
    else: box_loss=predictions[...,1:].sum()*0.0
    return object_loss+5.0*box_loss,object_loss.detach(),box_loss.detach()


def decode_predictions(predictions,image_size,score_threshold=.35,max_detections=300):
    predictions=predictions.detach().sigmoid().cpu()
    grid_h,grid_w=predictions.shape[:2]
    scores=predictions[...,0].reshape(-1)
    indices=torch.where(scores>=score_threshold)[0]
    if not len(indices): return []
    indices=indices[scores[indices].argsort(descending=True)[:max_detections]]
    boxes=[]
    for index in indices.tolist():
        gy=index//grid_w; gx=index%grid_w; item=predictions[gy,gx]
        cx=(gx+float(item[1]))/grid_w*image_size; cy=(gy+float(item[2]))/grid_h*image_size
        w=float(item[3])*image_size; h=float(item[4])*image_size
        boxes.append([cx-w/2,cy-h/2,cx+w/2,cy+h/2,float(item[0])])
    return nms(boxes,.45)


def nms(boxes,iou_threshold):
    boxes=sorted(boxes,key=lambda b:b[4],reverse=True); kept=[]
    while boxes:
        current=boxes.pop(0); kept.append(current); remaining=[]
        for other in boxes:
            ix1=max(current[0],other[0]); iy1=max(current[1],other[1]); ix2=min(current[2],other[2]); iy2=min(current[3],other[3])
            inter=max(0,ix2-ix1)*max(0,iy2-iy1)
            area1=max(0,current[2]-current[0])*max(0,current[3]-current[1]); area2=max(0,other[2]-other[0])*max(0,other[3]-other[1])
            iou=inter/max(area1+area2-inter,1e-9)
            if iou<=iou_threshold: remaining.append(other)
        boxes=remaining
    return kept

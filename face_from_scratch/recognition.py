"""Random-initialized CNN face embedding network and ArcFace training head."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.nn import functional as F

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def identity_from_filename(path: Path) -> str | None:
    """Read the identity prefix from e.g. 'Robert Downey Jr_87.jpg'."""
    stem = path.stem
    prefix, separator, number = stem.rpartition("_")
    return prefix if separator and number.isdigit() else None


def list_labeled_faces(root: Path, identity_folders: list[str] | None = None) -> list[tuple[Path, str]]:
    samples=[]
    if identity_folders is not None:
        missing=[]
        for identity in identity_folders:
            folder=root/identity
            if not folder.is_dir():
                missing.append(str(folder))
                continue
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append((path,identity))
        if missing:
            raise ValueError("Selected identity folders were not found: "+", ".join(missing))
        if not samples:
            raise ValueError(f"No face images found in selected identity folders under {root}")
        return samples
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            identity=identity_from_filename(path)
            if identity:
                samples.append((path,identity))
    if not samples:
        raise ValueError(f"No images named '<identity>_<number>.<ext>' found under {root}")
    return samples


def split_samples(samples, seed=42, train_fraction=.70, val_fraction=.15):
    rng=np.random.default_rng(seed)
    groups={}
    for item in samples:
        groups.setdefault(item[1],[]).append(item)
    train=[]; val=[]; test=[]
    for identity,items in sorted(groups.items()):
        items=list(items); rng.shuffle(items)
        if len(items)<5:
            raise ValueError(f"Identity {identity!r} has only {len(items)} images; need at least 5")
        n_train=max(1,int(len(items)*train_fraction))
        n_val=max(1,int(len(items)*val_fraction))
        if n_train+n_val>=len(items): n_val=max(1,len(items)-n_train-1)
        train.extend(items[:n_train]); val.extend(items[n_train:n_train+n_val]); test.extend(items[n_train+n_val:])
    return train,val,test


class FaceCropDataset(torch.utils.data.Dataset):
    def __init__(self, samples, class_to_index, image_size=112, augment=False):
        self.samples=samples; self.class_to_index=class_to_index
        self.image_size=image_size; self.augment=augment

    def __len__(self): return len(self.samples)

    def __getitem__(self,index):
        path,identity=self.samples[index]
        with Image.open(path) as source: image=ImageOps.fit(source.convert("RGB"),(self.image_size,self.image_size),method=Image.Resampling.BILINEAR)
        if self.augment:
            if torch.rand(())<.5: image=ImageOps.mirror(image)
            if torch.rand(())<.35: image=ImageEnhance.Brightness(image).enhance(float(torch.empty(()).uniform_(.78,1.22)))
            if torch.rand(())<.35: image=ImageEnhance.Contrast(image).enhance(float(torch.empty(()).uniform_(.8,1.2)))
            if torch.rand(())<.25: image=image.rotate(float(torch.empty(()).uniform_(-7,7)),resample=Image.Resampling.BILINEAR)
        array=np.asarray(image,dtype=np.float32)/255.0
        array=(array-.5)/.5
        tensor=torch.from_numpy(array).permute(2,0,1).contiguous()
        return tensor,self.class_to_index[identity]


class ConvBNPReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel=3, stride=1, groups=1):
        super().__init__(nn.Conv2d(in_channels,out_channels,kernel,stride,kernel//2,groups=groups,bias=False),
                         nn.BatchNorm2d(out_channels),nn.PReLU(out_channels))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body=nn.Sequential(ConvBNPReLU(channels,channels,3,1,channels),
            nn.Conv2d(channels,channels,1,bias=False),nn.BatchNorm2d(channels))
        self.activation=nn.PReLU(channels)
    def forward(self,x): return self.activation(x+self.body(x))


class ScratchFaceEncoder(nn.Module):
    """Compact depthwise residual CNN; all weights are initialized from scratch."""
    def __init__(self, embedding_dim=256):
        super().__init__()
        layers=[ConvBNPReLU(3,32,3,2)]
        channels=32
        for output,blocks in ((64,1),(128,2),(256,2),(384,1)):
            layers.extend([ConvBNPReLU(channels,output,3,2),ResidualBlock(output)])
            layers.extend(ResidualBlock(output) for _ in range(blocks-1))
            channels=output
        layers.extend([nn.Conv2d(channels,512,1,bias=False),nn.BatchNorm2d(512),nn.PReLU(512),nn.AdaptiveAvgPool2d(1)])
        self.features=nn.Sequential(*layers)
        self.projection=nn.Linear(512,embedding_dim,bias=False)
        self.norm=nn.BatchNorm1d(embedding_dim)
        self.apply(self._init)
    @staticmethod
    def _init(module):
        if isinstance(module,nn.Conv2d): nn.init.kaiming_normal_(module.weight,mode="fan_out",nonlinearity="relu")
        elif isinstance(module,nn.Linear): nn.init.xavier_uniform_(module.weight)
        elif isinstance(module,(nn.BatchNorm1d,nn.BatchNorm2d)):
            nn.init.ones_(module.weight); nn.init.zeros_(module.bias)
    def forward(self,images):
        features=self.features(images).flatten(1)
        return F.normalize(self.norm(self.projection(features)),dim=1)


class ArcFaceHead(nn.Module):
    def __init__(self,embedding_dim,num_classes,scale=32.0,margin=.35):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(num_classes,embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale=scale; self.margin=margin
        self.cos_m=math.cos(margin); self.sin_m=math.sin(margin)
        self.threshold=math.cos(math.pi-margin); self.mm=math.sin(math.pi-margin)*margin
    def forward(self,embeddings,labels=None):
        cosine=F.linear(F.normalize(embeddings),F.normalize(self.weight))
        if labels is None: return cosine*self.scale
        sine=torch.sqrt(torch.clamp(1.0-cosine.square(),min=1e-7))
        phi=cosine*self.cos_m-sine*self.sin_m
        phi=torch.where(cosine>self.threshold,phi,cosine-self.mm)
        one_hot=torch.zeros_like(cosine); one_hot.scatter_(1,labels.view(-1,1),1.0)
        return (one_hot*phi+(1.0-one_hot)*cosine)*self.scale

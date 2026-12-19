"""Small OpenCV box-labeling UI that writes train/val YOLO-format face labels."""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from detection import IMAGE_EXTENSIONS


class BoxAnnotator:
    def __init__(self,paths,source_root,output_root,seed,max_width,max_height):
        self.paths=paths;self.source_root=source_root;self.output_root=output_root
        self.seed=seed
        self.max_width=max_width;self.max_height=max_height;self.index=0
        self.image=None;self.display=None;self.scale=1.;self.boxes=[];self.drag_start=None;self.drag_end=None
        self.saved_path=None

    def destination(self,source):
        relative=source.relative_to(self.source_root)
        group=source.parent.name
        digest=hashlib.sha1(group.encode("utf-8")).hexdigest()[:8]
        rng=random.Random(self.seed+int(digest,16))
        group_paths=sorted(p for p in source.parent.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        rng.shuffle(group_paths)
        validation=set(group_paths[:max(1,int(len(group_paths)*.15))]) if len(group_paths)>5 else set()
        split="val" if source in validation else "train"
        # Prefix the parent identity so nested folders with repeated image names remain unique.
        flat_name=(relative.parent.name+"__"+relative.name) if str(relative.parent)!="." else relative.name
        return split,self.output_root/"images"/split/flat_name,self.output_root/"labels"/split/(Path(flat_name).stem+".txt")

    def load(self):
        path=self.paths[self.index]
        raw=np.fromfile(str(path),dtype=np.uint8);self.image=cv2.imdecode(raw,cv2.IMREAD_COLOR)
        if self.image is None: raise ValueError(f"Could not read {path}")
        height,width=self.image.shape[:2]
        self.scale=min(self.max_width/width,self.max_height/height,1.0)
        self.display=cv2.resize(self.image,(max(1,int(width*self.scale)),max(1,int(height*self.scale))))
        self.boxes=[];self.drag_start=None;self.drag_end=None
        _split,_image_path,label_path=self.destination(path)
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts=line.split()
                if len(parts)>=5:
                    _cls,cx,cy,w,h=map(float,parts[:5]);ih,iw=self.image.shape[:2]
                    self.boxes.append([int((cx-w/2)*iw),int((cy-h/2)*ih),int((cx+w/2)*iw),int((cy+h/2)*ih)])
        self.saved_path=label_path

    def mouse(self,event,x,y,_flags,_param):
        ox=int(x/self.scale);oy=int(y/self.scale)
        if event==cv2.EVENT_LBUTTONDOWN:self.drag_start=(ox,oy);self.drag_end=(ox,oy)
        elif event==cv2.EVENT_MOUSEMOVE and self.drag_start is not None:self.drag_end=(ox,oy)
        elif event==cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            x1=min(self.drag_start[0],ox);y1=min(self.drag_start[1],oy);x2=max(self.drag_start[0],ox);y2=max(self.drag_start[1],oy)
            if x2-x1>=4 and y2-y1>=4:self.boxes.append([x1,y1,x2,y2])
            self.drag_start=None;self.drag_end=None

    def save(self):
        source=self.paths[self.index];_split,image_path,label_path=self.destination(source)
        image_path.parent.mkdir(parents=True,exist_ok=True);label_path.parent.mkdir(parents=True,exist_ok=True)
        if not image_path.exists():shutil.copy2(source,image_path)
        height,width=self.image.shape[:2]
        lines=[]
        for x1,y1,x2,y2 in self.boxes:
            cx=((x1+x2)/2)/width;cy=((y1+y2)/2)/height;bw=(x2-x1)/width;bh=(y2-y1)/height
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_path.write_text("\n".join(lines)+("\n" if lines else ""),encoding="utf-8")
        print(f"Saved {source.name}: {len(lines)} face box(es) -> {label_path}")

    def show(self):
        canvas=self.display.copy()
        for x1,y1,x2,y2 in self.boxes:cv2.rectangle(canvas,(int(x1*self.scale),int(y1*self.scale)),(int(x2*self.scale),int(y2*self.scale)),(40,210,90),2)
        if self.drag_start and self.drag_end:
            a=tuple(int(v*self.scale) for v in self.drag_start);b=tuple(int(v*self.scale) for v in self.drag_end)
            cv2.rectangle(canvas,a,b,(40,180,255),2)
        source=self.paths[self.index]
        line=f"{self.index+1}/{len(self.paths)}  {source.parent.name} | boxes: {len(self.boxes)} | drag boxes; n next; p previous; u undo; c clear; s save; q quit"
        cv2.rectangle(canvas,(0,0),(canvas.shape[1],30),(20,25,35),-1);cv2.putText(canvas,line[:150],(8,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
        cv2.imshow("Face box annotation",canvas)

    def run(self):
        cv2.namedWindow("Face box annotation",cv2.WINDOW_NORMAL);cv2.setMouseCallback("Face box annotation",self.mouse)
        self.load()
        while True:
            self.show();key=cv2.waitKey(25)&0xff
            if key==ord('q'):
                cv2.destroyAllWindows();return
            elif key in (ord('n'),ord('p')):
                self.save();self.index=(self.index+(1 if key==ord('n') else -1))%len(self.paths);self.load()
            elif key==ord('s'):self.save()
            elif key==ord('u') and self.boxes:self.boxes.pop()
            elif key==ord('c'):self.boxes=[]
            elif key==27:
                cv2.destroyAllWindows();return


def main():
    parser=argparse.ArgumentParser(description="Draw face boxes and create detector train/val folders.")
    parser.add_argument("--source",type=Path,required=True,help="Root containing original full images, grouped into identity/source folders")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent.parent/"datasets"/"face_boxes")
    parser.add_argument("--seed",type=int,default=42);parser.add_argument("--max-width",type=int,default=1200);parser.add_argument("--max-height",type=int,default=850)
    args=parser.parse_args();args.source=args.source.resolve();paths=sorted(p for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:raise SystemExit(f"No supported images found under {args.source}")
    print("Each drag draws one face rectangle. For no-face images, save an empty label file by pressing n.")
    BoxAnnotator(paths,args.source.resolve(),args.output.resolve(),args.seed,args.max_width,args.max_height).run()


if __name__=="__main__":main()

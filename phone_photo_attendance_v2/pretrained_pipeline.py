"""Pretrained InsightFace detection, alignment, and ArcFace embedding workflow."""
from __future__ import annotations

import hashlib
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BASE = Path(__file__).resolve().parent
AUTO_PRESENT_THRESHOLD = 0.65  # cosine similarity, displayed as 65%


def read_image(path: Path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image {path.name}")
    return image


def save_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode review image")
    encoded.tofile(str(path))


def file_key(paths):
    digest = hashlib.sha256(b"insightface-buffalo_l-v1")
    for path in paths:
        digest.update(str(path).encode("utf-8", "surrogatepass"))
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def create_app():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)
    return app


def build_references(app, reference_dir: Path, out_dir: Path):
    identities = sorted(p for p in reference_dir.iterdir() if p.is_dir()) if reference_dir.is_dir() else []
    cache_dir = BASE / ".pretrained_cache"
    cache_dir.mkdir(exist_ok=True)
    images = [f for folder in identities for f in sorted(folder.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
    cache_file = cache_dir / (file_key(images) + ".npz") if images else None
    templates = {}
    ref_paths = {}
    crops_dir = out_dir / "references"
    crops_dir.mkdir(parents=True, exist_ok=True)
    if cache_file and cache_file.exists():
        cached = np.load(cache_file, allow_pickle=False)
        names = cached["names"].tolist()
        vectors = cached["vectors"]
        templates = {name: vector for name, vector in zip(names, vectors)}
    else:
        names, vectors = [], []
        for folder in identities:
            embeds, best_crop, best_area = [], None, 0
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    image = read_image(path)
                    detected = app.get(image)
                    if not detected:
                        continue
                    face = max(detected, key=lambda f: float((f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])))
                    embeds.append(face.normed_embedding.astype(np.float32))
                    area = max(0, int(face.bbox[2]-face.bbox[0])) * max(0, int(face.bbox[3]-face.bbox[1]))
                    if area > best_area:
                        best_area = area
                        x1,y1,x2,y2 = np.maximum(face.bbox.astype(int), 0)
                        x2,y2 = min(image.shape[1],x2),min(image.shape[0],y2)
                        best_crop = image[y1:y2,x1:x2]
                except Exception:
                    continue
            if embeds:
                vector = np.mean(embeds, axis=0)
                vector /= max(float(np.linalg.norm(vector)), 1e-12)
                names.append(folder.name)
                vectors.append(vector)
                if best_crop is not None and best_crop.size:
                    safe_index = len(names)-1
                    filename = f"reference_{safe_index:04d}.jpg"
                    save_image(crops_dir / filename, best_crop)
                    ref_paths[folder.name] = f"references/{filename}"
        if vectors:
            templates = {name: vec for name, vec in zip(names, vectors)}
            if cache_file:
                np.savez_compressed(cache_file, names=np.array(names), vectors=np.stack(vectors))
    # On cache hits, make fresh visual reference crops for the review page.
    if not ref_paths:
        for index, name in enumerate(templates):
            folder = reference_dir / name
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    image = read_image(path)
                    faces = app.get(image)
                    if not faces:
                        continue
                    face = max(faces, key=lambda f: float((f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])))
                    x1,y1,x2,y2 = np.maximum(face.bbox.astype(int),0)
                    crop = image[y1:min(image.shape[0],y2), x1:min(image.shape[1],x2)]
                    filename=f"reference_{index:04d}.jpg"
                    save_image(crops_dir / filename,crop)
                    ref_paths[name]=f"references/{filename}"
                    break
                except Exception:
                    continue
    return templates, ref_paths


def process_photos(photo_paths: list[Path], reference_dir: Path = BASE.parent / "datasets" / "faces", output_root: Path = BASE / "runs"):
    if not photo_paths:
        raise ValueError("Upload at least one classroom photo")
    app = create_app()
    run_dir = output_root / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    templates, ref_paths = build_references(app, reference_dir, run_dir)
    if not templates:
        raise ValueError(f"No usable enrollment faces found in {reference_dir}")
    names = list(templates)
    matrix = np.stack([templates[n] for n in names])
    by_student = {name: [] for name in names}
    detections = []
    face_count = 0
    for photo_idx, photo_path in enumerate(photo_paths, 1):
        image = read_image(photo_path)
        annotated = image.copy()
        for face in app.get(image):
            face_count += 1
            x1,y1,x2,y2 = np.maximum(face.bbox.astype(int),0)
            x2,y2=min(image.shape[1],x2),min(image.shape[0],y2)
            crop=image[y1:y2,x1:x2]
            crop_rel=f"review_faces/face_{face_count:04d}.jpg"
            save_image(run_dir / crop_rel,crop)
            scores=matrix @ face.normed_embedding.astype(np.float32)
            order=np.argsort(scores)[::-1]
            idx=int(order[0]); identity=names[idx]
            score=float(scores[idx]); runner=float(scores[order[1]]) if len(order)>1 else float("nan")
            # Scores remain ranking evidence only; professor confirmation is required.
            row={"photo":photo_path.name,"face_number":face_count,"candidate_identity":identity,
                 "status":"candidate_review","cosine_similarity":f"{score:.4f}",
                 "runner_up_similarity":f"{runner:.4f}" if np.isfinite(runner) else "",
                 "detector_confidence":f"{float(face.det_score):.4f}","face_width_px":x2-x1,"face_height_px":y2-y1,
                 "face_crop":crop_rel,"reference_crop":ref_paths.get(identity,""),"bbox_xyxy":f"{x1},{y1},{x2},{y2}"}
            detections.append(row); by_student[identity].append(row)
            cv2.rectangle(annotated,(x1,y1),(x2,y2),(40,160,230),2)
            cv2.putText(annotated,f"{identity} {score:.2f}",(x1,max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.5,(40,160,230),2)
        save_image(run_dir / "annotated" / f"{photo_idx:02d}_{photo_path.stem}_review.jpg",annotated)
    attendance=[]
    for name, observations in by_student.items():
        best=max(observations,key=lambda x:float(x["cosine_similarity"])) if observations else None
        auto_present = bool(best and float(best["cosine_similarity"]) > AUTO_PRESENT_THRESHOLD)
        attendance.append({"identity":name,"status":"auto_present" if auto_present else ("candidate_review" if best else "not_detected_review"),
          "candidate_observations":len(observations),"best_cosine_similarity":best["cosine_similarity"] if best else "",
          "evidence_photos":";".join(sorted({x["photo"] for x in observations})),
          "face_crop":best["face_crop"] if best else "","reference_crop":best["reference_crop"] if best else "",
          "professor_decision":"auto_present" if auto_present else "pending"})
    for filename, rows in (("attendance_review.csv",attendance),("faces_review.csv",detections)):
        fields=list(rows[0]) if rows else (["identity","status"] if filename.startswith("attendance") else ["photo","face_number","candidate_identity","status"])
        with (run_dir/filename).open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return run_dir

"""Detect faces with YOLO and rank them using the scratch-trained ArcFace model."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from ultralytics import YOLO

from data import IMAGE_EXTENSIONS, identity_folders
from model import ScratchArcFace


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DETECTOR = ROOT / "YOLO+OPENCV+LBPHFR" / "yolov8m-face.pt"


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def crop_with_padding(image: np.ndarray, box: tuple[int, int, int, int], fraction: float = 0.18):
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    dx, dy = int(max(0, x2-x1) * fraction), int(max(0, y2-y1) * fraction)
    x1, y1 = max(0, x1-dx), max(0, y1-dy)
    x2, y2 = min(width, x2+dx), min(height, y2+dy)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def save_jpeg(image: np.ndarray, path: Path):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError(f"Could not encode {path.name}")
    encoded.tofile(str(path))


def to_tensor(face_bgr: np.ndarray, image_size: int, device: torch.device):
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    image = ImageOps.fit(image, (image_size, image_size), method=Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def load_reference_images(reference_dir: Path | None, class_names: list[str], detector: YOLO, out_dir: Path):
    references = {}
    if not reference_dir or not reference_dir.is_dir():
        return references
    ref_dir = out_dir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for class_index, class_name in enumerate(class_names):
        folder = reference_dir / class_name
        if not folder.is_dir():
            continue
        candidates = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not candidates:
            continue
        # Choose the highest-resolution enrollment photo as the visual comparison reference.
        def resolution(path):
            try:
                with Image.open(path) as img:
                    return img.width * img.height
            except Exception:
                return 0
        source_path = max(candidates, key=resolution)
        try:
            image = read_image(source_path)
            result = detector.predict(image, verbose=False)[0]
        except Exception:
            continue
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        box = tuple(int(v) for v in max(boxes, key=lambda b: max(0, b[2]-b[0]) * max(0, b[3]-b[1])))
        crop = crop_with_padding(image, box)
        if crop is None:
            continue
        filename = f"reference_{class_index:04d}.jpg"
        save_jpeg(crop, ref_dir / filename)
        references[class_index] = f"references/{filename}"
    return references


def main():
    parser = argparse.ArgumentParser(description="Process group photos with YOLO detection and scratch ArcFace recognition.")
    parser.add_argument("--photos", nargs="+", required=True, type=Path, help="One or more classroom photos")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "scratch_arcface.pt")
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="YOLO face-detector weights (used only for detection)")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "datasets" / "faces", help="Identity folders used for visual reference crops")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--min-face-size", type=int, default=35)
    parser.add_argument("--min-similarity", type=float, help="Optional cosine threshold calibrated on separate validation photos")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    photos = [path.resolve() for path in args.photos]
    for path in photos:
        if not path.is_file():
            raise SystemExit(f"Photo does not exist: {path}")
    for path in (args.checkpoint, args.detector):
        if not path.is_file():
            raise SystemExit(f"Required model file does not exist: {path}")
    if args.min_similarity is not None and not -1.0 <= args.min_similarity <= 1.0:
        raise SystemExit("--min-similarity must be between -1 and 1.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint["class_names"]
    model = ScratchArcFace(
        len(class_names), checkpoint["embedding_dim"], checkpoint["arcface_scale"], checkpoint["arcface_margin"]
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    detector = YOLO(str(args.detector))

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = args.output_dir / run_name
    crop_dir = run_dir / "review_faces"
    annotated_dir = run_dir / "annotated"
    run_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    reference_files = load_reference_images(args.reference_dir, class_names, detector, run_dir)
    detections = []
    by_class: dict[int, list[dict[str, object]]] = {index: [] for index in range(len(class_names))}

    for photo_index, photo_path in enumerate(photos, 1):
        image = read_image(photo_path)
        annotated = image.copy()
        result = detector.predict(image, conf=args.detector_confidence, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy().astype(int) if result.boxes is not None else np.empty((0, 4), dtype=int)
        detector_scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
        for face_index, (raw_box, detector_score) in enumerate(zip(boxes, detector_scores), 1):
            x1, y1, x2, y2 = (int(v) for v in raw_box)
            box = (x1, y1, x2, y2)
            width, height = max(0, x2-x1), max(0, y2-y1)
            crop = crop_with_padding(image, box)
            filename = f"photo_{photo_index:02d}_face_{face_index:03d}.jpg"
            crop_path = crop_dir / filename
            if crop is not None:
                save_jpeg(crop, crop_path)
            candidate_index, score, runner_up = -1, float("nan"), float("nan")
            reason = "too_small" if min(width, height) < args.min_face_size else "review_candidate"
            candidate = ""
            if crop is not None and min(width, height) >= args.min_face_size:
                with torch.inference_mode():
                    embedding = model.encoder(to_tensor(crop, checkpoint["image_size"], device))
                    similarities = F.linear(embedding, F.normalize(model.arcface.weight))[0]
                    top_values, top_indices = similarities.topk(min(2, len(class_names)))
                candidate_index = int(top_indices[0].item())
                score = float(top_values[0].item())
                runner_up = float(top_values[1].item()) if len(class_names) > 1 else float("nan")
                candidate = class_names[candidate_index]
                if args.min_similarity is not None and score < args.min_similarity:
                    reason = "low_confidence_review"
                else:
                    reason = "candidate_review"
                by_class[candidate_index].append({
                    "score": score,
                    "photo": photo_path.name,
                    "crop_file": f"review_faces/{filename}",
                    "reference_file": reference_files.get(candidate_index, ""),
                    "low_confidence": reason == "low_confidence_review",
                })
            color = (40, 175, 50) if reason == "candidate_review" else (0, 165, 255)
            label = f"{candidate or 'REVIEW'} {score:.2f}" if np.isfinite(score) else "REVIEW"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, max(18, y1-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            detections.append({
                "photo": photo_path.name,
                "face_number": face_index,
                "candidate_identity": candidate,
                "status": reason,
                "cosine_similarity": f"{score:.4f}" if np.isfinite(score) else "",
                "runner_up_similarity": f"{runner_up:.4f}" if np.isfinite(runner_up) else "",
                "detector_confidence": f"{float(detector_score):.4f}",
                "face_width_px": width,
                "face_height_px": height,
                "face_crop": f"review_faces/{filename}" if crop is not None else "",
                "reference_crop": reference_files.get(candidate_index, "") if candidate else "",
                "bbox_xyxy": f"{x1},{y1},{x2},{y2}",
            })
        save_jpeg(annotated, annotated_dir / f"{photo_index:02d}_{photo_path.stem}_review.jpg")
        print(f"{photo_path.name}: {len(boxes)} face(s) detected")

    attendance_rows = []
    for index, class_name in enumerate(class_names):
        candidates = by_class[index]
        best = max(candidates, key=lambda item: float(item["score"])) if candidates else None
        low_confidence = bool(best and best["low_confidence"])
        attendance_rows.append({
            "identity": class_name,
            "status": "low_confidence_review" if low_confidence else ("candidate_review" if best else "not_detected_review"),
            "candidate_observations": len(candidates),
            "best_cosine_similarity": f"{float(best['score']):.4f}" if best else "",
            "evidence_photos": ";".join(sorted({str(item["photo"]) for item in candidates})),
            "face_crop": str(best["crop_file"]) if best else "",
            "reference_crop": str(best["reference_file"]) if best else "",
            "professor_decision": "",
        })
    with (run_dir / "attendance_review.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(attendance_rows[0]) if attendance_rows else ["identity", "status"])
        writer.writeheader()
        writer.writerows(attendance_rows)
    detection_fields = list(detections[0]) if detections else ["photo", "face_number", "candidate_identity", "status", "cosine_similarity", "runner_up_similarity", "detector_confidence", "face_width_px", "face_height_px", "face_crop", "reference_crop", "bbox_xyxy"]
    with (run_dir / "faces_review.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=detection_fields)
        writer.writeheader()
        writer.writerows(detections)
    print(f"Wrote review files to {run_dir}")
    print("All identity results are suggestions. Cosine similarity is not a probability; calibrate thresholds on separate classroom captures.")


if __name__ == "__main__":
    main()

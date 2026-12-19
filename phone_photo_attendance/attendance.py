"""Batch phone-photo attendance with face comparisons for professor review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit("Install ultralytics to run this prototype: pip install ultralytics") from exc


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROSTER = ROOT / "datasets" / "faces"
DEFAULT_MODEL = ROOT / "YOLO+OPENCV+LBPHFR" / "yolov8m-face.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CACHE_DIR = Path(__file__).resolve().parent / ".attendance_cache"
CACHE_VERSION = 1


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def color_face_crop(image: np.ndarray, box: tuple[int, int, int, int], padding: float = 0.18):
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    pad_x, pad_y = int(max(0, x2-x1) * padding), int(max(0, y2-y1) * padding)
    x1, y1, x2, y2 = max(0, x1-pad_x), max(0, y1-pad_y), min(width, x2+pad_x), min(height, y2+pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def lbph_face_crop(image: np.ndarray, box: tuple[int, int, int, int]):
    color = color_face_crop(image, box, padding=0.0)
    if color is None:
        return None
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)


def save_jpeg(image: np.ndarray, path: Path):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"Could not encode review image: {path.name}")
    data.tofile(str(path))


def student_info(folder: Path, label: int):
    match = re.match(r"^(?P<sid>[^_]+)_(?P<name>.+)$", folder.name)
    sid, name = (match.group("sid"), match.group("name")) if match else (folder.name, folder.name)
    return {"label": label, "student_id": sid, "student_name": name, "enrollment_images": 0}


def training_fingerprint(roster_dir: Path, model_path: Path, max_images: int) -> str:
    """Hash roster image contents and model weights to invalidate stale training data."""
    digest = hashlib.sha256()
    digest.update(f"cache-version={CACHE_VERSION};max-images={max_images}\n".encode("utf-8"))
    model_path = model_path.resolve()
    digest.update(str(model_path).encode("utf-8"))
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    roster_dir = roster_dir.resolve()
    for folder in sorted(path for path in roster_dir.iterdir() if path.is_dir() and not path.name.startswith(".")):
        digest.update(folder.name.encode("utf-8"))
        paths = [path for path in sorted(folder.iterdir()) if path.suffix.lower() in IMAGE_EXTENSIONS]
        if max_images > 0:
            paths = paths[:max_images]
        for path in paths:
            digest.update(str(path.relative_to(roster_dir)).encode("utf-8"))
            with path.open("rb") as image_file:
                for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def load_training_cache(fingerprint: str):
    manifest_path = CACHE_DIR / "metadata.json"
    model_path = CACHE_DIR / "recognizer.yml"
    try:
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata.get("version") != CACHE_VERSION or metadata.get("fingerprint") != fingerprint or not model_path.is_file():
            return None
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(str(model_path))
        students = {int(label): student for label, student in metadata["students"].items()}
        references = {}
        for label, filename in metadata["references"].items():
            references[int(label)] = read_image(CACHE_DIR / "references" / filename)
        if any(int(student["enrollment_images"]) > 0 and int(label) not in references for label, student in students.items()):
            return None
        return recognizer, students, references
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, cv2.error):
        return None


def save_training_cache(fingerprint: str, recognizer, students, references):
    reference_dir = CACHE_DIR / "references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    temp_model = CACHE_DIR / "recognizer.tmp.yml"
    recognizer.write(str(temp_model))
    os.replace(temp_model, CACHE_DIR / "recognizer.yml")
    reference_map = {}
    for label, image in references.items():
        filename = f"reference_{label}.jpg"
        temp_image = reference_dir / f"reference_{label}.tmp.jpg"
        save_jpeg(image, temp_image)
        os.replace(temp_image, reference_dir / filename)
        reference_map[str(label)] = filename
    for existing in reference_dir.glob("reference_*.jpg"):
        if existing.name not in reference_map.values():
            existing.unlink()
    metadata = {
        "version": CACHE_VERSION,
        "fingerprint": fingerprint,
        "students": {str(label): student for label, student in students.items()},
        "references": reference_map,
    }
    temp_metadata = CACHE_DIR / "metadata.tmp.json"
    temp_metadata.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    os.replace(temp_metadata, CACHE_DIR / "metadata.json")


def train_enrollment(roster_dir: Path, detector: YOLO, max_images: int):
    students = {}
    training_faces, labels = [], []
    reference_faces: dict[int, np.ndarray] = {}
    reference_areas: dict[int, int] = {}
    folders = sorted(path for path in roster_dir.iterdir() if path.is_dir() and not path.name.startswith("."))
    for label, folder in enumerate(folders):
        student = student_info(folder, label)
        students[label] = student
        paths = [path for path in sorted(folder.iterdir()) if path.suffix.lower() in IMAGE_EXTENSIONS]
        if max_images > 0:
            paths = paths[:max_images]
        for path in paths:
            try:
                image = read_image(path)
                result = detector.predict(image, verbose=False)[0]
            except Exception as exc:
                print(f"Skipping {path.name}: {exc}", file=sys.stderr)
                continue
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            box = tuple(int(value) for value in max(boxes, key=lambda b: max(0, b[2]-b[0]) * max(0, b[3]-b[1])))
            lbph_crop = lbph_face_crop(image, box)
            color_crop = color_face_crop(image, box)
            if lbph_crop is None or color_crop is None:
                continue
            training_faces.append(lbph_crop)
            labels.append(label)
            student["enrollment_images"] += 1
            area = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
            if area > reference_areas.get(label, -1):
                reference_faces[label] = color_crop
                reference_areas[label] = area
        if not student["enrollment_images"]:
            print(f"No usable face images in {folder}", file=sys.stderr)
    if not training_faces:
        raise RuntimeError(f"No faces could be enrolled from {roster_dir}")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(training_faces, np.asarray(labels, dtype=np.int32))
    return recognizer, students, reference_faces


def main():
    parser = argparse.ArgumentParser(description="Create AI attendance suggestions and professor review comparisons.")
    parser.add_argument("--photos", nargs="+", required=True, type=Path)
    parser.add_argument("--roster-dir", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "phone_photo_attendance" / "output")
    parser.add_argument("--max-distance", type=float, default=65.0, help="LBPH distance threshold; lower distances are closer matches")
    parser.add_argument("--min-face-size", type=int, default=35)
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--max-enrollment-images", type=int, default=0, help="0 uses every usable enrollment image")
    args = parser.parse_args()

    photos = [path.resolve() for path in args.photos]
    for path in photos:
        if not path.is_file():
            raise SystemExit(f"Photo does not exist: {path}")
    if not args.roster_dir.is_dir():
        raise SystemExit(f"Roster folder does not exist: {args.roster_dir}")
    if not args.model.is_file():
        raise SystemExit(f"YOLO weights not found: {args.model}")
    if not hasattr(cv2, "face"):
        raise SystemExit('OpenCV contrib is required: pip install "opencv-contrib-python<5"')

    fingerprint = training_fingerprint(args.roster_dir, args.model, args.max_enrollment_images)
    cached = load_training_cache(fingerprint)
    detector = None
    if cached:
        recognizer, students, reference_faces = cached
        print("Loaded cached LBPH training and enrollment references.")
    else:
        detector = YOLO(str(args.model))
        recognizer, students, reference_faces = train_enrollment(args.roster_dir, detector, args.max_enrollment_images)
        try:
            save_training_cache(fingerprint, recognizer, students, reference_faces)
            print("Trained and cached LBPH model and enrollment references.")
        except (OSError, cv2.error) as exc:
            print(f"Trained LBPH, but could not save the cache: {exc}", file=sys.stderr)
    # YOLO still runs on each upload photo; only enrollment inference/training is cached.
    if detector is None:
        detector = YOLO(str(args.model))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    review_dir = args.output_dir / "review_images"
    review_dir.mkdir(parents=True, exist_ok=True)
    reference_files = {}
    for label, image in reference_faces.items():
        filename = f"reference_{label}.jpg"
        save_jpeg(image, review_dir / filename)
        reference_files[label] = filename

    student_observations: dict[int, list[dict[str, object]]] = {label: [] for label in students}
    detection_rows = []
    for photo_number, path in enumerate(photos, 1):
        image = read_image(path)
        result = detector.predict(image, conf=args.detector_confidence, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy().astype(int) if result.boxes is not None else np.empty((0, 4), dtype=int)
        confidences = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
        for face_number, (raw_box, detector_score) in enumerate(zip(boxes, confidences), 1):
            box = tuple(int(value) for value in raw_box)
            x1, y1, x2, y2 = box
            face_width, face_height = max(0, x2-x1), max(0, y2-y1)
            color_crop = color_face_crop(image, box)
            recognition_crop = lbph_face_crop(image, box)
            captured_file = f"capture_{photo_number:02d}_{face_number:03d}.jpg" if color_crop is not None else ""
            if captured_file:
                save_jpeg(color_crop, review_dir / captured_file)

            candidate_label, distance, candidate = -1, float("inf"), None
            reason = "too_small" if min(face_width, face_height) < args.min_face_size else "unknown"
            if recognition_crop is not None and min(face_width, face_height) >= args.min_face_size:
                candidate_label, distance = recognizer.predict(recognition_crop)
                candidate = students.get(int(candidate_label))
                reason = "matched" if candidate and distance <= args.max_distance else "low_confidence"
                if candidate:
                    student_observations[int(candidate_label)].append({
                        "distance": float(distance),
                        "detector_confidence": float(detector_score),
                        "photo": path.name,
                        "captured_face_file": captured_file,
                        "reference_face_file": reference_files.get(int(candidate_label), ""),
                        "accepted": bool(distance <= args.max_distance),
                    })
            detection_rows.append({
                "photo": path.name,
                "face_number": face_number,
                "candidate_student_id": candidate["student_id"] if candidate else "",
                "candidate_student_name": candidate["student_name"] if candidate else "",
                "status": "matched" if candidate and distance <= args.max_distance else "review",
                "reason": reason,
                "match_score_lbph": f"{distance:.2f}" if np.isfinite(distance) else "",
                "detector_confidence": f"{float(detector_score):.3f}",
                "captured_face_file": captured_file,
                "reference_face_file": reference_files.get(int(candidate_label), "") if candidate else "",
                "face_width_px": face_width,
                "face_height_px": face_height,
                "bbox_xyxy": f"{x1},{y1},{x2},{y2}",
            })

    attendance_rows = []
    for label, student in sorted(students.items(), key=lambda item: str(item[1]["student_id"])):
        observations = student_observations[label]
        best = min(observations, key=lambda item: float(item["distance"])) if observations else None
        if int(student["enrollment_images"]) == 0:
            status = "no_enrollment_data_review"
        elif any(bool(item["accepted"]) for item in observations):
            status = "present_review"
        elif observations:
            status = "low_confidence_review"
        else:
            status = "not_detected_review"
        attendance_rows.append({
            "student_id": student["student_id"],
            "student_name": student["student_name"],
            "status": status,
            "enrollment_images": student["enrollment_images"],
            "observation_count": len(observations),
            "best_lbph_distance": f"{float(best['distance']):.2f}" if best else "",
            "match_score_lbph": f"{float(best['distance']):.2f}" if best else "",
            "detector_confidence": f"{float(best['detector_confidence']):.3f}" if best else "",
            "captured_face_file": str(best["captured_face_file"]) if best else "",
            "reference_face_file": str(best["reference_face_file"]) if best else reference_files.get(label, ""),
            "evidence_photos": ";".join(sorted({str(item["photo"]) for item in observations})),
            "professor_decision": "",
        })

    attendance_fields = list(attendance_rows[0]) if attendance_rows else ["student_id", "student_name", "status"]
    with (args.output_dir / "attendance.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=attendance_fields)
        writer.writeheader()
        writer.writerows(attendance_rows)
    detection_fields = list(detection_rows[0]) if detection_rows else ["photo", "face_number", "candidate_student_id", "candidate_student_name", "status", "reason", "match_score_lbph", "detector_confidence", "captured_face_file", "reference_face_file", "face_width_px", "face_height_px", "bbox_xyxy"]
    with (args.output_dir / "detections_review.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=detection_fields)
        writer.writeheader()
        writer.writerows(detection_rows)
    print(f"Wrote {args.output_dir / 'attendance.csv'}, detections_review.csv, and review image crops.")
    print("LBPH score is a distance, not a probability; lower values indicate closer matches.")


if __name__ == "__main__":
    main()

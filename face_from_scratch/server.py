"""LAN web review app for the from-scratch classroom attendance models."""
from __future__ import annotations

import csv
import io
import json
import socket
import subprocess
import sys
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RUNS = ROOT / "runs" / "web_sessions"
FACES = PROJECT / "datasets" / "faces"
DETECTOR = ROOT / "checkpoints" / "scratch_detector_augmented.pt"
RECOGNIZER = ROOT / "checkpoints" / "scratch_arcface_students.pt"
LIMIT_MB = 30
AUTO_PRESENT_THRESHOLD = 0.65
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
app = Flask(__name__, template_folder="web")
app.config["MAX_CONTENT_LENGTH"] = LIMIT_MB * 1024 * 1024


def checkpoint_classes() -> list[str]:
    import torch
    checkpoint = torch.load(RECOGNIZER, map_location="cpu", weights_only=True)
    return list(checkpoint["class_names"])


def safe_run(run_id: str) -> Path:
    if not run_id.isalnum():
        abort(400)
    path = (RUNS / run_id).resolve()
    if RUNS.resolve() not in path.parents:
        abort(400)
    return path


def valid_image_name(name: str) -> bool:
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def process_photo(image_path: Path, output_dir: Path) -> list[dict]:
    command = [sys.executable, str(ROOT / "recognize_photo.py"), "--image", str(image_path),
               "--detector-checkpoint", str(DETECTOR), "--recognizer-checkpoint", str(RECOGNIZER),
               "--output-dir", str(output_dir), "--confidence", "0.50"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr[-1800:] or result.stdout[-1800:] or "Recognition failed")
    with (output_dir / f"{image_path.stem}_faces.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # Save each observed face crop as a review artifact.
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        for row in rows:
            x1, y1, x2, y2 = (int(v) for v in row["bbox_xyxy"].split(","))
            px, py = max(2, (x2-x1)//12), max(2, (y2-y1)//12)
            crop = im.crop((max(0,x1-px), max(0,y1-py), min(im.width,x2+px), min(im.height,y2+py)))
            crop_name = f"{image_path.stem}_face_{row['face_number']}.jpg"
            crop.save(output_dir / crop_name, quality=90)
            row["face_crop"] = f"{output_dir.name}/{crop_name}"
            row["photo"] = image_path.name
    return rows


def save_records(run_dir: Path, records: list[dict]) -> None:
    fields = ["identity", "status", "candidate_observations", "best_cosine_similarity", "evidence_photos",
              "face_crop", "reference_crop", "professor_decision", "decision_source"]
    with (run_dir / "attendance.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: item.get(key, "") for key in fields} for item in records)
    (run_dir / "attendance.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


@app.get("/")
def home():
    return render_template("index.html", threshold=AUTO_PRESENT_THRESHOLD)


@app.get("/api/roster")
def roster():
    if not RECOGNIZER.exists():
        return jsonify(error="Train the student recognizer first; its checkpoint is missing."), 503
    return jsonify(students=checkpoint_classes())


@app.post("/api/process")
def process():
    if not DETECTOR.exists():
        return jsonify(error=f"Detector checkpoint not found: {DETECTOR.name}. Train the detector first."), 503
    if not RECOGNIZER.exists():
        return jsonify(error=f"Recognizer checkpoint not found: {RECOGNIZER.name}. Train the student recognizer first."), 503
    uploads = request.files.getlist("photos")
    uploads = [u for u in uploads if u and u.filename and valid_image_name(u.filename)]
    if not uploads:
        return jsonify(error="Choose one or more JPG, PNG, or WebP classroom photos."), 400
    if len(uploads) > 8:
        return jsonify(error="Upload at most 8 photos per review."), 400
    run_id = uuid.uuid4().hex[:12]
    run_dir = safe_run(run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = run_dir / "temporary_uploads"
    raw_dir.mkdir()
    observations = []
    try:
        for index, upload in enumerate(uploads, 1):
            ext = upload.filename.rsplit(".",1)[1].lower()
            raw_path = raw_dir / f"photo_{index}.{ext}"
            upload.save(raw_path)
            try:
                with Image.open(raw_path) as image:
                    image.verify()
            except Exception:
                continue
            photo_out = run_dir / f"photo_{index}"
            photo_out.mkdir()
            observations.extend(process_photo(raw_path, photo_out))
            # Drop the original immediately; only review crops and marked preview remain.
            raw_path.unlink(missing_ok=True)
        classes = checkpoint_classes()
        grouped = {name: [] for name in classes}
        for obs in observations:
            if obs["candidate_identity"] in grouped:
                grouped[obs["candidate_identity"]].append(obs)
        records = []
        for identity in classes:
            hits = grouped[identity]
            best = max(hits, key=lambda x: float(x["cosine_similarity"])) if hits else None
            score = float(best["cosine_similarity"]) if best else None
            automatic = bool(best and score > AUTO_PRESENT_THRESHOLD)
            ref = f"/api/reference/{identity}"
            records.append({"identity": identity,
                "status": "present" if automatic else ("needs_review" if best else "not_detected"),
                "candidate_observations": len(hits),
                "best_cosine_similarity": score,
                "evidence_photos": sorted({x["photo"] for x in hits}),
                "face_crop": f"/runs/{run_id}/{best['face_crop']}" if best else "",
                "reference_crop": ref,
                "professor_decision": "present" if automatic else "pending",
                "decision_source": "automatic_score_threshold" if automatic else "pending_review"})
        save_records(run_dir, records)
        previews = [f"/runs/{run_id}/photo_{i}/photo_{i}_review.jpg" for i in range(1,len(uploads)+1)
                    if (run_dir / f"photo_{i}" / f"photo_{i}_review.jpg").exists()]
        return jsonify(run_id=run_id, students=records, previews=previews,
                       csv_url=f"/api/runs/{run_id}/attendance.csv", threshold=AUTO_PRESENT_THRESHOLD,
                       note="Cosine similarity is a ranking score, not a calibrated probability.")
    except subprocess.TimeoutExpired:
        return jsonify(error="Photo processing took too long. Try fewer or smaller photos."), 504
    except Exception as exc:
        return jsonify(error=str(exc)), 500
    finally:
        for path in raw_dir.glob("*"):
            path.unlink(missing_ok=True)
        raw_dir.rmdir()


@app.get("/api/reference/<path:identity>")
def reference(identity: str):
    if identity not in checkpoint_classes():
        abort(404)
    folder = FACES / identity
    if not folder.is_dir():
        abort(404)
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not images:
        abort(404)
    return send_file(images[0], mimetype="image/jpeg" if images[0].suffix.lower() in {".jpg", ".jpeg"} else None)


@app.get("/runs/<run_id>/<path:asset>")
def run_asset(run_id: str, asset: str):
    return send_from_directory(safe_run(run_id), asset)


@app.get("/api/runs/<run_id>/attendance.csv")
def csv_download(run_id: str):
    path = safe_run(run_id) / "attendance.csv"
    if not path.is_file():
        abort(404)
    return send_file(path, as_attachment=True, download_name="attendance.csv", mimetype="text/csv")


@app.post("/api/runs/<run_id>/decision")
def decision(run_id: str):
    path = safe_run(run_id) / "attendance.json"
    if not path.is_file():
        abort(404)
    payload = request.get_json(silent=True) or {}
    identity, status = payload.get("identity"), payload.get("status")
    if status not in {"present", "absent"}:
        return jsonify(error="Choose present or absent."), 400
    records = json.loads(path.read_text(encoding="utf-8"))
    record = next((item for item in records if item["identity"] == identity), None)
    if record is None:
        abort(404)
    record.update(status=status, professor_decision=status, decision_source="professor_correction")
    save_records(path.parent, records)
    return jsonify(student=record)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Each request must be smaller than {LIMIT_MB} MB."), 413


def lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


if __name__ == "__main__":
    RUNS.mkdir(parents=True, exist_ok=True)
    host_ip = lan_ip()
    print("Phone/classroom review UI (same Wi-Fi):")
    print(f"  http://{host_ip}:8768/")
    print("Local computer: http://127.0.0.1:8768/")
    print("No login token is enabled. Keep this on a trusted network.")
    app.run(host="0.0.0.0", port=8768, debug=False, threaded=True)

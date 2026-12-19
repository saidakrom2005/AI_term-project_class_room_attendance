"""LAN web app for uploading classroom photos and reviewing provisional results."""
from __future__ import annotations

import csv
import os
import socket
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from pretrained_pipeline import IMAGE_EXTENSIONS, BASE, process_photos

app = Flask(__name__, static_folder="web", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024
ROOT = BASE.parent
RUNS = BASE / "runs"
ROSTER = Path(os.environ.get("ATTENDANCE_ROSTER", str(ROOT / "datasets" / "faces"))).resolve()


@app.get("/")
def home():
    return send_from_directory(BASE / "web", "index.html")


@app.post("/api/process")
def process():
    files = request.files.getlist("photos")
    files = [f for f in files if f and f.filename and Path(f.filename).suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        return jsonify(error="Choose one or more JPG, PNG, or WebP photos."), 400
    upload_dir = BASE / "uploads"
    upload_dir.mkdir(exist_ok=True)
    paths=[]
    try:
        for index, item in enumerate(files, 1):
            name=secure_filename(item.filename) or f"class_{index}.jpg"
            path=upload_dir / f"{index:02d}_{name}"
            item.save(path)
            paths.append(path)
        run_dir=process_photos(paths, ROSTER, RUNS)
        return jsonify(run_id=run_dir.name, result_url=f"/results/{run_dir.name}")
    except Exception as exc:
        app.logger.exception("Attendance processing failed")
        return jsonify(error=str(exc)), 500
    finally:
        for path in paths:
            try: path.unlink()
            except OSError: pass


def valid_run(run_id: str) -> Path:
    path=(RUNS / secure_filename(run_id)).resolve()
    if path.parent != RUNS.resolve() or not path.is_dir(): abort(404)
    return path


@app.get("/api/results/<run_id>")
def results(run_id):
    folder=valid_run(run_id)
    with (folder/"attendance_review.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    return jsonify(run_id=run_id, students=rows,
                   faces=list(csv.DictReader((folder/"faces_review.csv").open(encoding="utf-8-sig",newline=""))))


@app.post("/api/results/<run_id>/decision")
def decision(run_id):
    folder=valid_run(run_id)
    payload=request.get_json(silent=True) or {}
    identity=payload.get("identity","")
    choice=payload.get("decision","")
    if choice not in {"present","absent"}: return jsonify(error="Decision must be present or absent."),400
    csv_path=folder/"attendance_review.csv"
    with csv_path.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    found=False
    for row in rows:
        if row["identity"]==identity:
            row["professor_decision"]=choice; found=True; break
    if not found: return jsonify(error="Student not found."),404
    with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return jsonify(ok=True)


@app.get("/runs/<run_id>/<path:asset>")
def asset(run_id, asset):
    return send_from_directory(valid_run(run_id), asset)


@app.get("/api/download/<run_id>")
def download(run_id):
    return send_file(valid_run(run_id)/"attendance_review.csv",as_attachment=True,download_name="attendance_review.csv")


def local_ip():
    try:
        sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); sock.connect(("192.0.2.1",80)); ip=sock.getsockname()[0]; sock.close(); return ip
    except OSError: return "<computer-ip>"


if __name__ == "__main__":
    host="0.0.0.0"
    port=int(os.environ.get("ATTENDANCE_PORT","8767"))
    print(f"Phone URL: http://{local_ip()}:{port}/")
    print("Use on the same trusted Wi-Fi network. This prototype has no login.")
    app.run(host=host,port=port,debug=False,threaded=True)

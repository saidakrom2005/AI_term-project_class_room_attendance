"""Local-network upload page for the phone-photo attendance prototype.

Run from the repository root:
    python phone_photo_attendance/server.py

Open the printed private-network URL on a phone connected to the same Wi-Fi.
Uploaded photos and annotated output are temporary and removed after processing.
Attendance CSVs remain in server memory until expiry or shutdown.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import ipaddress
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent.parent
ATTENDANCE_SCRIPT = Path(__file__).resolve().parent / "attendance.py"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILES = 6
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_FILES * MAX_FILE_BYTES + 1024 * 1024
SESSION_TTL_SECONDS = 2 * 60 * 60
MAX_SESSIONS = 12


@dataclass
class StoredResult:
    csv_bytes: bytes
    rows: list[dict[str, str]]
    images: dict[str, bytes]
    created: float


PAGE_STYLE = """
*{
box-sizing:border-box
}

body{
margin:0;
background:#f3f6fb;
color:#172033;
font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;
}

main{
max-width:900px;
margin:0 auto;
padding:24px 16px 56px
}

.hero, .panel{
background:#fff;
border:1px solid #e2e8f0;
border-radius:20px;
box-shadow:0 8px 28px #18243a0b}

.hero{
padding:24px;
margin-bottom:18px;
background:linear-gradient(135deg,#102b54,#2255a2);
color:#fff
}

.hero h1{
margin:0 0 5px;
font-size:clamp(25px,6vw,36px);
line-height:1.15}

.hero p{
margin:0;
color:#d7e4ff
}
.panel{padding:20px;margin:16px 0}.steps{color:#526078;margin:8px 0 18px}.upload{border:2px dashed #bdcbe0;border-radius:14px;padding:20px;background:#f8faff}input[type=file]{display:block;width:100%;padding:12px 0;color:#34445f}
.hint{font-size:13px;color:#64748b}.button{display:inline-flex;align-items:center;justify-content:center;border:0;border-radius:12px;background:#2563eb;color:white;font-weight:700;text-decoration:none;padding:13px 18px;min-height:48px;cursor:pointer}.button.secondary{background:#eaf1ff;color:#1d4ed8}.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:18px 0}.stat{padding:14px;border-radius:14px;background:#f4f7fc}.stat strong{display:block;font-size:24px}.stat span{font-size:13px;color:#607089}
.table-wrap{overflow:auto;border:1px solid #e4eaf2;border-radius:14px}table{width:100%;border-collapse:collapse;min-width:520px}th,td{text-align:left;padding:12px 14px;border-bottom:1px solid #edf1f6}th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#64748b;background:#f8fafc}tr:last-child td{border-bottom:0}.badge{display:inline-block;border-radius:999px;padding:4px 10px;font-size:12px;font-weight:700;white-space:nowrap}.present{background:#dcfce7;color:#166534}.review{background:#fff4d6;color:#875b00}.missing{background:#e9eef5;color:#475569}.note{font-size:13px;color:#64748b}.error{background:#fff1f2;color:#9f1239;border:1px solid #fecdd3;border-radius:12px;padding:14px;white-space:pre-wrap;overflow-wrap:anywhere}
.student-list{display:grid;gap:14px;margin-top:16px}.student-card{border:1px solid #e4eaf2;border-radius:16px;padding:16px;background:#fff}.student-head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}.student-head h3{margin:0 0 3px}.student-id{font-size:13px;color:#64748b}.score{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0;color:#475569;font-size:14px}.comparison{display:grid;grid-template-columns:1fr 1fr;gap:12px}.compare-box{background:#f6f8fb;border-radius:12px;padding:10px}.compare-box img{display:block;width:100%;height:180px;object-fit:contain;background:#e9eef5;border-radius:8px}.compare-caption{font-size:12px;color:#607089;margin-top:6px}.decision-form{display:inline-block;margin:12px 8px 0 0}.decision-form button{min-height:42px}.button.reject{background:#fff1f2;color:#9f1239;border:1px solid #fecdd3}.decision-label{margin-top:10px;font-weight:650;color:#334155}
@media(max-width:520px){main{padding:14px 12px 40px}.hero,.panel{border-radius:16px}.panel{padding:16px}.stats{gap:7px}.stat{padding:11px 9px}.stat strong{font-size:21px}.stat span{font-size:11px}}
@media(max-width:420px){.student-card{padding:12px}.comparison{gap:8px}.compare-box{padding:7px}.compare-box img{height:130px}.badge{font-size:11px}}
"""


def page(title: str, body: str) -> bytes:
    document = f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><meta name='theme-color' content='#102b54'><title>{html.escape(title)}</title><style>{PAGE_STYLE}</style></head><body><main>{body}</main></body></html>"
    return document.encode("utf-8")


def upload_page() -> bytes:
    action = "/process"
    body = f"""
<section class="hero"><h1>Class attendance</h1><p>Upload classroom photos for an AI-assisted attendance review.</p></section>
<section class="panel"><h2>Choose classroom photos</h2><p class="steps">Select the photos you took from different positions. The computer processes them and returns a formatted attendance list plus a CSV download.</p>
<form id="upload-form" action="{action}" method="post" enctype="multipart/form-data">
<div class="upload"><label for="photos"><strong>Classroom photos</strong></label><input id="photos" name="photos" type="file" accept="image/jpeg,image/png,image/webp" multiple required><div class="hint">Choose up to {MAX_FILES} JPG, PNG, or WEBP photos. Use clear, well-lit views of seated students.</div></div>
<div class="actions"><button id="submit-button" class="button" type="submit">Process attendance</button></div><p id="processing-note" class="note" hidden>Processing photos on the computer. This can take a few minutes; keep this page open.</p></form></section>
<p class="note">This prototype marks results for review. A low-confidence or missed face should be checked by the professor; an unresolved match is not a confirmed absence.</p>
<script>document.getElementById('upload-form').addEventListener('submit',function(){{const b=document.getElementById('submit-button');b.disabled=true;b.textContent='Processing…';document.getElementById('processing-note').hidden=false;}});</script>
"""
    return page("Class attendance upload", body)


def status_details(status: str) -> tuple[str, str]:
    if status == "present_review":
        return "AI match · likely present", "present"
    if status == "approved_present":
        return "Professor approved", "present"
    if status == "low_confidence_review":
        return "Compare and decide", "review"
    if status == "rejected_candidate_review":
        return "Candidate rejected · check", "review"
    if status == "no_enrollment_data_review":
        return "Enrollment needed", "review"
    return "Not detected · review", "missing"


def serialize_attendance(rows: list[dict[str, str]]) -> bytes:
    fields = list(rows[0]) if rows else ["student_id", "student_name", "status", "professor_decision"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def result_page(session_id: str, result: StoredResult) -> bytes:
    total = len(result.rows)
    present = sum(row.get("status") in {"present_review", "approved_present"} for row in result.rows)
    pending = total - present
    cards_html = []
    for row in result.rows:
        label, css = status_details(row.get("status", ""))
        sid = html.escape(row.get("student_id", ""))
        name = html.escape(row.get("student_name", ""))
        observations = html.escape(row.get("observation_count", "0"))
        evidence = html.escape(row.get("evidence_photos", "")) or "—"
        score = html.escape(row.get("match_score_lbph", ""))
        detector_score = html.escape(row.get("detector_confidence", ""))
        captured = row.get("captured_face_file", "")
        reference = row.get("reference_face_file", "")
        captured_html = f"<img src='/image/{session_id}/{html.escape(captured)}' alt='Detected classroom face crop'>" if captured and captured in result.images else "<div class='compare-caption'>No captured face crop</div>"
        reference_html = f"<img src='/image/{session_id}/{html.escape(reference)}' alt='Enrollment reference face crop'>" if reference and reference in result.images else "<div class='compare-caption'>No reference face available</div>"
        score_html = f"<span><strong>LBPH distance:</strong> {score} (lower is closer)</span>" if score else "<span>No identity score</span>"
        detector_html = f"<span><strong>Face detection:</strong> {detector_score}</span>" if detector_score else ""
        compare_html = f"<div class='comparison'><div class='compare-box'>{captured_html}<div class='compare-caption'>Classroom photo</div></div><div class='compare-box'>{reference_html}<div class='compare-caption'>Enrollment reference</div></div></div>" if captured or reference else ""
        decision = row.get("professor_decision", "")
        if row.get("status") == "low_confidence_review":
            approve = f"<form class='decision-form' method='post' action='/decision/{session_id}'><input type='hidden' name='student_id' value='{sid}'><input type='hidden' name='decision' value='approve'><button class='button' type='submit'>Approve present</button></form>"
            reject = f"<form class='decision-form' method='post' action='/decision/{session_id}'><input type='hidden' name='student_id' value='{sid}'><input type='hidden' name='decision' value='reject'><button class='button reject' type='submit'>Reject this match</button></form>"
            action_html = approve + reject
        elif decision:
            action_html = f"<div class='decision-label'>Professor decision: {html.escape(decision)}</div>"
        else:
            action_html = ""
        cards_html.append(f"<article class='student-card'><div class='student-head'><div><h3>{name}</h3><div class='student-id'>{sid} · {observations} observation(s)</div></div><span class='badge {css}'>{label}</span></div><div class='score'>{score_html}{detector_html}</div>{compare_html}<div class='compare-caption'>Evidence photo(s): {evidence}</div>{action_html}</article>")
    download = f"/download/{session_id}"
    body = f"""
<section class="hero"><h1>Attendance results</h1><p>AI-generated suggestions are ready for professor review.</p></section>
<section class="panel"><div class="stats"><div class="stat"><strong>{total}</strong><span>students on roster</span></div><div class="stat"><strong>{present}</strong><span>matched · review</span></div><div class="stat"><strong>{pending}</strong><span>needs checking</span></div></div>
<div class="actions"><a class="button" href="{download}">Download CSV</a><a class="button secondary" href="/">Upload another set</a></div>
<h2>Student attendance</h2><p class="note">LBPH distance is a similarity distance, not a calibrated percentage. Lower means a closer comparison; use the two images and professor review for low-confidence cases.</p><div class="student-list">{''.join(cards_html)}</div>
<p class="note">“Not detected” means the system did not find an accepted match. It does not confirm absence. Review missed and uncertain cases with the student before finalizing attendance.</p></section>
"""
    return page("Attendance results", body)


def error_page(message: str, status: int = 400) -> tuple[int, bytes]:
    safe = html.escape(message)
    body = f"<section class='hero'><h1>Could not process photos</h1><p>Correct the issue below and try again.</p></section><section class='panel'><div class='error'>{safe}</div><div class='actions'><a class='button secondary' href='javascript:history.back()'>Go back</a></div></section>"
    return status, page("Upload problem", body)


def parse_upload(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    headers = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
    message = BytesParser(policy=policy.default).parsebytes(headers + body)
    if not message.is_multipart():
        raise ValueError("The upload form was not received correctly. Return to the page and select the photos again.")
    files: list[tuple[str, bytes]] = []
    for part in message.iter_parts():
        filename = part.get_filename()
        if filename:
            payload = part.get_payload(decode=True) or b""
            files.append((filename, payload))
    if not files:
        raise ValueError("Choose at least one photo.")
    if len(files) > MAX_FILES:
        raise ValueError(f"Choose no more than {MAX_FILES} photos at a time.")
    for filename, data in files:
        if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {Path(filename).suffix or '(no extension)'}. Use JPG, PNG, or WEBP.")
        if not data or len(data) > MAX_FILE_BYTES:
            raise ValueError("Each photo must be non-empty and no larger than 25 MB.")
    return files


class AttendanceServer(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, handler):
        super().__init__(address, handler)
        self.results: dict[str, StoredResult] = {}
        self.results_lock = threading.Lock()
        self.processing_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server: AttendanceServer

    def log_message(self, format: str, *args) -> None:
        # Avoid logging student names, query tokens, or uploaded filenames.
        print(f"[{self.log_date_time_string()}] {self.client_address[0]} {args[1] if len(args) > 1 else ''}")

    def send_bytes(self, status: int, content: bytes, content_type: str, extra_headers: dict[str, str] | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_bytes(200, upload_page(), "text/html; charset=utf-8")
            return
        if parsed.path.startswith("/image/"):
            parts = parsed.path.split("/")
            if len(parts) == 4:
                session_id, filename = parts[2], parts[3]
                with self.server.results_lock:
                    self.expire_results()
                    result = self.server.results.get(session_id)
                    image = result.images.get(filename) if result and Path(filename).name == filename else None
                if image:
                    self.send_bytes(200, image, "image/jpeg")
                    return
            self.send_bytes(404, b"Not found", "text/plain; charset=utf-8")
            return
        if parsed.path.startswith("/result/"):
            session_id = parsed.path.rsplit("/", 1)[-1]
            with self.server.results_lock:
                self.expire_results()
                result = self.server.results.get(session_id)
            if result:
                self.send_bytes(200, result_page(session_id, result), "text/html; charset=utf-8")
            else:
                status, content = error_page("This result has expired. Upload the photos again.", 404)
                self.send_bytes(status, content, "text/html; charset=utf-8")
            return
        if parsed.path.startswith("/download/"):
            session_id = parsed.path.rsplit("/", 1)[-1]
            with self.server.results_lock:
                self.expire_results()
                result = self.server.results.get(session_id)
            if result:
                self.send_bytes(200, result.csv_bytes, "text/csv; charset=utf-8", {"Content-Disposition": 'attachment; filename="attendance.csv"'})
            else:
                status, content = error_page("This CSV has expired. Upload the photos again.", 404)
                self.send_bytes(status, content, "text/html; charset=utf-8")
            return
        self.send_bytes(404, b"Not found", "text/plain; charset=utf-8")

    def expire_results(self):
        now = time.time()
        expired = [key for key, value in self.server.results.items() if now - value.created > SESSION_TTL_SECONDS]
        for key in expired:
            self.server.results.pop(key, None)

    def do_POST(self):
        parsed_path = urlparse(self.path).path
        if parsed_path.startswith("/decision/"):
            self.handle_decision(parsed_path.rsplit("/", 1)[-1])
            return
        if parsed_path != "/process":
            self.send_bytes(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("Upload size is too large. Choose up to six photos, each no larger than 25 MB.")
            files = parse_upload(self.headers.get("Content-Type", ""), self.rfile.read(length))
            # The CLI uses a shared on-disk model cache; serialize uploads while it is read or rebuilt.
            with self.server.processing_lock:
                result = self.process_files(files)
            self.send_bytes(200, result, "text/html; charset=utf-8")
        except ValueError as exc:
            status, content = error_page(str(exc), 400)
            self.send_bytes(status, content, "text/html; charset=utf-8")
        except subprocess.TimeoutExpired:
            status, content = error_page("Processing took too long. Try fewer or smaller photos.", 504)
            self.send_bytes(status, content, "text/html; charset=utf-8")
        except Exception as exc:
            status, content = error_page(f"Processing failed: {exc}", 500)
            self.send_bytes(status, content, "text/html; charset=utf-8")

    def handle_decision(self, session_id: str):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 4096:
                raise ValueError("Invalid professor decision form.")
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
            student_id = form.get("student_id", [""])[0]
            decision = form.get("decision", [""])[0]
            if decision not in {"approve", "reject"}:
                raise ValueError("Choose approve or reject.")
            with self.server.results_lock:
                self.expire_results()
                result = self.server.results.get(session_id)
                if not result:
                    raise ValueError("This result has expired. Upload the photos again.")
                row = next((item for item in result.rows if item.get("student_id") == student_id), None)
                if not row or row.get("status") != "low_confidence_review":
                    raise ValueError("This student is no longer waiting for a low-confidence review.")
                if decision == "approve":
                    row["status"] = "approved_present"
                    row["professor_decision"] = "approved present"
                else:
                    row["status"] = "rejected_candidate_review"
                    row["professor_decision"] = "rejected suggested match; verify attendance"
                result.csv_bytes = serialize_attendance(result.rows)
            self.send_bytes(200, result_page(session_id, result), "text/html; charset=utf-8")
        except ValueError as exc:
            status, content = error_page(str(exc), 400)
            self.send_bytes(status, content, "text/html; charset=utf-8")

    def process_files(self, files: list[tuple[str, bytes]]) -> bytes:
        with tempfile.TemporaryDirectory(prefix="phone_attendance_") as temp_name:
            temp = Path(temp_name)
            uploads = temp / "uploads"
            output = temp / "output"
            uploads.mkdir()
            paths = []
            for index, (filename, data) in enumerate(files, 1):
                extension = Path(filename).suffix.lower()
                path = uploads / f"photo_{index:02d}{extension}"
                path.write_bytes(data)
                paths.append(path)
            command = [sys.executable, str(ATTENDANCE_SCRIPT), "--photos", *map(str, paths), "--output-dir", str(output)]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=1800)
            if completed.returncode != 0:
                details = (completed.stderr or completed.stdout or "The recognition script exited without an error message.")[-3000:]
                raise RuntimeError(details)
            csv_path = output / "attendance.csv"
            if not csv_path.is_file():
                raise RuntimeError("The attendance script finished without creating attendance.csv.")
            csv_bytes = csv_path.read_bytes()
            rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
            review_dir = output / "review_images"
            images = {path.name: path.read_bytes() for path in review_dir.glob("*.jpg")} if review_dir.is_dir() else {}
            session_id = secrets.token_urlsafe(12)
            stored = StoredResult(csv_bytes=csv_bytes, rows=rows, images=images, created=time.time())
            stored.csv_bytes = serialize_attendance(stored.rows)
            with self.server.results_lock:
                self.expire_results()
                self.server.results[session_id] = stored
                while len(self.server.results) > MAX_SESSIONS:
                    oldest = min(self.server.results, key=lambda key: self.server.results[key].created)
                    self.server.results.pop(oldest, None)
            return result_page(session_id, stored)


def lan_addresses() -> list[str]:
    found = set()
    try:
        for item in socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET):
            addr = item[4][0]
            ip = ipaddress.ip_address(addr)
            if not ip.is_loopback and ip.is_private:
                found.add(addr)
    except OSError:
        pass
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description="Serve a private phone-photo attendance upload page on your local Wi-Fi.")
    parser.add_argument("--host", default="0.0.0.0", help="Network interface to bind (default: all local interfaces)")
    # Use a fresh port so a still-running pre-token-removal server on 8765 cannot answer by mistake.
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = AttendanceServer((args.host, args.port), Handler)
    print("Phone photo attendance is running. Keep this terminal open.")
    print(f"On this computer: http://127.0.0.1:{args.port}/")
    for address in lan_addresses():
        print(f"On a phone using the same Wi-Fi: http://{address}:{args.port}/")
    print("No login or token is required. Anyone who can reach this computer on the network can upload photos and view/download attendance results.")
    print("Use only on a trusted private Wi-Fi. Uploaded photos are deleted after processing; CSV results expire after two hours or when the server stops.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

import os
import time

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import pipeline
import progress
from artifacts import PROGRESS, RESULT, JobDir
from config import Config
from jobqueue import JobQueue

# Ordered stage list for the live tracker (skip the 'done' sentinel label).
STAGE_ORDER = [name for name in progress.LABELS if name != "done"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 * 1024   # 8 GB cap for long-video uploads
cfg = Config.from_env()
queue = JobQueue(cfg)
DATA_DIR = os.environ.get("DATA_DIR", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _slug(video_path: str) -> str:
    return os.path.basename(pipeline._job_dir_for(video_path, cfg))


def _display_status(slug: str) -> str:
    j = JobDir(os.path.join(cfg.job_root, slug))
    if j.has(RESULT):
        return "done"
    row = queue.latest(slug)
    if row:
        return "running" if row["status"] == "pending" else row["status"]
    if j.has(PROGRESS):            # a job launched directly (not via the queue) but still in flight
        return "running"
    return "unknown"


@app.route("/")
def index():
    slugs = sorted(d for d in os.listdir(cfg.job_root)
                   if os.path.isdir(os.path.join(cfg.job_root, d))) if os.path.isdir(cfg.job_root) else []
    jobs = [{"slug": s, "status": _display_status(s)} for s in slugs]
    return render_template("index.html", jobs=jobs)


@app.route("/run", methods=["POST"])
def run():
    upload = request.files.get("video")
    if not upload or not upload.filename:
        abort(400, "No video uploaded.")
    filename = secure_filename(upload.filename)
    video_path = os.path.abspath(os.path.join(DATA_DIR, filename))
    upload.save(video_path)

    roster = [line.strip() for line in request.form.get("roster", "").replace(",", "\n").splitlines()
              if line.strip()]
    slug = _slug(video_path)
    queue.enqueue(slug, video_path, roster)
    return redirect(url_for("job", slug=slug))


@app.route("/progress/<slug>")
def progress_json(slug: str):
    """Live tracker feed polled by the job page — status, current stage, and per-stage checklist."""
    status = _display_status(slug)
    j = JobDir(os.path.join(cfg.job_root, slug))
    p = j.load(PROGRESS) if j.has(PROGRESS) else {}
    step = p.get("step", 0)
    stages = [
        {"name": progress.LABELS[name],
         "state": "done" if i < step else "active" if i == step else "todo"}
        for i, name in enumerate(STAGE_ORDER, start=1)
    ]
    return jsonify({
        "status": status,
        "step": step,
        "total": p.get("total", len(STAGE_ORDER)),
        "label": p.get("label", ""),
        "detail": p.get("detail", ""),
        "age": round(time.time() - p["updated"], 1) if p.get("updated") else None,
        "stages": stages,
    })


@app.route("/job/<slug>")
def job(slug: str):
    status = _display_status(slug)
    j = JobDir(os.path.join(cfg.job_root, slug))
    result = j.load(RESULT) if status == "done" and j.has(RESULT) else None
    error = None
    if status == "error":
        row = queue.latest(slug)
        error = row["error"] if row else "unknown error"
    return render_template("job.html", slug=slug, status=status, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)

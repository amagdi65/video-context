import json
import os
import sqlite3
import threading
import time
import traceback

import pipeline
from config import Config


class JobQueue:
    """Persistent FIFO job queue with a single worker.

    One job runs at a time, so N concurrent long-video uploads don't blow up memory or
    trigger provider rate-limit storms — they queue. State lives in SQLite, so it survives
    restarts; a job interrupted mid-run is re-queued and resumes from its on-disk checkpoints.
    """

    def __init__(self, cfg: Config, db_path: str | None = None):
        self.cfg = cfg
        self.db_path = db_path or os.path.join(cfg.job_root, "queue.db")
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS jobs("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT, video TEXT, roster TEXT, "
                "status TEXT, error TEXT, created REAL, updated REAL)"
            )
            c.execute("UPDATE jobs SET status='pending' WHERE status='running'")  # recover crashes
        threading.Thread(target=self._worker, daemon=True).start()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def enqueue(self, slug: str, video: str, roster: list[str] | None) -> None:
        now = time.time()
        with self._conn() as c:
            c.execute(
                "INSERT INTO jobs(slug, video, roster, status, created, updated) VALUES(?,?,?,?,?,?)",
                (slug, video, json.dumps(roster or []), "pending", now, now),
            )

    def jobs(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM jobs ORDER BY id DESC")]

    def latest(self, slug: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE slug=? ORDER BY id DESC LIMIT 1", (slug,)).fetchone()
        return dict(row) if row else None

    def _set(self, job_id: int, status: str, error: str | None = None) -> None:
        with self._conn() as c:
            c.execute("UPDATE jobs SET status=?, error=?, updated=? WHERE id=?",
                      (status, error, time.time(), job_id))

    def _next_pending(self) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY id ASC LIMIT 1").fetchone()
        return dict(row) if row else None

    def _worker(self) -> None:
        while True:
            job = self._next_pending()
            if not job:
                time.sleep(2)
                continue
            self._set(job["id"], "running")
            try:
                pipeline.run(job["video"], self.cfg, roster=json.loads(job["roster"]))
                self._set(job["id"], "done")
            except Exception:
                self._set(job["id"], "error", traceback.format_exc())

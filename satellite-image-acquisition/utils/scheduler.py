import sqlite3
import threading
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Any, List

logger = logging.getLogger(__name__)

_DB_PATH = Path(__file__).parent.parent / "schedulers.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
	id               INTEGER PRIMARY KEY AUTOINCREMENT,
	processors       TEXT    NOT NULL,
	bbox             TEXT    NOT NULL,
	start_date       TEXT    NOT NULL,
	end_date         TEXT    NOT NULL,
	folder           TEXT    NOT NULL,
	partition_size   INTEGER,
	partition_unit   TEXT,
	max_cloud_cover  INTEGER,
	schedule_type    TEXT    NOT NULL,
	next_run         TEXT    NOT NULL,
	interval         INTEGER,
	interval_unit    TEXT,
	schedule_end     TEXT,
	status           TEXT    NOT NULL DEFAULT 'active',
	last_run         TEXT,
	created_at       TEXT    NOT NULL,
	debug            INTEGER DEFAULT 0,
	extra_params     TEXT,
	date_mode        TEXT,
	date_interval    INTEGER
);
"""

class Scheduler:
	"""Persistent scheduler backed by SQLite.

	Each job has a ``schedule_type`` of either ``"once"`` or
	``"recurring"``.  A background daemon thread checks every 30 s for
	due jobs and executes them via the provided *run_download_fn*.

	On startup any job whose ``next_run`` is already in the past is
	treated as due and runs immediately — this handles the "continue
	from where we left off" requirement.
	"""
	def __init__(self, run_download_fn: Callable[[Dict], None]):
		self._run_download = run_download_fn
		self._lock = threading.Lock()
		self._conn = self._init_db()
		self._running: set = set()          # job IDs currently executing
		self._stop = threading.Event()
		threading.Thread(target=self._loop, daemon=True, name="scheduler-tick").start()

	# ── DB helpers ────────────────────────────────────────────────────────────

	def _init_db(self) -> sqlite3.Connection:
		conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
		conn.row_factory = sqlite3.Row
		conn.execute(_SCHEMA)
		conn.commit()
		existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
		if "debug" not in existing_cols:
			conn.execute("ALTER TABLE jobs ADD COLUMN debug INTEGER DEFAULT 0")
		if "extra_params" not in existing_cols:
			conn.execute("ALTER TABLE jobs ADD COLUMN extra_params TEXT")
		if "date_mode" not in existing_cols:
			conn.execute("ALTER TABLE jobs ADD COLUMN date_mode TEXT")
		if "date_interval" not in existing_cols:
			conn.execute("ALTER TABLE jobs ADD COLUMN date_interval INTEGER")
		conn.commit()
		return conn

	def _exec(self, sql: str, params=()):
		with self._lock:
			cur = self._conn.execute(sql, params)
			self._conn.commit()
			return cur

	@staticmethod
	def _row_to_dict(row) -> Dict:
		return dict(row) if row else {}

	# ── Public API ────────────────────────────────────────────────────────────

	def add_job(self, job_data: Dict[str, Any]) -> Dict:
		"""Persist a new scheduled job and return the full record (with id)."""
		sched = job_data["schedule"]
		now   = datetime.now()

		if sched["type"] == "once":
			next_run      = datetime.strptime(
				f"{sched['date']} {sched['time']}", "%Y-%m-%d %H:%M"
			)
			interval      = None
			interval_unit = None
			schedule_end  = None
		else:  # recurring
			start_str     = sched.get("start") or now.strftime("%Y-%m-%d")
			time_str      = sched.get("time", "08:00")
			next_run      = datetime.strptime(f"{start_str} {time_str}", "%Y-%m-%d %H:%M")
			interval      = int(sched["interval"])
			interval_unit = sched["unit"]
			schedule_end  = sched.get("end") or None
			# Advance past any missed intervals so next occurrence is upcoming
			# (skipped in debug mode, which intentionally allows past start dates)
			if not job_data.get("debug"):
				while next_run < now:
					next_run = self._advance_dt(next_run, interval, interval_unit)

		ep = job_data.get("extra_params")
		cur = self._exec(
			"""INSERT INTO jobs
			   (processors, bbox, start_date, end_date, folder,
				partition_size, partition_unit, max_cloud_cover,
				schedule_type, next_run, interval, interval_unit, schedule_end,
				status, last_run, created_at, debug, extra_params,
				date_mode, date_interval)
			   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'active',?,?,?,?,?,?)""",
			(
				json.dumps(job_data["processors"]),
				json.dumps(job_data["bbox"]),
				job_data["start_date"],
				job_data["end_date"],
				job_data["folder"],
				job_data.get("partition_size"),
				job_data.get("partition_unit"),
				job_data.get("max_cloud_cover"),
				sched["type"],
				next_run.isoformat(timespec="seconds"),
				interval,
				interval_unit,
				schedule_end,
				None,
				now.isoformat(timespec="seconds"),
				1 if job_data.get("debug") else 0,
				json.dumps(ep) if ep else None,
				job_data.get("date_mode"),
				job_data.get("date_interval"),
			),
		)
		row = self._conn.execute(
			"SELECT * FROM jobs WHERE id=?", (cur.lastrowid,)
		).fetchone()
		return self._row_to_dict(row)

	def get_job(self, job_id: int) -> Dict:
		"""Return the full record for a single job, or {} if not found."""
		with self._lock:
			row = self._conn.execute(
				"SELECT * FROM jobs WHERE id=?", (job_id,)
			).fetchone()
		return self._row_to_dict(row)

	def delete_job(self, job_id: int) -> bool:
		"""Cancel an active job, or permanently remove a past (completed/cancelled) job."""
		with self._lock:
			row = self._conn.execute(
				"SELECT status FROM jobs WHERE id=?", (job_id,)
			).fetchone()
			if not row:
				return False
			if row["status"] == "active":
				cur = self._conn.execute(
					"UPDATE jobs SET status='cancelled' WHERE id=?", (job_id,)
				)
			else:
				cur = self._conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
			self._conn.commit()
			return cur.rowcount > 0

	def list_jobs(self) -> Dict:
		"""Return active jobs and up to 20 recent completed/cancelled jobs."""
		with self._lock:
			active = self._conn.execute(
				"SELECT * FROM jobs WHERE status='active' ORDER BY next_run"
			).fetchall()
			inactive = self._conn.execute(
				"SELECT * FROM jobs WHERE status IN ('completed','cancelled') "
				"ORDER BY COALESCE(last_run, created_at) DESC LIMIT 20"
			).fetchall()
		return {
			"active":   [self._row_to_dict(r) for r in active],
			"inactive": [self._row_to_dict(r) for r in inactive],
		}

	def stop(self):
		"""Signal the background thread to stop (called on shutdown)."""
		self._stop.set()

	# ── Background loop ───────────────────────────────────────────────────────

	def _loop(self):
		"""Tick every 30 s; also fires immediately on first call to catch
		any jobs that were missed while the app was closed."""
		self._tick()          # immediate check on startup
		while not self._stop.wait(30):
			self._tick()

	def _tick(self):
		now = datetime.now().isoformat(timespec="seconds")
		with self._lock:
			rows = self._conn.execute(
				"SELECT * FROM jobs WHERE status='active' AND next_run <= ?",
				(now,),
			).fetchall()
		for row in rows:
			job = self._row_to_dict(row)
			if job["id"] in self._running:
				continue
			threading.Thread(
				target=self._run_job, args=(job,), daemon=True,
				name=f"sched-job-{job['id']}"
			).start()

	# ── Job execution ─────────────────────────────────────────────────────────

	def _run_job(self, job: Dict):
		jid = job["id"]
		with self._lock:
			self._running.add(jid)
		try:
			self._exec(
				"UPDATE jobs SET last_run=? WHERE id=?",
				(datetime.now().isoformat(timespec="seconds"), jid),
			)
			logger.info("Scheduler: starting job %d (%s)", jid, job["schedule_type"])
			self._run_download(job)
			logger.info("Scheduler: job %d finished", jid)
		except Exception as exc:
			logger.error("Scheduler: job %d failed: %s", jid, exc)
		finally:
			with self._lock:
				self._running.discard(jid)
			self._finalize(job)

	def _finalize(self, job: Dict):
		"""Mark once-jobs completed; advance next_run and slide the data
		date window forward for recurring ones."""
		if job["schedule_type"] == "once":
			self._exec(
				"UPDATE jobs SET status='completed' WHERE id=?", (job["id"],)
			)
			return

		# Advance execution time (when the scheduler next triggers)
		nxt = self._advance_dt(
			datetime.fromisoformat(job["next_run"]),
			job["interval"],
			job["interval_unit"],
		)

		curr_end  = datetime.strptime(job["end_date"], "%Y-%m-%d")
		now       = datetime.now()

		if job.get("debug"):
			new_start = curr_end
			new_end   = self._advance_dt(
				curr_end + timedelta(days=1),
				job["interval"],
				job["interval_unit"],
			) - timedelta(days=1)
		else:
			new_start = curr_end + timedelta(days=1)
			new_end   = self._advance_dt(
				new_start,
				job["interval"],
				job["interval_unit"],
			) - timedelta(days=1)

		while nxt < now:
			nxt     = self._advance_dt(nxt, job["interval"], job["interval_unit"])
			new_end = self._advance_dt(
				new_end + timedelta(days=1),
				job["interval"],
				job["interval_unit"],
			) - timedelta(days=1)

		if job["schedule_end"]:
			end_dt = datetime.strptime(job["schedule_end"], "%Y-%m-%d")
			if nxt.date() > end_dt.date():
				self._exec(
					"UPDATE jobs SET status='completed' WHERE id=?", (job["id"],)
				)
				return

		self._exec(
			"UPDATE jobs SET next_run=?, start_date=?, end_date=? WHERE id=?",
			(
				nxt.isoformat(timespec="seconds"),
				new_start.strftime("%Y-%m-%d"),
				new_end.strftime("%Y-%m-%d"),
				job["id"],
			),
		)

	# ── Helpers ───────────────────────────────────────────────────────────────

	@staticmethod
	def _advance_dt(dt: datetime, interval: int, unit: str) -> datetime:
		if unit == "hours":
			return dt + timedelta(hours=interval)
		if unit == "weeks":
			return dt + timedelta(weeks=interval)
		if unit == "months":
			return dt + timedelta(days=interval * 30)
		return dt + timedelta(days=interval)   # default: days
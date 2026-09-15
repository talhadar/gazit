#!/usr/bin/env python3
"""
SENTINEL — Satellite Image Acquisition Interface
Run with: python3 app.py
"""
import os
import sys
import subprocess
import signal

# Ignore SIGHUP so the server keeps running after the controlling tmux
# session is detached (and the disposition survives the venv re-exec below,
# since SIG_IGN is preserved across exec()).
if hasattr(signal, "SIGHUP"):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

# ── Venv bootstrap ────────────────────────────────────────────────────────────
def _bootstrap_venv():
    _root = os.path.dirname(os.path.abspath(__file__))
    _venv = os.path.join(_root, ".venv")
    _py   = os.path.join(_venv, "Scripts" if sys.platform == "win32" else "bin",
                         "python.exe" if sys.platform == "win32" else "python")
    if os.path.abspath(sys.executable) == os.path.abspath(_py):
        return
    if not os.path.exists(_venv):
        print("First time setup: Creating virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", _venv], check=True)
        print("Installing dependencies...")
        subprocess.run([_py, "-m", "pip", "install", "-r",
                        os.path.join(_root, "requirements.txt")], check=True)
    sys.exit(subprocess.run([_py] + sys.argv).returncode)

_bootstrap_venv()

# Must happen before any geo-library import.  Anaconda sets PROJ_LIB to its
# own share/proj, which is incompatible with the PROJ bundled inside the
# rasterio/pyproj wheels used by this project.
os.environ.pop("PROJ_LIB", None)

from utils.logger import setup_logging
_LOG_PATH = setup_logging(os.path.dirname(os.path.abspath(__file__)))

import threading
import webbrowser
import time
import platform
import json
from datetime import datetime, timedelta
import math
import re as _re

# ── Dependency bootstrap ─────────────────────────────────────────────────────
def _install(pkg):
    try:
        __import__(pkg)
    except ImportError:
        print(f"  Installing {pkg}...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", pkg],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

_install("flask")

from flask import Flask, render_template, jsonify, request

# ── Processor imports ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import processors.dnb_processor as _dnb
    import processors.sentinel_processor as _sentinel
    import processors.swir_processor as _swir
    import processors.sentinel1_grd_processor as _s1grd
    import processors.sentinel1_slc_processor as _s1slc
    _PROCS_OK = True
except Exception as _ie:
    _dnb = _sentinel = _swir = _s1grd = _s1slc = None
    _PROCS_OK = False
    print(f"  [warn] Could not import processors: {_ie}")

try:
    import mgrs as _mgrs_lib
    import pyproj as _pyproj
    _MGRS_OK = True
except ImportError:
    _mgrs_lib = _pyproj = None
    _MGRS_OK = False

# ── App config ────────────────────────────────────────────────────────────────
try:
    from utils.config import load_config as _load_config
    _APP_CFG    = _load_config(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    _DEBUG_MODE = bool(_APP_CFG.get("debug", False))
except Exception as _ce:
    _APP_CFG    = {}
    _DEBUG_MODE = False
    print(f"  [warn] Could not load config.yaml: {_ce}")

_OUTPUT_DESTINATION = _APP_CFG.get("output", {}).get("destination", "local")

_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
_CREDENTIAL_KEYS = ("EARTHDATA_TOKEN", "EODATA_ACCESS_KEY", "EODATA_SECRET_KEY")

def _read_env():
    values = {}
    try:
        with open(_ENV_PATH) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                values[key.strip()] = val.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return values

def _write_env(new_values: dict):
    try:
        with open(_ENV_PATH) as f:
            lines = f.readlines()
    except FileNotFoundError:
        lines = []

    written = set()
    out = []
    for line in lines:
        stripped = line.strip()
        if "=" in stripped and not stripped.startswith("#"):
            key = stripped.partition("=")[0].strip()
            if key in new_values:
                out.append(f"{key}={new_values[key]}\n")
                written.add(key)
                continue
        out.append(line if line.endswith("\n") else line + "\n")

    for key in _CREDENTIAL_KEYS:
        if key not in written and key in new_values:
            out.append(f"{key}={new_values[key]}\n")

    with open(_ENV_PATH, "w") as f:
        f.writelines(out)

# ── Shared download state ─────────────────────────────────────────────────────
_PROC_KEYS = ("dnb", "sentinel", "swir", "sentinel1_grd", "sentinel1_slc")
_state_lock = threading.Lock()

def _blank(phase="idle"):
    return {"phase": phase, "status": "", "current": 0, "total": 0, "started_at": None, "ended_at": None}

# Immediate ("Acquire Images" button / tile & country queues) downloads share
# this dict. That flow is inherently one-run-at-a-time from the frontend
# (each queue entry waits for the previous one to finish), so a single
# shared state per processor is fine here and keeps /api/status simple.
_download_state = {k: _blank() for k in _PROC_KEYS}

# Scheduled jobs each get their own isolated entry here, keyed by job id, so
# that jobs sharing a next_run (e.g. one per country in a multi-select
# schedule) can run genuinely concurrently without corrupting each other's
# progress. See _execute_scheduled_job.
_job_states = {}


def _run_processor(name, process_func, output_path, start_date, end_date, bbox, *extra_and_dl):
    """Run a processor in a background thread, updating _download_state via callbacks.

    ``extra_and_dl`` holds any processor-specific positional args followed by
    the download function.  They are forwarded verbatim to ``process_func``.
    """
    with _state_lock:
        _download_state[name] = {"phase": "running", "status": "Starting\u2026", "current": 0, "total": 0, "started_at": time.time(), "ended_at": None}

    def on_status(msg):
        with _state_lock:
            _download_state[name]["status"] = str(msg)

    def on_progress(event_type, current, total):
        with _state_lock:
            _download_state[name]["current"] = int(current)
            _download_state[name]["total"]   = int(total)

    try:
        success, message = process_func(
            output_path, start_date, end_date, bbox, *extra_and_dl,
            on_status_update=on_status,
            on_progress_update=on_progress,
        )
        with _state_lock:
            _download_state[name].update({
                "phase":  "done" if success else "error",
                "status": str(message),
                "ended_at": time.time(),
            })
    except Exception as exc:
        with _state_lock:
            _download_state[name].update({"phase": "error", "status": str(exc), "ended_at": time.time()})

def _two_month_bounds(dt):
    """Return (first_day, last_day) spanning dt's month and the following month."""
    first_day = dt.replace(day=1)
    # month after next, minus 1 day = last day of the second month
    if first_day.month >= 11:
        next_month_start = first_day.replace(year=first_day.year + 1, month=(first_day.month + 2) % 12 or 12)
    else:
        next_month_start = first_day.replace(month=first_day.month + 2)
    last_day = next_month_start - timedelta(days=1)
    return (first_day, last_day)

def _month_bounds(dt):
    """Return (first_day, last_day) datetimes of the calendar month containing dt."""
    first = dt.replace(day=1)
    nxt = first.replace(year=first.year + 1, month=1) if first.month == 12 else first.replace(month=first.month + 1)
    return first, nxt - timedelta(days=1)


def _generate_date_pairs(start_date, end_date, date_mode, date_interval=None, monthly_cloud_fill=False):
    """Return a list of (start, end) datetime tuples based on the sampling mode.

    When ``monthly_cloud_fill`` is on and ``date_mode == "monthly"``, each month's
    window is widened from the legacy 4-day probe to the full calendar month
    (first day → last day) so every image in the month is available as a
    candidate for cloud-fill compositing.
    """
    if date_mode == "monthly":
            pairs = []
            cur = end_date.replace(day=1)
            start_month = start_date.replace(day=1)
            while cur >= (start_month if monthly_cloud_fill else start_date):
                if monthly_cloud_fill:
                    pairs.append(_month_bounds(cur))
                elif cur <= end_date:
                    pairs.append((cur, cur + timedelta(days=4)))
                cur = cur.replace(year=cur.year - 1, month=12) if cur.month == 1 else cur.replace(month=cur.month - 1)
            pairs = sorted(pairs, key=lambda x: x[0], reverse=monthly_cloud_fill)
            if pairs:
                return pairs
            return [_month_bounds(start_date)] if monthly_cloud_fill else [(start_date, start_date + timedelta(days=4))]
    if date_mode == "interval" and date_interval and date_interval > 0:
        pairs, cur = [], start_date
        while cur <= end_date:
            pairs.append((cur, cur))
            cur += timedelta(days=date_interval)
        return pairs or [(start_date, end_date)]
    return [(start_date, end_date)]


def _run_dates_loop(name, process_func, output_path, date_pairs, bbox, *extra_and_dl, state=None):
    """Run a processor over one or more (start, end) date pairs sequentially.

    ``state`` is the processor-keyed dict to report progress into — defaults
    to the shared ``_download_state`` used by the immediate-download UI.
    """
    if state is None:
        state = _download_state
    n = len(date_pairs)
    with _state_lock:
        state[name] = {
            "phase": "running", "status": "Starting…",
            "current": 0, "total": 0,
            "started_at": time.time(), "ended_at": None,
        }

    def on_status(msg):
        with _state_lock:
            state[name]["status"] = str(msg)

    def on_progress(event_type, current, total):
        with _state_lock:
            state[name]["current"] = int(current)
            state[name]["total"]   = int(total)

    errors = []
    for i, (sd, ed) in enumerate(date_pairs):
        label = sd.strftime("%Y-%m-%d") if sd == ed else f"{sd.strftime('%Y-%m-%d')}→{ed.strftime('%Y-%m-%d')}"
        with _state_lock:
            state[name]["status"] = f"[{i+1}/{n}] {label}…"
        try:
            success, message = process_func(
                output_path, sd, ed, bbox, *extra_and_dl,
                on_status_update=on_status,
                on_progress_update=on_progress,
            )
            if not success:
                errors.append(f"{label}: {message}")
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    with _state_lock:
        all_failed = len(errors) == n
        state[name].update({
            "phase": "error" if all_failed else "done",
            "status": "; ".join(errors[:2]) if errors else (
                "Complete" if n == 1 else f"Completed {n} date(s)"
            ),
            "ended_at": time.time(),
        })


def _start_processors(selected, folder, start_date, end_date, bbox,
                       partition_size, partition_unit, max_cloud_cover, tile_name=None,
                       extra_params=None, date_pairs=None, state=None,
                       monthly_cloud_fill=False):
    """Reset download state and launch a background thread per selected processor.

    ``state`` is the processor-keyed dict to update — defaults to the shared
    ``_download_state`` used by the immediate-download UI. Scheduled jobs
    pass their own isolated dict (see ``_execute_scheduled_job``) so
    concurrent jobs never share a slot.

    ``monthly_cloud_fill`` is the effective cloud-fill flag (already gated on
    ``date_mode == "monthly"`` by the caller); it is forwarded to the Sentinel-2
    processor and ignored by every other processor.
    """
    if state is None:
        state = _download_state
    if date_pairs is None:
        date_pairs = [(start_date, end_date)]
    with _state_lock:
        for k in _PROC_KEYS:
            state[k] = _blank("queued" if k in selected else "idle")

    # ── DNB ──
    if "dnb" in selected and _dnb:
        def _dnb_dl(url, filename):
            _dnb.download_file_st(url, filename)

        threading.Thread(
            target=_run_dates_loop,
            args=("dnb", _dnb.process_nighttime_data,
                  os.path.join(folder, "dnb"), date_pairs, bbox,
                  partition_size, partition_unit, _dnb_dl),
            kwargs={"state": state},
            daemon=True,
        ).start()

    # ── Sentinel-2 ──
    if "sentinel" in selected and _sentinel:
        def _sentinel_dl(config, stac_item, output_path):
            _sentinel.download_file_st(config, stac_item, output_path)

        def _sentinel_proc(output_path, start_date, end_date, bbox, *args, **kwargs):
            return _sentinel.process_sentinel_data(
                output_path, start_date, end_date, bbox, *args,
                monthly_cloud_fill=monthly_cloud_fill,
                **kwargs,
            )

        threading.Thread(
            target=_run_dates_loop,
            args=("sentinel", _sentinel_proc,
                  os.path.join(folder, "sentinel"), date_pairs, bbox,
                  max_cloud_cover, partition_size, partition_unit, tile_name, _sentinel_dl),
            kwargs={"state": state},
            daemon=True,
        ).start()

    # ── SWIR ──
    if "swir" in selected and _swir:
        def _swir_dl(url, filename, file_type=None):
            _swir.download_file_st(url, filename)

        threading.Thread(
            target=_run_dates_loop,
            args=("swir", _swir.process_nighttime_data,
                  os.path.join(folder, "swir"), date_pairs, bbox,
                  partition_size, partition_unit, _swir_dl),
            kwargs={"state": state},
            daemon=True,
        ).start()

    # ── Sentinel-1 GRD ──
    if "sentinel1_grd" in selected and _s1grd:
        _s1_acq_mode    = (extra_params or {}).get("acquisition_mode")
        _s1_pass_dir    = (extra_params or {}).get("pass_direction")
        _s1_rel_orbit   = (extra_params or {}).get("relative_orbit")

        def _s1grd_dl(config, stac_item, meas_dir, anno_dir):
            _s1grd.download_scene(config, stac_item, meas_dir, anno_dir)

        def _s1grd_proc(output_path, start_date, end_date, bbox, *args, **kwargs):
            return _s1grd.process_sentinel1_grd_data(
                output_path, start_date, end_date, bbox, *args,
                acquisition_mode=_s1_acq_mode,
                pass_direction=_s1_pass_dir,
                relative_orbit=_s1_rel_orbit,
                **kwargs,
            )

        threading.Thread(
            target=_run_dates_loop,
            args=("sentinel1_grd", _s1grd_proc,
                  os.path.join(folder, "sentinel1_grd"), date_pairs, bbox,
                  partition_size, partition_unit, _s1grd_dl),
            kwargs={"state": state},
            daemon=True,
        ).start()

    # ── Sentinel-1 SLC ──
    if "sentinel1_slc" in selected and _s1slc:
        _s1_acq_mode    = (extra_params or {}).get("acquisition_mode")
        _s1_pass_dir    = (extra_params or {}).get("pass_direction")
        _s1_rel_orbit   = (extra_params or {}).get("relative_orbit")

        def _s1slc_dl(config, stac_item, meas_dir, anno_dir):
            _s1slc.download_scene(config, stac_item, meas_dir, anno_dir)

        def _s1slc_proc(output_path, start_date, end_date, bbox, *args, **kwargs):
            return _s1slc.process_sentinel1_slc_data(
                output_path, start_date, end_date, bbox, *args,
                acquisition_mode=_s1_acq_mode,
                pass_direction=_s1_pass_dir,
                relative_orbit=_s1_rel_orbit,
                **kwargs,
            )

        threading.Thread(
            target=_run_dates_loop,
            args=("sentinel1_slc", _s1slc_proc,
                  os.path.join(folder, "sentinel1_slc"), date_pairs, bbox,
                  partition_size, partition_unit, _s1slc_dl),
            kwargs={"state": state},
            daemon=True,
        ).start()


# Caps how many scheduled jobs actually run their downloads at once. Jobs
# beyond this block on semaphore acquisition until a slot frees up — this
# is about not hammering the STAC / Earthdata APIs with a burst of
# simultaneous large queries, not about correctness (each job's progress is
# already isolated via _job_states, so it's safe to raise or drop this).
# Set scheduler.parallel: false in config.yaml to force jobs to run one at a
# time instead (semaphore of size 1).
_SCHED_PARALLEL     = bool(_APP_CFG.get("scheduler", {}).get("parallel", True))
_SCHED_CONCURRENCY  = 4 if _SCHED_PARALLEL else 1
_sched_semaphore = threading.BoundedSemaphore(_SCHED_CONCURRENCY)


def _execute_scheduled_job(job: dict):
    """Blocking download executor called by the Scheduler.

    Starts the selected processors into a state dict isolated to this job
    (``_job_states[job_id]``), then blocks until all of them reach a
    terminal state (done / error). Several jobs sharing the same
    ``next_run`` — e.g. one scheduled per country in a multi-select — are
    fired by the Scheduler as concurrent threads; because each job's
    progress lives in its own dict instead of the single shared
    ``_download_state``, they no longer stomp on each other, so they can
    genuinely run in parallel (bounded by ``_sched_semaphore``).
    """
    jid             = job["id"]
    selected        = json.loads(job["processors"])
    bbox            = json.loads(job["bbox"])
    folder          = job["folder"]
    start_date      = datetime.strptime(job["start_date"], "%Y-%m-%d")
    end_date        = datetime.strptime(job["end_date"],   "%Y-%m-%d")
    partition_size  = job.get("partition_size")
    partition_unit  = job.get("partition_unit")
    max_cloud_cover = job.get("max_cloud_cover")
    _ep             = job.get("extra_params")
    extra_params    = json.loads(_ep) if _ep else None
    date_mode       = job.get("date_mode") or "range"
    date_interval   = job.get("date_interval")
    monthly_cloud_fill = bool(_APP_CFG.get("sentinel", {}).get("monthly_cloud_fill", False)) and date_mode == "monthly"
    date_pairs      = _generate_date_pairs(start_date, end_date, date_mode, date_interval, monthly_cloud_fill)

    with _state_lock:
        state = _job_states[jid] = {k: _blank() for k in _PROC_KEYS}

    try:
        with _sched_semaphore:
            _start_processors(
                selected, folder, start_date, end_date, bbox,
                partition_size, partition_unit, max_cloud_cover,
                extra_params=extra_params, date_pairs=date_pairs, state=state,
                monthly_cloud_fill=monthly_cloud_fill,
            )

            # Block until all selected processors finish (up to 24 hours)
            for _ in range(2880):
                time.sleep(30)
                with _state_lock:
                    phases = [state[k]["phase"] for k in selected]
                if all(p in ("done", "error", "idle") for p in phases):
                    break
    finally:
        with _state_lock:
            _job_states.pop(jid, None)


# ── Scheduler ─────────────────────────────────────────────────────────────────
try:
    from utils.scheduler import Scheduler as _SchedulerClass
    _scheduler = _SchedulerClass(_execute_scheduled_job)
except Exception as _se:
    _scheduler = None
    print(f"  [warn] Could not initialise scheduler: {_se}")


# ── MGRS tile helpers ─────────────────────────────────────────────────────────
def _tile_polygon(sample_lat, sample_lng, tile_name):
    """Return a GeoJSON Feature for the MGRS 100km tile containing (sample_lat, sample_lng)."""
    try:
        m = _re.match(r'^(\d{1,2})[A-Z][A-Z]{2}$', tile_name)
        if not m:
            return None
        zone_num = int(m.group(1))
        epsg = (32600 if sample_lat >= 0 else 32700) + zone_num

        to_utm = _pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        to_wgs = _pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

        e, n = to_utm.transform(sample_lng, sample_lat)
        sw_e = math.floor(e / 100000) * 100000
        sw_n = math.floor(n / 100000) * 100000

        corners = []
        for de, dn in [(0,0),(100000,0),(100000,100000),(0,100000),(0,0)]:
            lng, lat = to_wgs.transform(sw_e + de, sw_n + dn)
            corners.append([round(lng, 5), round(lat, 5)])

        return {
            "type": "Feature",
            "properties": {"name": tile_name},
            "geometry": {"type": "Polygon", "coordinates": [corners]},
        }
    except Exception:
        return None


def _generate_mgrs_tiles(west, south, east, north, max_tiles=500):
    """Generate MGRS 100km tile GeoJSON features for the given WGS84 viewport."""
    m = _mgrs_lib.MGRS()
    seen = set()
    features = []

    step = 0.5
    lat = max(-79.5, south)
    while lat <= min(83.5, north) + 1e-9:
        lng = west
        while lng <= east + 1e-9:
            try:
                clat = max(-79.9, min(83.9, lat))
                clng = ((lng + 180) % 360) - 180  # normalise to [-180, 180]
                name = m.toMGRS(clat, clng, MGRSPrecision=0).replace(' ', '')
                if name and name not in seen and _re.match(r'^\d{1,2}[A-Z][A-Z]{2}$', name):
                    seen.add(name)
                    feat = _tile_polygon(clat, clng, name)
                    if feat:
                        features.append(feat)
                        if len(features) >= max_tiles:
                            return features
            except Exception:
                pass
            lng += step
        lat += step
    return features

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

import logging
logging.getLogger("werkzeug").setLevel(logging.ERROR)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status")
def status():
    with _state_lock:
        return jsonify({k: dict(v) for k, v in _download_state.items()})

@app.route("/api/config")
def api_config():
    env = _read_env()
    return jsonify({
        "debug": _DEBUG_MODE,
        "output_destination": _OUTPUT_DESTINATION,
        "credentials_missing": {
            "earthdata": not bool(env.get("EARTHDATA_TOKEN", "")),
            "eodata": not bool(env.get("EODATA_ACCESS_KEY", "")) or not bool(env.get("EODATA_SECRET_KEY", "")),
        },
    })

@app.route("/api/settings", methods=["GET"])
def get_settings():
    env = _read_env()
    return jsonify({
        "earthdata_token":  env.get("EARTHDATA_TOKEN",   ""),
        "eodata_access_key": env.get("EODATA_ACCESS_KEY", ""),
        "eodata_secret_key": env.get("EODATA_SECRET_KEY", ""),
    })

@app.route("/api/settings", methods=["POST"])
def post_settings():
    data = request.get_json(silent=True) or {}
    try:
        _write_env({
            "EARTHDATA_TOKEN":   data.get("earthdata_token",   ""),
            "EODATA_ACCESS_KEY": data.get("eodata_access_key", ""),
            "EODATA_SECRET_KEY": data.get("eodata_secret_key", ""),
        })
    except OSError as e:
        return jsonify({"error": f"Could not write .env: {e}"}), 500
    return jsonify({"status": "saved"})

@app.route("/api/mgrs-tiles")
def mgrs_tiles():
    if not _MGRS_OK:
        return jsonify({"error": "mgrs/pyproj not installed — run: pip install mgrs pyproj"}), 503
    try:
        west  = float(request.args.get("west",  0))
        south = float(request.args.get("south", 0))
        east  = float(request.args.get("east",  0))
        north = float(request.args.get("north", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid bbox parameters"}), 400

    if (east - west) > 50 or (north - south) > 40:
        return jsonify({"type": "FeatureCollection", "features": []})

    features = _generate_mgrs_tiles(west, south, east, north)
    return jsonify({"type": "FeatureCollection", "features": features})

@app.route("/api/browse-folder")
def browse_folder():
    folder = ""
    if platform.system() == "Darwin":
        try:
            r = subprocess.run(
                ["osascript", "-e",
                 'POSIX path of (choose folder with prompt "Select output folder:")'],
                capture_output=True, text=True, timeout=120,
            )
            if r.returncode == 0:
                folder = r.stdout.strip().rstrip("/")
        except Exception:
            pass
    else:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw()
            if platform.system() == "Windows":
                root.wm_attributes("-topmost", 1)
            folder = filedialog.askdirectory(title="Select Output Folder") or ""
            root.destroy()
        except Exception:
            pass
    return jsonify({"folder": folder})

@app.route("/api/schedule", methods=["POST"])
def schedule():
    data            = request.get_json(silent=True) or {}
    bbox_data       = data.get("bbox")
    start_str       = data.get("start_date")
    end_str         = data.get("end_date")
    folder          = data.get("folder") or ""
    selected        = data.get("processors", [])
    schedule_data   = data.get("schedule")

    partition_size  = data.get("partition_size") if data.get("partition_enabled") else None
    partition_unit  = data.get("partition_unit") if data.get("partition_enabled") else None
    max_cloud_cover = data.get("max_cloud_cover") if data.get("cloud_filter_enabled") else None
    extra_params    = data.get("extra_params") or None
    date_mode       = data.get("date_mode", "range")
    date_interval   = data.get("date_interval")

    # ── Validation ─────────────────────────────────────────────────────────────
    required_fields = [bbox_data, start_str, end_str]
    if _OUTPUT_DESTINATION != "s3":
        required_fields.append(folder)
    if not all(required_fields):
        return jsonify({"error": "Missing required fields"}), 400
    if not selected:
        return jsonify({"error": "No processors selected"}), 400
    if not schedule_data:
        return jsonify({"error": "Missing schedule configuration"}), 400
    if not _PROCS_OK:
        return jsonify({"error": "Processor modules could not be imported — check dependencies"}), 500
    if not _scheduler:
        return jsonify({"error": "Scheduler not available"}), 500

    stype = schedule_data.get("type")
    if stype == "once":
        if not schedule_data.get("date") or not schedule_data.get("time"):
            return jsonify({"error": "Provide a date and time for the one-time schedule"}), 400
    elif stype == "recurring":
        if not all([schedule_data.get("interval"), schedule_data.get("unit"), schedule_data.get("start")]):
            return jsonify({"error": "Provide interval, unit, and start date for the recurring schedule"}), 400
        start_dt = datetime.strptime(
            f"{schedule_data['start']} {schedule_data.get('time', '00:00')}", "%Y-%m-%d %H:%M"
        )
        if not _DEBUG_MODE and start_dt <= datetime.now():
           return jsonify({"error": "Recurring start date/time must be in the future"}), 400
    else:
        return jsonify({"error": "schedule.type must be 'once' or 'recurring'"}), 400

    bbox = [bbox_data["minLng"], bbox_data["minLat"], bbox_data["maxLng"], bbox_data["maxLat"]]

    job = _scheduler.add_job({
        "processors":     selected,
        "bbox":           bbox,
        "start_date":     start_str,
        "end_date":       end_str,
        "folder":         folder,
        "partition_size": partition_size,
        "partition_unit": partition_unit,
        "max_cloud_cover": max_cloud_cover,
        "extra_params":   extra_params,
        "schedule":       schedule_data,
        "debug":          _DEBUG_MODE,
        "date_mode":      date_mode,
        "date_interval":  date_interval,
    })

    return jsonify({
        "status":        "created",
        "id":            job["id"],
        "next_run":      job["next_run"],
        "schedule_type": job["schedule_type"],
    })

@app.route("/api/schedulers", methods=["GET"])
def list_schedulers():
    if not _scheduler:
        return jsonify({"active": [], "inactive": []})
    data = _scheduler.list_jobs()
    with _state_lock:
        for j in data["active"]:
            state = _job_states.get(j["id"])
            if state:
                j["progress"] = {k: dict(v) for k, v in state.items()}
    return jsonify(data)

@app.route("/api/schedulers/<int:job_id>", methods=["DELETE"])
def delete_scheduler(job_id):
    if not _scheduler:
        return jsonify({"error": "Scheduler not available"}), 500
    ok = _scheduler.delete_job(job_id)
    if ok:
        return jsonify({"status": "cancelled"})
    return jsonify({"error": "Job not found or already completed"}), 404

@app.route("/api/schedulers/<int:job_id>/rerun", methods=["POST"])
def rerun_scheduler(job_id):
    """Immediately trigger a job's download using its stored date range.

    Works for both active jobs (run now, don't touch next_run) and
    inactive/completed/cancelled jobs (one-shot replay of stored dates).
    The request returns instantly; the download runs in a background thread.
    """
    if not _scheduler:
        return jsonify({"error": "Scheduler not available"}), 500
    job = _scheduler.get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    if job["id"] in _scheduler._running:
        return jsonify({"error": "Job is already running"}), 409

    threading.Thread(
        target=_execute_scheduled_job,
        args=(job,),
        daemon=True,
        name=f"rerun-job-{job_id}",
    ).start()

    return jsonify({
        "status":     "triggered",
        "id":         job["id"],
        "start_date": job["start_date"],
        "end_date":   job["end_date"],
    })

@app.route("/api/download", methods=["POST"])
def download():
    data      = request.get_json(silent=True) or {}
    bbox_data = data.get("bbox")
    start_str = data.get("start_date")
    end_str   = data.get("end_date")
    folder    = data.get("folder") or ""
    selected  = data.get("processors", [])
    tile_name = data.get("tile_name")

    partition_size  = data.get("partition_size") if data.get("partition_enabled") else None
    partition_unit  = data.get("partition_unit") if data.get("partition_enabled") else None
    max_cloud_cover = data.get("max_cloud_cover") if data.get("cloud_filter_enabled") else None
    extra_params    = data.get("extra_params") or None
    date_mode       = data.get("date_mode", "range")
    date_interval   = data.get("date_interval")

    required_fields = [bbox_data, start_str, end_str]
    if _OUTPUT_DESTINATION != "s3":
        required_fields.append(folder)
    if not all(required_fields):
        return jsonify({"error": "Missing required fields"}), 400
    if not selected:
        return jsonify({"error": "No processors selected"}), 400

    _env = _read_env()
    if any(p in selected for p in ("dnb", "swir")) and not _env.get("EARTHDATA_TOKEN", ""):
        return jsonify({"error": "EARTHDATA_TOKEN is not set. Open Settings to add your NASA Earthdata token."}), 400
    if any(p in selected for p in ("sentinel", "sentinel1_grd", "sentinel1_slc")):
        if not _env.get("EODATA_ACCESS_KEY", "") or not _env.get("EODATA_SECRET_KEY", ""):
            return jsonify({"error": "EODATA credentials are not set. Open Settings to add your EODATA access key and secret key."}), 400

    if not _PROCS_OK:
        return jsonify({"error": "Processor modules could not be imported — check dependencies"}), 500

    bbox       = [bbox_data["minLng"], bbox_data["minLat"], bbox_data["maxLng"], bbox_data["maxLat"]]
    start_date = datetime.strptime(start_str, "%Y-%m-%d")
    end_date   = datetime.strptime(end_str,   "%Y-%m-%d")
    monthly_cloud_fill = bool(_APP_CFG.get("sentinel", {}).get("monthly_cloud_fill", False)) and date_mode == "monthly"
    date_pairs = _generate_date_pairs(start_date, end_date, date_mode, date_interval, monthly_cloud_fill)

    _start_processors(
        selected, folder, start_date, end_date, bbox,
        partition_size, partition_unit, max_cloud_cover, tile_name,
        extra_params=extra_params, date_pairs=date_pairs,
        monthly_cloud_fill=monthly_cloud_fill,
    )
    return jsonify({"status": "started", "processors": selected, "date_count": len(date_pairs)})

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser(description="SENTINEL — Satellite Image Acquisition Interface")
    _parser.add_argument("--port", type=int, default=5444, help="Port to run the server on (default: 5432)")
    PORT = _parser.parse_args().port

    def _open():
        time.sleep(1.4)
        webbrowser.open(f"http://localhost:{PORT}")

    print()
    print("  \u256d\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u256e")
    print("  \u2502   SENTINEL \u2014 Satellite Acquisition UI    \u2502")
    print("  \u2570\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u256f")
    if not _PROCS_OK:
        print("  \u26a0  Processor import failed \u2014 check dependencies")
    if not _scheduler:
        print("  \u26a0  Scheduler unavailable \u2014 check scheduler.py")
    print(f"  \u25b6  http://localhost:{PORT}")
    print(f"  \U0001f4dd  Logs: {_LOG_PATH}")
    print("  Press Ctrl+C to stop\n")

    threading.Thread(target=_open, daemon=True).start()
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
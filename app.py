"""FaceAttend - camera-based face-recognition attendance system.

Run:  python app.py      then open http://localhost:8000
Models (YuNet detector + SFace recognizer) download automatically on first run.
"""
import asyncio, base64, io, os, re, secrets, sqlite3, sys, threading, time, traceback, urllib.request
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")  # hides harmless decoder warnings; set to 24 to see them again
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;8000000|stimeout;8000000|fflags;nobuffer|flags;low_delay|analyzeduration;1000000|probesize;500000")  # avoids garbled RTSP video

import cv2
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from openpyxl import Workbook
from pydantic import BaseModel


def _quiet_decoder_log():
    """OpenCV's bundled decoder prints harmless '[h264 @ ...]' warnings straight to the console and ignores
    log-level settings in some builds. Pass everything through except those lines. (Hide-only; other output is untouched.)"""
    if os.getenv("SHOW_DECODER_LOG"):
        return
    try:
        sys.stderr.flush()
        saved = os.dup(2)
        r, w = os.pipe()
        os.dup2(w, 2)
        os.close(w)
        out = os.fdopen(saved, "wb", buffering=0)

        def pump():
            with os.fdopen(r, "rb") as src:
                for line in src:
                    if not line.lstrip().startswith(b"[h264 @"):
                        try:
                            out.write(line)
                        except Exception:
                            pass
        threading.Thread(target=pump, daemon=True).start()
    except Exception:
        pass


_quiet_decoder_log()

BASE = Path(__file__).parent
DATA, MODELS = BASE / "data", BASE / "models"
PHOTOS, SNAPS = DATA / "photos", DATA / "snaps"
for p in (PHOTOS, SNAPS, MODELS):
    p.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA / "attendance.db"

ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASS = os.getenv("ADMIN_PASSWORD", "admin123")

MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

DEFAULTS = {
    "camera": "0",          # webcam index, or an RTSP/HTTP URL
    "threshold": "0.40",    # cosine similarity needed to accept a match
    "confirm_frames": "3",  # consecutive frames a face must match before marking
    "min_face": "70",       # smallest face width (px) accepted; filters distant faces
    "cooldown": "30",       # seconds between database writes for one person
    "shift_start": "09:30",
    "grace": "10",          # minutes after shift start before "Late"
    "weekly_off": "6",      # weekday numbers (Mon=0 ... Sun=6), comma separated
    "save_unknown": "1",    # keep snapshots of unrecognised faces
    "liveness": "1",        # 1 = only mark live people (rejects photos and screens), 0 = off
    "liveness_min": "0.12", # how much the face geometry must change (head movement); lower = easier
}
LIVE_WINDOW = 4.0   # seconds of recent frames examined for movement
LIVE_TTL = 8.0      # seconds a person stays "live" after moving

# ---------------------------------------------------------------- database
@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS employees(emp_id TEXT PRIMARY KEY, name TEXT NOT NULL, dept TEXT DEFAULT '', active INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS embeddings(id INTEGER PRIMARY KEY AUTOINCREMENT, emp_id TEXT, vec BLOB);
        CREATE TABLE IF NOT EXISTS attendance(emp_id TEXT, day TEXT, check_in TEXT, check_out TEXT, status TEXT, snap TEXT, source TEXT DEFAULT 'camera', PRIMARY KEY(emp_id, day));
        CREATE TABLE IF NOT EXISTS unknown(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, snap TEXT);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS cameras(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, source TEXT NOT NULL, enabled INTEGER DEFAULT 1);
        """)


def load_settings():
    with conn() as c:
        rows = c.execute("SELECT key, value FROM settings").fetchall()
    d = dict(DEFAULTS)
    d.update({r["key"]: r["value"] for r in rows if r["key"] in DEFAULTS})
    return d


SETTINGS_VERSION = {"v": 0}

# ---------------------------------------------------------------- recognition
def ensure_models():
    for name, url in MODEL_URLS.items():
        path = MODELS / name
        if not path.exists() or path.stat().st_size < 100_000:
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, path)
            if path.stat().st_size < 100_000:
                path.unlink()
                raise RuntimeError(f"Could not download {name}. Download it manually from {url} and put it in the models folder.")


class Engine:
    def __init__(self):
        ensure_models()
        self.det = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        self.lock = threading.Lock()

    def faces(self, img):
        with self.lock:
            h, w = img.shape[:2]
            self.det.setInputSize((w, h))
            _, f = self.det.detect(img)
        return [] if f is None else list(f)

    def embed(self, img, face):
        with self.lock:
            e = self.rec.feature(self.rec.alignCrop(img, face))
        e = e.flatten().astype(np.float32)
        return e / np.linalg.norm(e)


class Gallery:
    def __init__(self):
        self.state = ([], np.zeros((0, 128), np.float32), {})

    def load(self):
        with conn() as c:
            names = {r["emp_id"]: r["name"] for r in c.execute("SELECT emp_id, name FROM employees WHERE active=1")}
            rows = c.execute("SELECT emp_id, vec FROM embeddings").fetchall()
        ids, vecs = [], []
        for r in rows:
            if r["emp_id"] in names:
                ids.append(r["emp_id"])
                vecs.append(np.frombuffer(r["vec"], np.float32))
        mat = np.vstack(vecs) if vecs else np.zeros((0, 128), np.float32)
        self.state = (ids, mat, names)

    def match(self, e):
        ids, mat, _ = self.state
        if not ids:
            return None, 0.0
        sims = mat @ e
        i = int(np.argmax(sims))
        return ids[i], float(sims[i])


ENGINE: Engine = None
GAL = Gallery()


def placeholder(msg):
    img = np.full((480, 640, 3), 28, np.uint8)
    cv2.putText(img, msg, (40, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (210, 210, 210), 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


def save_crop(frame, box, path):
    x, y, w, h = box
    m = int(0.25 * max(w, h))
    crop = frame[max(0, y - m): y + h + m, max(0, x - m): x + w + m]
    if crop.size:
        cv2.imwrite(str(path), crop)


class Grabber(threading.Thread):
    """Reads the camera in the background and keeps only the newest frame, so slow face analysis
    never makes the video lag behind real time (an RTSP stream would otherwise queue up frames)."""
    daemon = True

    def __init__(self, src):
        super().__init__()
        self.src, self.frame, self.seq = src, None, 0
        self.opened, self.dead, self.stop = None, False, False

    def run(self):
        s = self.src
        if s.isdigit():
            cap = cv2.VideoCapture(int(s), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(s))
        else:
            cap = cv2.VideoCapture(s)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        self.opened = cap.isOpened()
        fails = 0
        while self.opened and not self.stop:
            ok, frame = cap.read()
            if ok:
                fails = 0
                self.frame, self.seq = frame, self.seq + 1
            else:
                fails += 1
                if fails > 30:
                    break
                time.sleep(0.05)
        self.dead = True
        cap.release()


class Worker(threading.Thread):
    daemon = True

    def __init__(self, cid, name, src):
        super().__init__()
        self.cid, self.name, self.src, self.stop_flag = cid, name, src, False
        self.jpg = placeholder("Starting camera...")
        self.state = "starting"
        self.streak, self.last_unknown = {}, 0.0
        self.last_mark = LAST_MARK  # shared by all cameras, so one person seen on two cameras is written once
        self.samples, self.live_until = {}, {}
        self.last_error, self.marked = "", {}

    def is_live(self, eid, f, now, S):
        """A flat photo or screen keeps the same nose-to-eyes proportions however it is tilted;
        a real 3D head changes them when it turns or nods. Require that change."""
        if S["liveness"] != "1":
            return True
        p = np.asarray(f[4:14], dtype=np.float32).reshape(5, 2)  # eyes, nose, mouth corners
        eye_d = float(np.hypot(*(p[1] - p[0])))
        eye_y, mouth_y = (p[0][1] + p[1][1]) / 2, (p[3][1] + p[4][1]) / 2
        if eye_d < 10 or mouth_y - eye_y < 5:
            return False
        yaw = (p[2][0] - (p[0][0] + p[1][0]) / 2) / eye_d
        pitch = (p[2][1] - eye_y) / (mouth_y - eye_y)
        buf = self.samples.setdefault(eid, deque())
        buf.append((now, yaw, pitch))
        while buf and now - buf[0][0] > LIVE_WINDOW:
            buf.popleft()
        if len(buf) >= 8:
            a = np.array([[y, q] for _, y, q in buf])
            sm = np.stack([np.convolve(a[:, i], np.ones(3) / 3, mode="valid") for i in range(2)], axis=1)
            spread = max(np.percentile(sm[:, i], 90) - np.percentile(sm[:, i], 10) for i in range(2))
            if spread >= float(S["liveness_min"]):
                self.live_until[eid] = now + LIVE_TTL
        return now < self.live_until.get(eid, 0)

    def run(self):
        tag = f"[{self.name}]"
        while not self.stop_flag:
            S = load_settings()
            ver = SETTINGS_VERSION["v"]
            g = Grabber(self.src)
            g.start()
            t0 = time.time()
            while g.opened is None and not self.stop_flag and time.time() - t0 < 40:
                time.sleep(0.1)
            if self.stop_flag:
                g.stop = True
                break
            if not g.opened:
                g.stop = True
                print(f"{tag} Could not open the camera stream - check IP, port, account and path.")
                self.state = "offline"
                self.jpg = placeholder("Camera offline - check Settings")
                self._pause(3)
                continue
            self.state = "connecting"  # port opened, but don't call it online until real video arrives
            t1 = time.time()
            while g.seq == 0 and not g.dead and not self.stop_flag and time.time() - t1 < 30:
                time.sleep(0.1)
            if g.seq == 0:
                g.stop = True
                if not self.stop_flag:
                    self.state = "offline"
                    self.jpg = placeholder("Connected, but no video")
                    print(f"{tag} Camera opened but sent no frames. Check the camera account/password, or try the sub stream (/stream2).")
                    self._pause(3)
                continue
            self.state = "online"
            last, last_new = 0, time.time()
            while not self.stop_flag and not g.dead:
                if SETTINGS_VERSION["v"] != ver:  # recognition settings changed: reload them, keep the camera connected
                    S, ver = load_settings(), SETTINGS_VERSION["v"]
                if g.seq == last:
                    if time.time() - last_new > 10:  # stream froze (Wi-Fi drop, camera stopped sending): reconnect
                        print(f"{tag} No new video for 10 s - reconnecting to the camera.")
                        break
                    time.sleep(0.005)
                    continue
                last, frame, last_new = g.seq, g.frame, time.time()
                try:
                    self.process(frame, S)
                except Exception as exc:  # keep the loop alive, but say what went wrong
                    traceback.print_exc()
                    self.last_error = f"{type(exc).__name__}: {exc}"
            g.stop = True
            if not self.stop_flag:
                print(f"{tag} Camera stream ended (dead={g.dead}) - reconnecting.")
                self.state = "connecting"
                self.jpg = placeholder("Reconnecting...")
                self._pause(3)  # let the camera free the old stream slot before reconnecting

    def _pause(self, secs):
        end = time.time() + secs
        while time.time() < end and not self.stop_flag:
            time.sleep(0.1)

    def process(self, frame, S):
        h, w = frame.shape[:2]
        if w > 800:
            frame = cv2.resize(frame, (800, int(h * 800 / w)))
        thr, need = float(S["threshold"]), int(S["confirm_frames"])
        min_face, now = int(S["min_face"]), time.time()
        seen = set()
        for f in ENGINE.faces(frame):
            x, y, fw, fh = [int(v) for v in f[:4]]
            label, color = "Unknown", (60, 60, 220)
            if fw < min_face:
                label, color = "Come closer", (0, 170, 230)
            else:
                eid, score = GAL.match(ENGINE.embed(frame, f))
                if eid and score >= thr:
                    seen.add(eid)
                    self.streak[eid] = self.streak.get(eid, 0) + 1
                    name = GAL.state[2][eid]
                    label, color = f"{name} {score:.2f}", (60, 180, 60)
                    live = self.is_live(eid, f, now, S)
                    if self.streak[eid] < need:
                        label = f"{name} {score:.2f} ({self.streak[eid]}/{need})"
                    elif not live:
                        label, color = "Move your head a little", (0, 170, 230)
                    else:
                        self.mark(eid, frame, (x, y, fw, fh), S)
                        if self.last_error:
                            label, color = "Could not save attendance", (40, 40, 200)
                        elif now - self.marked.get(eid, 0) < 6:
                            label = f"{name} - recorded"
                elif S["save_unknown"] == "1" and now - self.last_unknown > 20:
                    self.last_unknown = now
                    name = f"unknown_{int(now)}.jpg"
                    save_crop(frame, (x, y, fw, fh), SNAPS / name)
                    with conn() as c:
                        c.execute("INSERT INTO unknown(ts, snap) VALUES(?,?)", (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name))
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
            cv2.rectangle(frame, (x, y - 24), (x + max(fw, 150), y), color, -1)
            cv2.putText(frame, label, (x + 4, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        for k in self.streak:
            if k not in seen:
                self.streak[k] = 0
        self.jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()

    def mark(self, eid, frame, box, S):
        now = time.time()
        if now - self.last_mark.get(eid, 0) < float(S["cooldown"]):
            return
        self.last_mark[eid] = now
        try:
            dt = datetime.now()
            day, t = dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")
            with conn() as c:
                row = c.execute("SELECT * FROM attendance WHERE emp_id=? AND day=?", (eid, day)).fetchone()
                if row is None:
                    hh, mm = parse_hhmm(S["shift_start"])
                    shift = dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
                    late = dt > shift + timedelta(minutes=int(float(S["grace"])))
                    snap = f"{day}_{eid}.jpg"
                    save_crop(frame, box, SNAPS / snap)
                    c.execute("INSERT INTO attendance(emp_id, day, check_in, status, snap) VALUES(?,?,?,?,?)",
                              (eid, day, t, "Late" if late else "Present", snap))
                else:  # every later sighting moves check-out forward, so it ends up as the last detection
                    c.execute("UPDATE attendance SET check_out=? WHERE emp_id=? AND day=?", (t, eid, day))
            self.marked[eid], self.last_error = now, ""
        except Exception as exc:
            self.last_mark[eid] = 0  # try again on the next frame
            traceback.print_exc()
            self.last_error = f"{type(exc).__name__}: {exc}"


WORKERS = {}      # camera id -> Worker (one background thread per enabled camera)
LAST_MARK = {}    # emp_id -> time of last database write, shared by every camera
_wlock = threading.Lock()


def migrate_cameras():
    """First start after upgrading: turn the old single 'camera' setting into Camera 1."""
    with conn() as c:
        if c.execute("SELECT COUNT(*) FROM cameras").fetchone()[0] == 0:
            src = load_settings()["camera"].strip()
            if src:
                c.execute("INSERT INTO cameras(name, source) VALUES(?,?)", ("Camera 1", src))


def sync_workers():
    """Make the running camera threads match the cameras table (start new, stop removed or changed)."""
    with _wlock:
        with conn() as c:
            rows = c.execute("SELECT id, name, source, enabled FROM cameras ORDER BY id").fetchall()
        want = {r["id"]: r for r in rows if r["enabled"]}
        for cid in list(WORKERS):
            w, r = WORKERS[cid], want.get(cid)
            if r is None or r["source"].strip() != w.src:
                w.stop_flag = True
                del WORKERS[cid]
            else:
                w.name = r["name"]
        for cid, r in want.items():
            if cid not in WORKERS:
                w = Worker(cid, r["name"], r["source"].strip())
                WORKERS[cid] = w
                w.start()


def parse_hhmm(text, default=(9, 30)):
    """Accepts 9:30, 09:30, 09:30:00, 9.30, 9:30 PM ..."""
    m = re.match(r"^\s*(\d{1,2})\s*[:.]\s*(\d{2})(?:[:.]\d{2})?\s*([AaPp][Mm])?\s*$", str(text))
    if not m:
        return default
    h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return (h, mi) if h < 24 and mi < 60 else default


# ---------------------------------------------------------------- reports
def hours_between(a, b):
    if not (a and b):
        return None
    d = datetime.strptime(b, "%H:%M:%S") - datetime.strptime(a, "%H:%M:%S")
    return round(d.total_seconds() / 3600, 2)


def report(day):
    off = {int(x) for x in load_settings()["weekly_off"].split(",") if x.strip().isdigit()}
    is_off = datetime.strptime(day, "%Y-%m-%d").weekday() in off
    with conn() as c:
        emps = c.execute("SELECT * FROM employees WHERE active=1 ORDER BY name").fetchall()
        recs = {r["emp_id"]: r for r in c.execute("SELECT * FROM attendance WHERE day=?", (day,))}
    out = []
    for e in emps:
        r = recs.get(e["emp_id"])
        out.append({
            "emp_id": e["emp_id"], "name": e["name"], "dept": e["dept"], "day": day,
            "check_in": r["check_in"] if r else None, "check_out": r["check_out"] if r else None,
            "hours": hours_between(r["check_in"], r["check_out"]) if r else None,
            "status": r["status"] if r else ("Weekly Off" if is_off else "Absent"),
            "snap": r["snap"] if r else None, "source": r["source"] if r else None,
        })
    return out


def parse_day(s):
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return s
    except ValueError:
        raise HTTPException(400, "Date must be YYYY-MM-DD")


def clean_time(t):
    if not t:
        return None
    t = t.strip()
    if len(t) == 5:
        t += ":00"
    try:
        datetime.strptime(t, "%H:%M:%S")
    except ValueError:
        raise HTTPException(400, "Time must be HH:MM")
    return t

# ---------------------------------------------------------------- enrolment
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def enroll_photos(emp_id, uploads):
    added, problems = 0, []
    folder = PHOTOS / emp_id
    folder.mkdir(parents=True, exist_ok=True)
    for fname, data in uploads:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            problems.append(f"{fname}: not an image")
            continue
        if max(img.shape[:2]) > 1600:
            s = 1600 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s)
        faces = ENGINE.faces(img)
        if not faces:
            problems.append(f"{fname}: no face found")
            continue
        face = max(faces, key=lambda f: f[2] * f[3])
        vec = ENGINE.embed(img, face)
        cv2.imwrite(str(folder / f"{int(time.time() * 1000)}_{added}.jpg"), img)
        with conn() as c:
            c.execute("INSERT INTO embeddings(emp_id, vec) VALUES(?,?)", (emp_id, vec.tobytes()))
        added += 1
    GAL.load()
    return added, problems

# ---------------------------------------------------------------- web app
security = HTTPBasic()


def auth(cred: HTTPBasicCredentials = Depends(security)):
    ok = secrets.compare_digest(cred.username.encode(), ADMIN_USER.encode()) and \
        secrets.compare_digest(cred.password.encode(), ADMIN_PASS.encode())
    if not ok:
        raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Basic"})


@asynccontextmanager
async def lifespan(app):
    global ENGINE
    init_db()
    ENGINE = Engine()
    GAL.load()
    migrate_cameras()
    sync_workers()
    yield
    for w in list(WORKERS.values()):
        w.stop_flag = True


app = FastAPI(title="FaceAttend", dependencies=[Depends(auth)], lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


@app.get("/video")
@app.get("/video/{cid}")
async def video(request: Request, cid: int = 0):
    async def gen():
        # stops as soon as the browser goes away, so Ctrl+C is never blocked by an open stream
        while not await request.is_disconnected():
            w = WORKERS.get(cid) if cid else next(iter(WORKERS.values()), None)
            if w is None:
                break
            yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + w.jpg + b"\r\n"
            await asyncio.sleep(0.06)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f")


@app.get("/snap/{cid}")
def snap(cid: int):
    """Latest frame of one camera. The Live page fetches this repeatedly instead of holding one endless stream open."""
    w = WORKERS.get(cid)
    if w is None:
        raise HTTPException(404, "Camera not found")
    return Response(w.jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/file/{kind}/{name:path}")
def file(kind: str, name: str):
    root = {"photos": PHOTOS, "snaps": SNAPS}.get(kind)
    if root is None:
        raise HTTPException(404)
    p = (root / name).resolve()
    if root.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/status")
def status():
    rows = report(datetime.now().strftime("%Y-%m-%d"))
    count = lambda s: sum(1 for r in rows if r["status"] == s)
    events = []  # built from saved records, so it survives restarts
    for r in rows:
        if r["check_in"]:
            events.append({"time": r["check_in"], "name": r["name"], "type": "Check-in" + (" (late)" if r["status"] == "Late" else "")})
        if r["check_out"]:
            events.append({"time": r["check_out"], "name": r["name"], "type": "Last seen (check-out)"})
    events.sort(key=lambda e: e["time"], reverse=True)
    ws = list(WORKERS.values())
    states = [w.state for w in ws]
    overall = "online" if "online" in states else ("starting" if states and any(x != "offline" for x in states) else "offline")
    return {
        "camera": overall, "cameras": [{"id": w.cid, "name": w.name, "state": w.state} for w in ws],
        "problem": next((w.last_error for w in ws if w.last_error), ""),
        "employees": len(rows), "events": events[:30],
        "present": count("Present"), "late": count("Late"), "absent": count("Absent"),
        "other": count("Leave") + count("Half Day") + count("Weekly Off"),
    }


@app.get("/api/attendance")
def attendance(day: str):
    return report(parse_day(day))


class Manual(BaseModel):
    emp_id: str
    day: str
    status: str
    check_in: Optional[str] = None
    check_out: Optional[str] = None


@app.post("/api/attendance/manual")
def manual(m: Manual):
    parse_day(m.day)
    with conn() as c:
        if not c.execute("SELECT 1 FROM employees WHERE emp_id=?", (m.emp_id,)).fetchone():
            raise HTTPException(404, "Unknown employee")
        if m.status == "Absent":
            c.execute("DELETE FROM attendance WHERE emp_id=? AND day=?", (m.emp_id, m.day))
        else:
            c.execute("""INSERT INTO attendance(emp_id, day, check_in, check_out, status, source) VALUES(?,?,?,?,?,'manual')
                         ON CONFLICT(emp_id, day) DO UPDATE SET check_in=excluded.check_in,
                         check_out=excluded.check_out, status=excluded.status, source='manual'""",
                      (m.emp_id, m.day, clean_time(m.check_in), clean_time(m.check_out), m.status))
    return {"ok": True}


@app.get("/api/export")
def export(start: str, end: str):
    d0 = datetime.strptime(parse_day(start), "%Y-%m-%d")
    d1 = datetime.strptime(parse_day(end), "%Y-%m-%d")
    if d1 < d0 or (d1 - d0).days > 366:
        raise HTTPException(400, "Range must be 1 to 366 days")
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    ws.append(["Date", "Employee ID", "Name", "Department", "Check-in", "Check-out", "Hours", "Status", "Source"])
    d = d0
    while d <= d1:
        for r in report(d.strftime("%Y-%m-%d")):
            ws.append([r["day"], r["emp_id"], r["name"], r["dept"], r["check_in"], r["check_out"], r["hours"], r["status"], r["source"]])
        d += timedelta(days=1)
    for col, width in zip("ABCDEFGHI", (12, 14, 24, 18, 11, 11, 8, 12, 10)):
        ws.column_dimensions[col].width = width
    buf = io.BytesIO()
    wb.save(buf)
    return Response(buf.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="attendance_{start}_to_{end}.xlsx"'})


@app.get("/api/employees")
def employees():
    with conn() as c:
        rows = c.execute("""SELECT e.*, (SELECT COUNT(*) FROM embeddings m WHERE m.emp_id=e.emp_id) AS photos
                            FROM employees e ORDER BY e.name""").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        pics = sorted((PHOTOS / r["emp_id"]).glob("*.jpg"))
        d["photo"] = f"{r['emp_id']}/{pics[0].name}" if pics else None
        out.append(d)
    return out


@app.post("/api/employees")
async def add_employee(emp_id: str = Form(...), name: str = Form(...), dept: str = Form(""),
                       files: List[UploadFile] = File(default=[])):
    emp_id = emp_id.strip()
    if not ID_RE.match(emp_id) or not name.strip():
        raise HTTPException(400, "ID may use letters, digits, - and _ only; name is required")
    with conn() as c:
        if c.execute("SELECT 1 FROM employees WHERE emp_id=?", (emp_id,)).fetchone():
            raise HTTPException(409, "That employee ID already exists")
        c.execute("INSERT INTO employees(emp_id, name, dept) VALUES(?,?,?)", (emp_id, name.strip(), dept.strip()))
    uploads = [(f.filename, await f.read()) for f in files]
    added, problems = enroll_photos(emp_id, uploads)
    return {"added": added, "problems": problems}


@app.post("/api/employees/{emp_id}/photos")
async def add_photos(emp_id: str, files: List[UploadFile] = File(...)):
    if not ID_RE.match(emp_id):
        raise HTTPException(400, "Bad ID")
    uploads = [(f.filename, await f.read()) for f in files]
    added, problems = enroll_photos(emp_id, uploads)
    return {"added": added, "problems": problems}


@app.post("/api/employees/bulk")
async def bulk(files: List[UploadFile] = File(...)):
    """Files named  EMP001_Jane Doe.jpg  (extra photos: EMP001_Jane Doe_2.jpg) create or extend employees."""
    created, added, problems = 0, 0, []
    for f in files:
        stem = Path(f.filename).stem
        parts = stem.split("_")
        emp_id = parts[0].strip()
        if not ID_RE.match(emp_id):
            problems.append(f"{f.filename}: filename must start with the employee ID")
            continue
        name = " ".join(p for p in parts[1:] if not p.isdigit()).strip() or emp_id
        with conn() as c:
            if not c.execute("SELECT 1 FROM employees WHERE emp_id=?", (emp_id,)).fetchone():
                c.execute("INSERT INTO employees(emp_id, name) VALUES(?,?)", (emp_id, name))
                created += 1
        a, p = enroll_photos(emp_id, [(f.filename, await f.read())])
        added += a
        problems += p
    return {"created": created, "added": added, "problems": problems}


class EmpEdit(BaseModel):
    name: str
    dept: str = ""
    active: bool = True


@app.put("/api/employees/{emp_id}")
def edit_employee(emp_id: str, e: EmpEdit):
    with conn() as c:
        c.execute("UPDATE employees SET name=?, dept=?, active=? WHERE emp_id=?", (e.name.strip(), e.dept.strip(), int(e.active), emp_id))
    GAL.load()
    return {"ok": True}


@app.delete("/api/employees/{emp_id}")
def delete_employee(emp_id: str):
    if not ID_RE.match(emp_id):
        raise HTTPException(400, "Bad ID")
    with conn() as c:
        for t in ("employees", "embeddings", "attendance"):
            c.execute(f"DELETE FROM {t} WHERE emp_id=?", (emp_id,))
    for p in (PHOTOS / emp_id).glob("*"):
        p.unlink()
    (PHOTOS / emp_id).rmdir() if (PHOTOS / emp_id).exists() else None
    GAL.load()
    return {"ok": True}


@app.get("/api/unknown")
def unknown():
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT ts, snap FROM unknown ORDER BY id DESC LIMIT 12")]


class CamTest(BaseModel):
    source: str


def _preview(frame):
    h, w = frame.shape[:2]
    if w > 480:
        frame = cv2.resize(frame, (480, int(h * 480 / w)))
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()


@app.post("/api/camera/test")
def camera_test(t: CamTest):
    """Try a camera source without saving it and return one preview frame."""
    src = t.source.strip()
    if not src or len(src) > 600:
        raise HTTPException(400, "Enter a camera source first")
    for w in list(WORKERS.values()):  # already open on a running camera: don't open it twice
        if w.src != src:
            continue
        if w.state == "connecting":
            return {"ok": False, "error": "The camera port opened but no video has arrived yet. Wait a few seconds and test again. If it stays like this, the camera password is probably wrong, or try the sub stream."}
        if w.state == "online":
            img = cv2.imdecode(np.frombuffer(w.jpg, np.uint8), cv2.IMREAD_COLOR)
            return {"ok": True, "width": img.shape[1], "height": img.shape[0], "preview": _preview(img),
                    "note": "This camera is already connected and working."}
    g = Grabber(src)
    g.start()
    t0 = time.time()
    while g.opened is None and time.time() - t0 < 20:
        time.sleep(0.1)
    if not g.opened:
        g.stop = True
        hint = ("Webcam not found. Try another number, or close other apps that are using it."
                if src.isdigit() else
                "Could not connect. Check the IP address, port, username and password, and that this PC is on the same network as the camera.")
        return {"ok": False, "error": hint}
    while g.frame is None and time.time() - t0 < 30:
        time.sleep(0.1)
    frame = g.frame
    g.stop = True
    if frame is None:
        return {"ok": False, "error": "The camera connected but sent no video. Try the sub-stream or another stream path."}
    return {"ok": True, "width": frame.shape[1], "height": frame.shape[0], "preview": _preview(frame)}


class CamIn(BaseModel):
    name: str
    source: str
    enabled: bool = True


MAX_CAMERAS = 8


def _clean_cam(c: CamIn, skip_id=None):
    name, src = c.name.strip(), c.source.strip()
    if not 1 <= len(name) <= 60:
        raise HTTPException(400, "Give the camera a name (up to 60 characters)")
    if not 1 <= len(src) <= 600:
        raise HTTPException(400, "Enter the camera details first")
    with conn() as cx:
        for r in cx.execute("SELECT id, name, source FROM cameras"):
            if r["id"] != skip_id and r["source"].strip() == src:
                raise HTTPException(400, f"\"{r['name']}\" already uses this address. Opening the same camera twice can make it refuse the connection.")
    return name, src


@app.get("/api/cameras")
def list_cameras():
    with conn() as c:
        rows = c.execute("SELECT id, name, source, enabled FROM cameras ORDER BY id").fetchall()
    return [{"id": r["id"], "name": r["name"], "source": r["source"], "enabled": bool(r["enabled"]),
             "state": WORKERS[r["id"]].state if r["id"] in WORKERS else "disabled"} for r in rows]


@app.post("/api/cameras")
def add_camera(c: CamIn):
    name, src = _clean_cam(c)
    with conn() as cx:
        if cx.execute("SELECT COUNT(*) FROM cameras").fetchone()[0] >= MAX_CAMERAS:
            raise HTTPException(400, f"At most {MAX_CAMERAS} cameras. Remove one first.")
        cid = cx.execute("INSERT INTO cameras(name, source, enabled) VALUES(?,?,?)", (name, src, int(c.enabled))).lastrowid
    sync_workers()
    return {"ok": True, "id": cid}


@app.put("/api/cameras/{cid}")
def edit_camera(cid: int, c: CamIn):
    with conn() as cx:
        if cx.execute("SELECT 1 FROM cameras WHERE id=?", (cid,)).fetchone() is None:
            raise HTTPException(404, "Camera not found")
    name, src = _clean_cam(c, skip_id=cid)
    with conn() as cx:
        cx.execute("UPDATE cameras SET name=?, source=?, enabled=? WHERE id=?", (name, src, int(c.enabled), cid))
    sync_workers()
    return {"ok": True}


@app.delete("/api/cameras/{cid}")
def delete_camera(cid: int):
    with conn() as cx:
        cx.execute("DELETE FROM cameras WHERE id=?", (cid,))
    sync_workers()
    return {"ok": True}


@app.get("/api/settings")
def get_settings():
    return load_settings()


@app.post("/api/settings")
def set_settings(s: dict):
    rules = {"threshold": (float, 0.2, 0.95), "confirm_frames": (int, 1, 15), "min_face": (int, 20, 400), "cooldown": (int, 0, 3600),
             "grace": (int, 0, 600), "liveness_min": (float, 0.02, 0.6)}
    for k, (typ, lo, hi) in rules.items():
        if k in s:
            try:
                v = typ(float(s[k]))
            except (TypeError, ValueError):
                raise HTTPException(400, f"{k.replace('_', ' ')} must be a number")
            if not lo <= v <= hi:
                raise HTTPException(400, f"{k.replace('_', ' ')} must be between {lo} and {hi}")
    if "shift_start" in s and not re.match(r"^\s*\d{1,2}\s*[:.]\s*\d{2}", str(s["shift_start"])):
        raise HTTPException(400, "Shift start must look like 09:30")
    if "liveness" in s and str(s["liveness"]) not in ("0", "1"):
        raise HTTPException(400, "Live-person check must be 0 or 1")
    with conn() as c:
        for k, v in s.items():
            if k in DEFAULTS:
                c.execute("INSERT INTO settings(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))
    SETTINGS_VERSION["v"] += 1
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")), timeout_graceful_shutdown=3)
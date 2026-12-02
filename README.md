# FaceAttend

Camera-based face-recognition attendance. Keep app.py, index.html and requirements.txt in one folder.

## Run (Windows PowerShell, Python 3.9+)
    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    $env:ADMIN_PASSWORD = "choose-a-password"     # default is admin123
    python app.py

Open http://localhost:8000 and sign in (user: admin). The first start downloads two small
face models (about 40 MB) into a models folder, so it needs internet once.

## First use
1. Employees tab: add people with 3 to 5 clear photos each, or bulk import files named EMP001_Jane Doe.jpg.
2. Settings tab: set shift start, and the camera (0 = webcam, or an rtsp:// URL).
3. Stand in front of the camera. First sighting of the day = check-in, later sightings = check-out.

## Features
Live feed with names, auto check-in/out, late marking, weekly off days, unknown-face log,
manual edit (leave, half day, corrections), daily report with search and filter, Excel export
for any date range, bulk photo import, password-protected dashboard, tunable threshold.

## Notes
- Data lives in the data folder (attendance.db, photos, snapshots). Back it up.
- Tune the match threshold on real staff: raise it if the wrong person is marked, lower it if people are missed.
- A printed photo can fool this system. Use a guard or a depth/IR camera if that matters.
- Face data is biometric: get written consent and follow the DPDP Act.

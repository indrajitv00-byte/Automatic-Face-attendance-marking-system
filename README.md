# FaceAttend

Automatic attendance using face recognition. People are checked in and out as they
walk past a camera, with no cards or fingerprints.

## Features
- Works with several cameras at once: IP cameras over RTSP (Tapo, Hikvision, Dahua) and USB webcams
- Live view of all cameras, with click-to-enlarge
- Automatic check-in and check-out, late marking and weekly off days
- Live-person check to reduce photo spoofing
- Unknown-face log, manual edits (leave, half day, corrections)
- Daily reports with search and filters, plus Excel export
- Password-protected admin dashboard

## Tech stack
Python, FastAPI, OpenCV (YuNet face detection, SFace recognition), SQLite

## Privacy
Face data is biometric. Get written consent from staff and follow the DPDP Act.
The `data/` folder (database, photos, snapshots, camera passwords) is never
committed to the repository.
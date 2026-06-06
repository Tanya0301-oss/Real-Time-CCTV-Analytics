# SENTINEL: CAM - ENTERPRISE ARCHITECTURE MANIFESTO
**Read this entirely before making any code changes.**

## 1. THE CURRENT STATE OF THE UNIVERSE
We are building a real-time CCTV surveillance system. We have completely abandoned the original Streamlit/Haar-Cascade prototype. We have migrated to a fully asynchronous Django backend. 

## 2. THE TECH STACK
* **Backend:** Django (Python).
* **Computer Vision:** OpenCV (Reading `.tif` frames from the UCSD dataset to simulate CCTV).
* **AI Brain:** YOLOv8 (`yolov8n.pt`). *Note: We built a custom PyTorch CNN from scratch, but archived it in favor of YOLO for the final production pipeline.*
* **Database:** SQLite (Django ORM for Security Events).
* **Alerts:** Python `threading` running synchronous Django `send_mail` functions.

## 3. IMMUTABLE LAWS (DO NOT BREAK THESE)
1. **NO STREAMLIT.** Do not import it, do not suggest it. We use Django HTML/Tailwind templates.
2. **DO NOT TOUCH THE SMTP THREAD.** The email alerts in `views.py` run on a background thread (`threading.Thread`). Do not make them synchronous, or the video feed will freeze.
3. **DO NOT FLIP GRAVITY.** The `cv2.flip(frame, -1)` code has been removed. Do not add it back. 
4. **YOLO ONLY.** Use `ultralytics` YOLO for inference. Do not use Haar Cascades.

## 4. OUR IMMEDIATE NEXT TASKS
1. Integrate the `yolov8n.pt` inference loop into `monitor/views.py`.
2. Polish the Tailwind CSS on `dashboard.html` and `upload.html` to look like a high-end, dark-mode cybersecurity terminal.
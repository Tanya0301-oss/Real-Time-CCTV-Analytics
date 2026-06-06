import cv2
import time
import os
import threading
import base64
import json
import numpy as np
from datetime import datetime
from django.conf import settings
from django.core.mail import send_mail
from django.http import StreamingHttpResponse, JsonResponse
from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from django.views.decorators.http import require_GET
from django.views.decorators.csrf import csrf_exempt
from .models import SecurityEvent
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ══════════════════════════════════════════════════════════════════════
# TEAM CONFIG
# ══════════════════════════════════════════════════════════════════════
TEAM_CONFIG = {
    'team_id':   'DAA-IV-T140',
    'team_name': 'Sentinels',
    'members':   ['Joshua Sarkar', 'Tanya Maheshwari', 'Siya Chandra', 'Divyam Dabral'],  # §10 spelling fix
    'node':      'SRV-ALPHA-1',
}

# ══════════════════════════════════════════════════════════════════════
# YOLO MODEL ROUTER
# ══════════════════════════════════════════════════════════════════════
TASK_MODEL_MAP = {
    'detection':    'yolov8n',
    'segmentation': 'yolov8n-seg',
    'kinematics':   'yolov8n',   # uses detection base + optical flow overlay
    'pose':         'yolov8n-pose',
}
MODELS = {}

def get_yolo_model(task_type='detection'):
    model_name = TASK_MODEL_MAP.get(task_type, 'yolov8n')
    if model_name not in MODELS:
        print(f'>>> LOADING MODEL: {model_name}')
        model_path = os.path.join(BASE_DIR, 'ai_engine', f'{model_name}.pt')
        MODELS[model_name] = YOLO(model_path)
    return MODELS[model_name]

# ══════════════════════════════════════════════════════════════════════
# COCO CLASS MAP
# ══════════════════════════════════════════════════════════════════════
CLASSMAP = {
    'person': 0, 'human': 0, 'intruder': 0,
    'bicycle': 1, 'bike': 1,
    'car': 2, 'vehicle': 2, 'automobile': 2,
    'motorcycle': 3, 'motorbike': 3,
    'airplane': 4, 'plane': 4,
    'bus': 5, 'train': 6, 'truck': 7, 'boat': 8,
    'traffic light': 9, 'fire hydrant': 10, 'stop sign': 11,
    'parking meter': 12, 'bench': 13,
    'bird': 14, 'cat': 15, 'dog': 16, 'horse': 17,
    'sheep': 18, 'cow': 19, 'elephant': 20, 'bear': 21,
    'zebra': 22, 'giraffe': 23,
    'backpack': 24, 'bag': 24, 'umbrella': 25, 'handbag': 26,
    'tie': 27, 'suitcase': 28, 'luggage': 28,
    'frisbee': 29, 'skis': 30, 'snowboard': 31, 'sports ball': 32,
    'kite': 33, 'baseball bat': 34, 'baseball glove': 35,
    'skateboard': 36, 'surfboard': 37, 'tennis racket': 38,
    'bottle': 39, 'wine glass': 40, 'cup': 41, 'fork': 42,
    'knife': 43, 'spoon': 44, 'bowl': 45, 'banana': 46,
    'apple': 47, 'sandwich': 48, 'orange': 49, 'broccoli': 50,
    'carrot': 51, 'hot dog': 52, 'pizza': 53, 'donut': 54, 'cake': 55,
    'chair': 56, 'couch': 57, 'sofa': 57, 'potted plant': 58,
    'bed': 59, 'dining table': 60, 'table': 60, 'toilet': 61,
    'tv': 62, 'television': 62, 'laptop': 63, 'computer': 63,
    'mouse': 64, 'remote': 65, 'keyboard': 66,
    'cell phone': 67, 'phone': 67, 'mobile': 67,
    'microwave': 68, 'oven': 69, 'toaster': 70, 'sink': 71,
    'refrigerator': 72, 'fridge': 72, 'book': 73, 'clock': 74,
    'vase': 75, 'scissors': 76, 'teddy bear': 77,
    'hair drier': 78, 'toothbrush': 79,
}

# BGR colors per COCO class
CLASS_COLORS = {
    0:  (20,  20,  220),  # person — crimson
    1:  (0,   165, 255),  # bicycle — orange
    2:  (0,   140, 255),  # car — deep orange
    3:  (0,   100, 220),  # motorcycle
    5:  (0,   120, 220),  # bus
    7:  (0,   80,  200),  # truck
    14: (0,   200, 100),  # bird — green
    15: (0,   220, 100),  # cat — green
    16: (0,   200, 80),   # dog — green
    56: (0,   200, 255),  # chair — gold/amber
    63: (255, 100, 0),    # laptop
}
DEFAULT_COLOR = (60, 20, 180)

def get_class_color(cls_id):
    return CLASS_COLORS.get(int(cls_id), DEFAULT_COLOR)

def get_frame_quadrant(cx, cy, w, h):
    col = 'Left' if cx < w / 3 else ('Center' if cx < 2 * w / 3 else 'Right')
    row = 'Top'  if cy < h / 3 else ('Mid'    if cy < 2 * h / 3 else 'Bottom')
    return f'{row}-{col}'

def get_severity(conf):
    if conf >= 0.85: return 'CRITICAL'
    if conf >= 0.70: return 'HIGH'
    if conf >= 0.55: return 'MEDIUM'
    return 'LOW'

def classify_event_type(class_name):
    """Classify detected class into broad category for log color-coding."""
    vehicles = {'car','truck','bus','motorcycle','bicycle','airplane','boat','train'}
    animals  = {'dog','cat','bird','horse','cow','sheep','elephant','bear','zebra','giraffe'}
    if class_name in vehicles: return 'vehicle'
    if class_name in animals:  return 'animal'
    if class_name == 'person': return 'person'
    return 'object'

# ══════════════════════════════════════════════════════════════════════
# CUSTOM BOX DRAWING — §8: more visible boxes
# ══════════════════════════════════════════════════════════════════════
def draw_custom_boxes(frame, results, min_area_pct=0.02):
    h, w = frame.shape[:2]
    min_area = h * w * min_area_pct
    detections = []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return frame, detections

    for box in boxes:
        conf   = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = results[0].names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if (x2 - x1) * (y2 - y1) < min_area:
            continue

        color = get_class_color(cls_id)
        # §8: increased arm length 18-28, lw=4
        cs = max(18, min(28, (x2 - x1) // 5, (y2 - y1) // 5))
        lw = 4

        # §8: thin full rectangle BEHIND corner brackets (semi-transparent)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        # Corner L-brackets (drawn on top of the thin rect)
        for px, py, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (px, py), (px + dx*cs, py),      color, lw)
            cv2.line(frame, (px, py), (px,         py+dy*cs), color, lw)

        # §8: label — "PERSON  87%" with two spaces, fs=0.65, ft=2
        label = f'{cls_name.upper()}  {int(conf*100)}%'
        fs, ft = 0.65, 2
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        ly = max(y1 - 6, th + 6)
        cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 8, ly + bl), (10,10,10), -1)
        cv2.putText(frame, label, (x1+4, ly-2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), ft)

        cx, cy = (x1+x2)//2, (y1+y2)//2
        detections.append({
            'class':      cls_name,
            'cls_id':     cls_id,
            'category':   classify_event_type(cls_name),
            'confidence': round(conf, 3),
            'bbox':       [x1, y1, x2, y2],
            'quadrant':   get_frame_quadrant(cx, cy, w, h),
            'severity':   get_severity(conf),
        })
    return frame, detections

def draw_segmentation_overlay(frame, results, min_area_pct=0.02):
    """Draw segmentation masks. §8: alpha=0.5 for more visibility."""
    if results[0].masks is None:
        annotated, detections = draw_custom_boxes(frame, results, min_area_pct)
        return annotated, detections, False

    h, w = frame.shape[:2]
    overlay = frame.copy()
    masks   = results[0].masks.data.cpu().numpy()
    boxes   = results[0].boxes

    for i, mask in enumerate(masks):
        cls_id = int(boxes.cls[i]) if boxes is not None and i < len(boxes) else 0
        color  = get_class_color(cls_id)
        mr     = cv2.resize(mask, (w, h))
        overlay[mr > 0.5] = color

    # §8: increased alpha from 0.4 to 0.5
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    annotated, detections = draw_custom_boxes(frame, results, min_area_pct)
    return annotated, detections, True

# ══════════════════════════════════════════════════════════════════════
# EMAIL SYSTEM
# ══════════════════════════════════════════════════════════════════════
_email_cooldowns: dict = {}  # (class_name, channel) → last_sent_timestamp

def send_async_email(subject, message, recipient):
    try:
        send_mail(subject=subject, message=message,
                  from_email=settings.EMAIL_HOST_USER,
                  recipient_list=[recipient], fail_silently=False)
        print(f'>>> EMAIL → {recipient}')
    except Exception as e:
        print(f'>>> EMAIL FAILED: {e}')

def maybe_fire_email(enable_email, class_name, alert_email,
                     source='CH-01', conf=0.0, quadrant='Unknown',
                     severity='MEDIUM', cooldown_secs=30):
    if not enable_email or not alert_email:
        return
    key = (class_name, source)
    now = time.time()
    if now - _email_cooldowns.get(key, 0) < cooldown_secs:
        print(f'>>> SMTP SUPPRESSED (cooldown): {class_name}@{source}')
        return
    _email_cooldowns[key] = now

    ts      = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    members = ', '.join(TEAM_CONFIG['members'])
    body = (
        f"SECURITY ALERT NOTIFICATION\n"
        f"{'━'*40}\n"
        f"Detection Summary\n{'─'*17}\n"
        f"Object Detected : {class_name.title()}\n"
        f"Confidence      : {int(conf*100)}%\n"
        f"Timestamp       : {ts}\n"
        f"Camera Channel  : {source}\n"
        f"Frame Zone      : {quadrant}\n"
        f"Severity        : {severity}\n\n"
        f"System Info\n{'─'*17}\n"
        f"Team ID         : {TEAM_CONFIG['team_id']}\n"
        f"Team Name       : {TEAM_CONFIG['team_name']}\n"
        f"Analysts        : {members}\n"
        f"Node            : {TEAM_CONFIG['node']}\n"
        f"Status          : Active Monitoring\n"
        f"{'━'*40}\n"
        f"This is an automated alert. Do not reply to this email."
    )
    subject = f"[ALERT] {class_name.title()} Detected — Camera {source} — {ts}"
    t = threading.Thread(target=send_async_email, args=(subject, body, alert_email))
    t.daemon = True
    t.start()

# ══════════════════════════════════════════════════════════════════════
# VIDEO STREAM GENERATOR
# ══════════════════════════════════════════════════════════════════════
def generate_video_frames(video_path, task_type, target_class_name,
                           enable_email, alert_email,
                           conf_thresh=0.55, min_area_pct=0.02):
    model       = get_yolo_model(task_type)
    target_id   = CLASSMAP.get(target_class_name.lower().strip(), 0)
    last_alerts: dict = {}
    frame_count = 0
    prev_gray   = None

    while True:  # auto-rewind
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1
            now = time.time()
            h, w = frame.shape[:2]

            # Inference
            if task_type in ('pose', 'kinematics'):
                results = model(frame, conf=conf_thresh, verbose=False)
            else:
                results = model(frame, conf=conf_thresh, classes=[target_id], verbose=False)

            # Render mode
            if task_type == 'segmentation':
                if results[0].masks is not None:
                    annotated, detections, _ = draw_segmentation_overlay(frame.copy(), results, min_area_pct)
                else:
                    annotated, detections = draw_custom_boxes(frame.copy(), results, min_area_pct)
                    cv2.putText(annotated, 'SEG MODEL NOT LOADED — DETECTION FALLBACK',
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,200,255), 1)
            elif task_type == 'kinematics':
                annotated, detections = draw_custom_boxes(frame.copy(), results, min_area_pct)
                # §8: optical flow — gold arrows, thickness=2, threshold=1.5
                if frame_count % 3 == 0 and prev_gray is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                                        0.5, 3, 15, 3, 5, 1.2, 0)
                    step = 16
                    for fy in range(0, h, step):
                        for fx in range(0, w, step):
                            vx, vy = flow[fy, fx]
                            if np.hypot(vx, vy) > 1.5:   # §8: lowered from 2.0 to 1.5
                                cv2.arrowedLine(annotated, (fx, fy),
                                                (int(fx+vx*3), int(fy+vy*3)),
                                                (0, 220, 255), 2, tipLength=0.35)  # §8: gold (255,220,0) in BGR=(0,220,255), thickness=2
                if frame_count % 3 == 1:
                    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                elif frame_count % 3 == 0:
                    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                annotated, detections = draw_custom_boxes(frame.copy(), results, min_area_pct)

            # Status banner
            alert = len(detections) > 0
            status_txt   = f'ALERT: {target_class_name.upper()} DETECTED' if alert else 'MONITORING ACTIVE'
            status_color = (20,20,220) if alert else (0,200,80)
            cv2.putText(annotated, status_txt, (20, h-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
            cv2.putText(annotated, f'MODE: {task_type.upper()}', (w-180, h-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

            # §4: clean log descriptions — no "task=", no "temporal feed", no "ANOMALY:"
            if alert and now - last_alerts.get(target_class_name, 0) > 60:
                best = max(detections, key=lambda d: d['confidence'])
                SecurityEvent.objects.create(
                    event_type='Intrusion',
                    description=(
                        f"{target_class_name.title()} detected | "
                        f"Conf: {int(best['confidence']*100)}% | "
                        f"Zone: {best['quadrant']} | CH-01"
                    )
                )
                maybe_fire_email(enable_email, target_class_name, alert_email,
                                 source='CH-01', conf=best['confidence'],
                                 quadrant=best['quadrant'], severity=best['severity'])
                last_alerts[target_class_name] = now

            ret, buf = cv2.imencode('.jpg', annotated)
            if not ret:
                break
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'

        cap.release()
        time.sleep(0.05)

# ══════════════════════════════════════════════════════════════════════
# VIEWS
# ══════════════════════════════════════════════════════════════════════
def video_feed(request):
    vp  = request.session.get('uploaded_video_path')
    tt  = request.session.get('task_type', 'detection')
    tc  = request.session.get('anomaly_target', 'person')
    ee  = request.session.get('enable_email', False)
    ae  = request.session.get('alert_email', '')
    ct  = float(request.session.get('conf_threshold', 0.55))
    ma  = float(request.session.get('min_area_pct', 0.02))
    if not vp or not os.path.exists(vp):
        return StreamingHttpResponse(status=204)
    return StreamingHttpResponse(
        generate_video_frames(vp, tt, tc, ee, ae, ct, ma),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )


def upload_image(request):
    context = {'events': SecurityEvent.objects.order_by('-timestamp')[:50]}
    if request.method == 'POST':
        task_type    = request.POST.get('task_type', 'detection').strip().lower()
        enable_email = bool(request.POST.get('enable_email', ''))
        alert_email  = request.POST.get('alert_email', '').strip()
        conf_thresh  = float(request.POST.get('conf_threshold', 0.55))
        min_area_pct = float(request.POST.get('min_area_pct', 0.02))
        target_class_name = (
            request.POST.get('target_class_resolved', '').strip().lower()
            or request.POST.get('target_class', '').strip().lower()
            or request.POST.get('target_preset', 'person').strip().lower()
            or 'person'
        )
        target_id = CLASSMAP.get(target_class_name, 0)

        for k, v in [('anomaly_target', target_class_name), ('task_type', task_type),
                     ('enable_email', enable_email), ('alert_email', alert_email),
                     ('conf_threshold', conf_thresh), ('min_area_pct', min_area_pct)]:
            request.session[k] = v

        # ── Video branch ──
        if request.FILES.get('document'):
            vf        = request.FILES['document']
            mdir      = os.path.join(settings.BASE_DIR, 'media')
            os.makedirs(mdir, exist_ok=True)
            fs        = FileSystemStorage(location=mdir)
            fname     = fs.save(vf.name, vf)
            vpath     = os.path.join(mdir, fname)
            request.session['uploaded_video_path'] = vpath
            return redirect('dashboard')

        # ── Image branch ──
        elif request.FILES.get('image'):
            uf   = request.FILES['image']
            request.session.pop('uploaded_video_path', None)
            fb   = np.asarray(bytearray(uf.read()), dtype=np.uint8)
            frame = cv2.imdecode(fb, cv2.IMREAD_COLOR)
            if frame is None:
                context['error'] = 'Could not decode image. Please re-upload.'
                return render(request, 'monitor/dashboard.html', context)

            # Save for /api/scan/ reuse
            mdir = os.path.join(settings.BASE_DIR, 'media')
            os.makedirs(mdir, exist_ok=True)
            ipath = os.path.join(mdir, f'last_img_{int(time.time())}.jpg')
            cv2.imwrite(ipath, frame)
            request.session['last_image_path'] = ipath

            model   = get_yolo_model(task_type)
            if task_type == 'pose':
                results = model(frame, conf=conf_thresh, verbose=False)
            elif task_type == 'segmentation':
                results = model(frame, conf=conf_thresh, verbose=False)
            else:
                results = model(frame, conf=conf_thresh, classes=[target_id], verbose=False)

            if task_type == 'segmentation':
                annotated, detections, masks_ok = draw_segmentation_overlay(frame.copy(), results, min_area_pct)
                if not masks_ok:
                    context['seg_toast'] = 'Segmentation requires yolov8n-seg.pt — showing detection fallback.'
            else:
                annotated, detections = draw_custom_boxes(frame.copy(), results, min_area_pct)

            if detections:
                best = max(detections, key=lambda d: d['confidence'])
                # §4: clean description format
                SecurityEvent.objects.create(
                    event_type='Intrusion',
                    description=(
                        f"{target_class_name.title()} detected | "
                        f"Conf: {int(best['confidence']*100)}% | "
                        f"Zone: {best['quadrant']} | Static-Image"
                    )
                )
                maybe_fire_email(enable_email, target_class_name, alert_email,
                                 source='Static-Image', conf=best['confidence'],
                                 quadrant=best['quadrant'], severity=best['severity'])
            else:
                SecurityEvent.objects.create(
                    event_type='Detection',
                    description=f'{target_class_name.title()} scan complete — no targets found.'
                )

            s_txt   = f'ALERT: {len(detections)} detection(s)' if detections else 'NO TARGETS DETECTED'
            s_color = (20,20,220) if detections else (0,200,80)
            cv2.putText(annotated, f'ANALYSIS: {s_txt}', (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, s_color, 2)

            ret, buf = cv2.imencode('.jpg', annotated)
            if ret:
                context['annotated_image'] = base64.b64encode(buf).decode()

        context['events'] = SecurityEvent.objects.order_by('-timestamp')[:50]
    return render(request, 'monitor/dashboard.html', context)


def upload_video(request):
    if request.method == 'POST' and (request.FILES.get('video') or request.FILES.get('document')):
        vf   = request.FILES.get('video') or request.FILES.get('document')
        tt   = request.POST.get('task_type', 'detection').strip().lower()
        ee   = bool(request.POST.get('enable_email', ''))
        ae   = request.POST.get('alert_email', '').strip()
        ct   = float(request.POST.get('conf_threshold', 0.55))
        ma   = float(request.POST.get('min_area_pct', 0.02))
        tc   = (request.POST.get('target_class_resolved', '').strip().lower()
                or request.POST.get('target_class', '').strip().lower()
                or 'person')
        mdir = os.path.join(settings.BASE_DIR, 'media')
        os.makedirs(mdir, exist_ok=True)
        fs   = FileSystemStorage(location=mdir)
        fp   = os.path.join(mdir, fs.save(vf.name, vf))
        for k, v in [('uploaded_video_path', fp), ('task_type', tt),
                     ('anomaly_target', tc), ('enable_email', ee),
                     ('alert_email', ae), ('conf_threshold', ct), ('min_area_pct', ma)]:
            request.session[k] = v
    return redirect('dashboard')


@require_GET
def events_json(request):
    since = int(request.GET.get('since', 0))
    qs    = SecurityEvent.objects.filter(id__gt=since).order_by('-timestamp')[:50]
    return JsonResponse({'events': [
        {'id': e.id, 'timestamp': e.timestamp.strftime('%H:%M:%S'),
         'event_type': e.event_type, 'description': e.description}
        for e in qs
    ]})


@csrf_exempt
def api_scan(request):
    if request.method not in ('GET', 'POST'):
        return JsonResponse({'success': False, 'error': 'Method not allowed'}, status=405)

    vp  = request.session.get('uploaded_video_path')
    ip  = request.session.get('last_image_path')
    tt  = request.session.get('task_type', 'detection')
    tc  = request.session.get('anomaly_target', 'person')
    ct  = float(request.session.get('conf_threshold', 0.55))
    ma  = float(request.session.get('min_area_pct', 0.02))
    tid = CLASSMAP.get(tc, 0)

    frame = None
    if vp and os.path.exists(vp):
        cap   = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total // 2, total - 1))
        ok, frame = cap.read()
        cap.release()
    elif ip and os.path.exists(ip):
        frame = cv2.imread(ip)

    if frame is None:
        return JsonResponse({'success': False,
                             'error': 'No media loaded. Upload an image or video first.'})

    model = get_yolo_model(tt)
    results = (model(frame, conf=ct, verbose=False)
               if tt in ('pose', 'kinematics')
               else model(frame, conf=ct, classes=[tid], verbose=False))

    annotated, detections = draw_custom_boxes(frame.copy(), results, ma)
    s_txt   = f'{len(detections)} detection event(s)' if detections else 'No targets detected'
    s_color = (20,20,220) if detections else (0,200,80)
    cv2.putText(annotated, f'SCAN: {s_txt}', (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, s_color, 2)

    ret, buf = cv2.imencode('.jpg', annotated)
    frame_b64 = base64.b64encode(buf).decode() if ret else ''

    class_counts: dict = {}
    for d in detections:
        class_counts[d['class']] = class_counts.get(d['class'], 0) + 1
    parts   = [f"{c.title()} ×{n}" for c, n in class_counts.items()]
    summary = f"{len(detections)} object(s): {', '.join(parts)}" if parts else 'No targets detected.'
    ts      = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    if detections:
        best = max(detections, key=lambda d: d['confidence'])
        # §4: clean description format
        SecurityEvent.objects.create(
            event_type='Detection',
            description=(
                f"{tc.title()} detected | "
                f"Conf: {int(best['confidence']*100)}% | "
                f"Zone: {best['quadrant']} | CH-01"
            )
        )

    return JsonResponse({
        'success':      True,
        'frame_b64':    frame_b64,
        'detections':   detections,
        'class_counts': class_counts,
        'summary':      summary,
        'timestamp':    ts,
        'mode':         tt,
    })


@csrf_exempt
def api_set_mode(request):
    if request.method == 'POST':
        try:
            mode = json.loads(request.body).get('mode', 'detection')
            if mode in TASK_MODEL_MAP:
                request.session['task_type'] = mode
                return JsonResponse({'success': True, 'mode': mode})
        except Exception:
            pass
    return JsonResponse({'success': False})


@csrf_exempt
def api_config(request):
    """§3: Save alert configuration to session."""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            alert_email  = data.get('alert_email', '').strip()
            enable_email = bool(data.get('enable_email', False))
            request.session['alert_email']  = alert_email
            request.session['enable_email'] = enable_email
            return JsonResponse({'success': True,
                                 'alert_email': alert_email,
                                 'enable_email': enable_email})
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)}, status=400)
    return JsonResponse({'success': False, 'error': 'POST required'}, status=405)


def dashboard(request):
    return render(request, 'monitor/dashboard.html',
                  {'events': SecurityEvent.objects.order_by('-timestamp')[:50]})
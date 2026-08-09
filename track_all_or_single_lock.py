"""
Full system:
    1. Starts by tracking EVERY person in the video (BoT-SORT + native ReID,
       boxes + IDs drawn for all of them, live).
    2. Click on any person, at any point during playback -> every other
       box disappears and only that person is tracked from then on.
    3. If the target is lost long-term (BoT-SORT's own track buffer expires
       and it would normally get a fresh ID on reappearance - e.g. they
       leave frame for a while and come back), a separate appearance
       gallery re-identifies them and re-locks the new ID automatically.

Two re-ID layers, doing two different jobs:
    - BoT-SORT's built-in ReID (with_reid: True) handles short occlusions/
      crossovers as part of normal frame-to-frame tracking - no code of
      ours involved, just the tracker config.
    - Our own appearance gallery (ResNet18 embeddings, several samples
      collected while the target is confirmed) is the long-term memory:
      it keeps working even after BoT-SORT has fully dropped the track
      and reassigned IDs. This is what native BoT-SORT reid does NOT do
      on its own (it doesn't remember a target after purging it).

Controls while running:
    click   - lock onto the person under the cursor
    r       - release the lock, go back to tracking everyone
    q       - quit

Setup:
    pip install ultralytics opencv-python torch torchvision

Usage:
    Set VIDEO_FOLDER below, then:
    python live_person_tracker_click_and_follow.py
"""

import glob
import os
import time

import cv2
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import yaml
import ultralytics
from ultralytics import YOLO

VIDEO_FOLDER = "/Users/tanuj/Desktop/Person Tracker/video"   # <-- hardcode this
MODEL = "yolov8n.pt"
CONF = 0.4
IMGSZ = 640

REID_THRESHOLD = 0.55        # cosine similarity cutoff for gallery reacquire; tune per video
GALLERY_MAX = 15             # max embeddings kept per target
GALLERY_SAMPLE_INTERVAL = 10 # frames between gallery updates while confirmed-tracking

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------
# BoT-SORT + ReID tracker config (short-term ID stability).
# Loaded from Ultralytics' own default so the schema stays correct
# across versions - we just flip two fields.
# ---------------------------------------------------------------
default_tracker_path = os.path.join(
    os.path.dirname(ultralytics.__file__), "cfg", "trackers", "botsort.yaml"
)
with open(default_tracker_path) as f:
    tracker_cfg = yaml.safe_load(f)
tracker_cfg["with_reid"] = True
tracker_cfg["model"] = "auto"
TRACKER_CFG_PATH = "botsort_reid.yaml"
with open(TRACKER_CFG_PATH, "w") as f:
    yaml.safe_dump(tracker_cfg, f)

# ---------------------------------------------------------------
# Appearance gallery embedder (long-term re-ID memory layer).
# General-purpose ImageNet features - good enough to tell apart
# people who don't look near-identical; swap for a dedicated
# person-reid model (e.g. torchreid OSNet) if you need finer
# discrimination.
# ---------------------------------------------------------------
gallery_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
gallery_model.fc = torch.nn.Identity()
gallery_model.eval().to(device)

gallery_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def safe_crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def get_embedding(crop_bgr):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = gallery_transform(crop_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = gallery_model(tensor)
    return F.normalize(feat, dim=1).squeeze(0).cpu()


def cosine_sim(a, b):
    return torch.dot(a, b).item()


def gallery_best_match(gallery, embedding):
    return max(cosine_sim(embedding, g) for g in gallery)


# --- find the single video in the folder ---
video_files = glob.glob(os.path.join(VIDEO_FOLDER, "*.*"))
video_files = [f for f in video_files if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
if len(video_files) != 1:
    raise RuntimeError(f"Expected exactly 1 video in {VIDEO_FOLDER}, found {len(video_files)}: {video_files}")
VIDEO_PATH = video_files[0]
print(f"[init] tracking: {VIDEO_PATH}")

t0 = time.time()
model = YOLO(MODEL)
print(f"[init] model loaded in {time.time() - t0:.2f}s")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

WINDOW = "Person Tracking - click to lock, r to release, q to quit"
cv2.namedWindow(WINDOW)

click_state = {"x": None, "y": None, "clicked": False}

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        click_state["x"], click_state["y"] = x, y
        click_state["clicked"] = True

cv2.setMouseCallback(WINDOW, on_click)

selected = False
target_id = None
gallery = []
frame_count = 0
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    results = model.track(
        frame, persist=True, classes=[0], conf=CONF, imgsz=IMGSZ,
        tracker=TRACKER_CFG_PATH, verbose=False,
    )
    boxes = results[0].boxes
    frame_ids = boxes.id.int().tolist() if boxes.id is not None else []
    frame_xyxy = boxes.xyxy.cpu().numpy().tolist() if boxes.id is not None else []

    if not selected:
        # ---- track-everyone mode ----
        for tid, (x1, y1, x2, y2) in zip(frame_ids, frame_xyxy):
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
            cv2.putText(frame, f"ID {tid}", (p1[0], max(p1[1] - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "Click a person to lock onto them", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        if click_state["clicked"]:
            cx, cy = click_state["x"], click_state["y"]
            click_state["clicked"] = False
            hit = None
            for tid, (x1, y1, x2, y2) in zip(frame_ids, frame_xyxy):
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    hit = (tid, (x1, y1, x2, y2))
                    break
            if hit is not None:
                target_id, box = hit
                crop = safe_crop(frame, *box)
                gallery = [get_embedding(crop)] if crop is not None else []
                selected = True
                print(f"[select] locked onto ID {target_id}")
            else:
                print("[select] click missed every box, try again")

    else:
        # ---- single-target mode ----
        match_box = None

        if target_id in frame_ids:
            idx = frame_ids.index(target_id)
            match_box = frame_xyxy[idx]
            if frame_count % GALLERY_SAMPLE_INTERVAL == 0:
                crop = safe_crop(frame, *match_box)
                if crop is not None:
                    gallery.append(get_embedding(crop))
                    if len(gallery) > GALLERY_MAX:
                        gallery.pop(0)

        elif gallery and frame_ids:
            # BoT-SORT lost/dropped the track - fall back to gallery reacquire
            best_sim, best_id, best_box = -1.0, None, None
            for tid, box in zip(frame_ids, frame_xyxy):
                crop = safe_crop(frame, *box)
                if crop is None:
                    continue
                sim = gallery_best_match(gallery, get_embedding(crop))
                if sim > best_sim:
                    best_sim, best_id, best_box = sim, tid, box

            if best_sim >= REID_THRESHOLD:
                print(f"[reid] target lost, reacquired as ID {best_id} (sim={best_sim:.2f})")
                target_id = best_id
                match_box = best_box
                gallery.append(get_embedding(safe_crop(frame, *best_box)))
                if len(gallery) > GALLERY_MAX:
                    gallery.pop(0)

        if match_box is not None:
            x1, y1, x2, y2 = match_box
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
            cv2.putText(frame, f"ID {target_id}", (p1[0], max(p1[1] - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "target lost - searching...", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "Press r to release lock", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

    now = time.time()
    fps = 1 / max(now - prev_time, 1e-6)
    prev_time = now
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        selected = False
        target_id = None
        gallery = []
        print("[select] lock released, tracking everyone again")

cap.release()
cv2.destroyAllWindows()
"""
Real-time multi-person tracking: YOLOv8n (detector) + ByteTrack (tracker),
with an optional hybrid mode that decouples detection frequency from
display framerate using lightweight OpenCV correlation trackers.

Setup:
    pip install ultralytics opencv-contrib-python

Usage:
    python live_person_tracker_full.py --source 0                     # webcam
    python live_person_tracker_full.py --source path/to/video.mp4      # file
    python live_person_tracker_full.py --source vid.mp4 --detect-every 5   # hybrid mode

Notes on latency:
    - "Initial processing" (2-3s) = model weight load + first CUDA kernel
      compile. This happens once, at startup, before the loop.
    - Steady-state per-frame cost with --detect-every 1 (default) is
      whatever YOLOv8n inference takes: ~5-10ms on a modern GPU (100+ FPS),
      ~60-100ms on CPU at imgsz=640 (drop to imgsz=320 for ~20-30ms).
    - ByteTrack's own overhead is negligible (<1ms) - it's just a Kalman
      filter + IOU/embedding matching per frame, not another neural net.
    - --detect-every N > 1 skips the detector on N-1 out of every N frames
      and interpolates positions with per-box correlation trackers
      (KCF: ~2-3ms/box, fast but drifts on fast motion; CSRT: more
      accurate, ~15-20ms/box). Use this only if the detector itself is
      your bottleneck (e.g. CPU-only deployment).
"""

import argparse
import time

import cv2
from ultralytics import YOLO


def build_lightweight_tracker(kind: str = "KCF"):
    if kind.upper() == "CSRT":
        return cv2.legacy.TrackerCSRT_create()
    return cv2.legacy.TrackerKCF_create()


def main(args):
    t0 = time.time()
    model = YOLO(args.model)
    print(f"[init] model loaded in {time.time() - t0:.2f}s")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    multi_tracker = cv2.legacy.MultiTracker_create()
    current_ids = []
    frame_idx = 0
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        run_detection = (frame_idx % args.detect_every == 0)

        if run_detection:
            results = model.track(
                frame,
                persist=True,
                classes=[0],          # COCO class 0 = person
                conf=args.conf,
                imgsz=args.imgsz,
                tracker="bytetrack.yaml",
                verbose=False,
            )
            boxes = results[0].boxes
            has_ids = boxes.id is not None

            ids = boxes.id.int().tolist() if has_ids else []
            xyxy = boxes.xyxy.cpu().numpy().tolist() if has_ids else []

            # re-seed the lightweight tracker bank from fresh detections
            multi_tracker = cv2.legacy.MultiTracker_create()
            for (x1, y1, x2, y2) in xyxy:
                bbox = (x1, y1, x2 - x1, y2 - y1)
                multi_tracker.add(build_lightweight_tracker(args.lite_tracker), frame, bbox)

            current_ids = ids
            draw_boxes = list(zip(ids, xyxy))
        else:
            ok, tracked = multi_tracker.update(frame)
            draw_boxes = []
            for i, box in enumerate(tracked):
                x, y, w, h = box
                track_id = current_ids[i] if i < len(current_ids) else -1
                draw_boxes.append((track_id, (x, y, x + w, y + h)))

        for track_id, (x1, y1, x2, y2) in draw_boxes:
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
            cv2.putText(frame, f"ID {track_id}", (p1[0], max(p1[1] - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        now = time.time()
        fps = 1 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Live Person Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0 for webcam, or path/URL to a video file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights; nano = fastest")
    parser.add_argument("--conf", type=float, default=0.4, help="detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="inference resolution; lower = faster")
    parser.add_argument("--detect-every", type=int, default=1,
                         help="run YOLO every N frames; 1 = every frame (recommended if you have a GPU)")
    parser.add_argument("--lite-tracker", default="KCF", choices=["KCF", "CSRT"],
                         help="interpolation tracker used on skipped frames when --detect-every > 1")
    args = parser.parse_args()
    main(args)
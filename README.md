# Person Tracker

Real-time multi-person tracking using YOLOv8n for detection and ByteTrack for tracking. The script works with a webcam or a video file and draws bounding boxes with persistent track IDs.

## Features

- Detect and track people from a live camera or video source
- Use ByteTrack for stable tracking across frames
- Optional lightweight frame-to-frame interpolation for lower detection frequency
- Display FPS and track IDs in the video window

## Requirements

This project uses Python 3.9+ and the following packages:

- ultralytics
- opencv-contrib-python

Install them with:

```bash
pip install -r requirements.txt
```

## Usage

Run the tracker with a webcam:

```bash
python main.py --source 0
```

Run it on a video file:

```bash
python main.py --source video/your-video.mp4
```

You can also reduce detector frequency for faster performance on weaker hardware:

```bash
python main.py --source video/your-video.mp4 --detect-every 5
```

Press `q` in the video window to quit.

## Notes

- The first run may download the YOLO weight file if it is not already present.
- Large model files and media assets are intentionally ignored by Git so the repository stays lightweight.

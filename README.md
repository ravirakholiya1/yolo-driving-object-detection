# Object Detection on KITTI Driving Data with YOLO (PyTorch)

Runs a pretrained **YOLO11n** model (Ultralytics, PyTorch) on real camera frames from the **KITTI** autonomous driving dataset (drive 2011_09_26_0001, Karlsruhe) and logs every detection of road users.

## What it does
- Filters road-relevant COCO classes: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign
- Saves images with bounding boxes to `results/images/`
- Writes every detection (class, confidence, box) to `results/detections.csv`
- Writes a summary with inference time to `results/summary.txt`
- Uses the Apple GPU (MPS) when available

## Results (22 frames)
| Metric | Value |
|---|---|
| Device | Apple M-series GPU (mps) |
| Avg. inference time | 4.6 ms per image |
| Detections | car 55, person 6, truck 1 |

![Example](results/images/0000000015.png)

## Observations / limitations
- The tram in the scene is not detected because the class "train" is not in the filtered class list
- Distant cars get lower confidence (~0.5) than close cars (~0.85), and small objects are harder to detect
- Pretrained COCO model only, no fine-tuning on KITTI labels and no quantitative evaluation (mAP) yet

## Next steps
- Evaluate against KITTI ground-truth labels (precision/recall, mAP)
- Fine-tune on KITTI or nuScenes
- Add object tracking across frames (e.g. Kalman filter / ByteTrack)

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download KITTI raw drive 2011_09_26_0001 (image_02) into data/kitti_0001/
python detect.py
```

**Data:** KITTI dataset (Geiger et al., 2013), licensed CC BY-NC-SA 3.0 – used here for non-commercial learning purposes.
**Tools:** Python, PyTorch, Ultralytics YOLO, OpenCV

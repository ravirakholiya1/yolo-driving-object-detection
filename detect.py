"""Runs a pretrained YOLO model (PyTorch) on KITTI driving images and logs all detections."""
import csv
import glob
import os
from collections import Counter

import torch
from ultralytics import YOLO

IMG_DIR = "data/kitti_0001"
# COCO class ids: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign
ROAD_CLASSES = [0, 1, 2, 3, 5, 7, 9, 11]
CONF = 0.40


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"  # Apple GPU if available
    model = YOLO("yolo11n.pt")  # pretrained on COCO, downloads automatically
    os.makedirs("results/images", exist_ok=True)

    paths = sorted(glob.glob(f"{IMG_DIR}/*.png"))[::5]  # every 5th frame
    totals, times = Counter(), []

    with open("results/detections.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2"])
        for path in paths:
            r = model.predict(path, conf=CONF, classes=ROAD_CLASSES, device=device, verbose=False)[0]
            times.append(r.speed["inference"])
            name = os.path.basename(path)
            for box in r.boxes:
                cls = model.names[int(box.cls)]
                x1, y1, x2, y2 = (round(v) for v in box.xyxy[0].tolist())
                writer.writerow([name, cls, f"{float(box.conf):.2f}", x1, y1, x2, y2])
                totals[cls] += 1
            r.save(filename=f"results/images/{name}")

    lines = [
        f"Device: {device}",
        f"Images processed: {len(paths)}",
        f"Average inference time: {sum(times) / len(times):.1f} ms per image",
        "Detections per class:",
    ] + [f"  {cls:14s} {n}" for cls, n in totals.most_common()]
    summary = "\n".join(lines)
    print(summary)
    with open("results/summary.txt", "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
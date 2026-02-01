"""
Hard-negative mining script:
- Runs the current model across dataset images
- Finds detections of target classes (default: 'knife') that are not matched to ground-truth knife boxes
- Saves crops of false positives under datasets/weapons/negatives/images and an empty label file under datasets/weapons/negatives/labels
- Outputs a manifest csv with detection info

Usage:
    python hard_negative_mining.py --conf 0.4 --iou 0.3 --classes knife --max-per-image 5
"""

import os
import argparse
import csv
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
from config import Config

DATA_ROOT = Path('datasets/weapons')
NEG_DIR = DATA_ROOT / 'negatives'


def yolo_label_to_boxes(label_path, img_w, img_h, target_class_idx=None):
    boxes = []  # each: [xmin,ymin,xmax,ymax,class_idx]
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        x_c, y_c, w, h = map(float, parts[1:5])
        xmin = (x_c - w/2.0) * img_w
        ymin = (y_c - h/2.0) * img_h
        xmax = (x_c + w/2.0) * img_w
        ymax = (y_c + h/2.0) * img_h
        boxes.append([xmin, ymin, xmax, ymax, cls])
    if target_class_idx is not None:
        boxes = [b for b in boxes if b[4] == target_class_idx]
    return boxes


def iou(boxA, boxB):
    # boxes: xmin,ymin,xmax,ymax
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0, boxA[2]-boxA[0]) * max(0, boxA[3]-boxA[1])
    boxBArea = max(0, boxB[2]-boxB[0]) * max(0, boxB[3]-boxB[1])
    union = boxAArea + boxBArea - interArea
    if union == 0:
        return 0.0
    return interArea / union


def expand_box(box, img_w, img_h, scale=1.2):
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    w = (box[2] - box[0]) * scale
    h = (box[3] - box[1]) * scale
    xmin = max(0, cx - w/2.0)
    ymin = max(0, cy - h/2.0)
    xmax = min(img_w, cx + w/2.0)
    ymax = min(img_h, cy + h/2.0)
    return [int(xmin), int(ymin), int(xmax), int(ymax)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--conf', type=float, default=0.35, help='detection confidence to consider')
    parser.add_argument('--iou', type=float, default=0.3, help='IoU threshold to consider as match')
    parser.add_argument('--classes', type=str, default='knife', help='comma-separated target class names to mine negatives for')
    parser.add_argument('--max-per-image', type=int, default=3, help='max FP crops to save per image')
    args = parser.parse_args()

    model = YOLO(Config.MODEL_PATH)
    class_names = model.names
    target_classes = [c.strip() for c in args.classes.split(',')]
    target_idxs = [k for k,v in class_names.items() if v in target_classes]
    if not target_idxs:
        print('No target classes found in model names. Available:', class_names)
        return

    NEG_DIR.mkdir(parents=True, exist_ok=True)
    (NEG_DIR / 'images').mkdir(exist_ok=True)
    (NEG_DIR / 'labels').mkdir(exist_ok=True)

    manifest_path = NEG_DIR / 'manifest.csv'
    with open(manifest_path, 'w', newline='', encoding='utf-8') as manifest_f:
        writer = csv.DictWriter(manifest_f, fieldnames=['src_image','split','pred_cls','conf','xmin','ymin','xmax','ymax','iou_with_gt'])
        writer.writeheader()

        for split in ['train', 'val', 'test']:
            img_dir = DATA_ROOT / split / 'images'
            label_dir = DATA_ROOT / split / 'labels'
            if not img_dir.exists():
                print(f'Skipping missing split {split}')
                continue
            img_paths = sorted(img_dir.glob('*'))
            print(f'Processing {len(img_paths)} images from {split}...')
            for img_p in img_paths:
                try:
                    img = cv2.imread(str(img_p))
                    if img is None:
                        continue
                    h,w = img.shape[:2]
                    results = model(str(img_p), conf=args.conf, verbose=False)
                    preds = []
                    if results and results[0].boxes:
                        for box in results[0].boxes:
                            cls_idx = int(box.cls[0])
                            conf = float(box.conf[0])
                            if cls_idx in target_idxs and conf >= args.conf:
                                xyxy = box.xyxy[0].tolist() # xmin,ymin,xmax,ymax
                                preds.append((cls_idx, conf, xyxy))

                    if not preds:
                        continue

                    # load GT knife boxes
                    label_path = label_dir / (img_p.stem + '.txt')
                    gt_knife_boxes = yolo_label_to_boxes(label_path, w, h, target_class_idx=target_idxs[0])

                    saved = 0
                    for cls_idx, conf, xyxy in preds:
                        # compute IoU with any GT knife box
                        max_iou = 0.0
                        for gt in gt_knife_boxes:
                            i = iou(xyxy, gt[:4])
                            if i > max_iou:
                                max_iou = i

                        writer.writerow({
                            'src_image': str(img_p),
                            'split': split,
                            'pred_cls': class_names[cls_idx],
                            'conf': conf,
                            'xmin': xyxy[0], 'ymin': xyxy[1], 'xmax': xyxy[2], 'ymax': xyxy[3],
                            'iou_with_gt': max_iou
                        })

                        # decide if FP: no GT knife boxes or max_iou < args.iou
                        if (not gt_knife_boxes) or (max_iou < args.iou):
                            if saved >= args.max_per_image:
                                continue
                            crop = expand_box(xyxy, w, h, scale=1.2)
                            cxmin, cymin, cxmax, cymax = crop
                            crop_img = img[cymin:cymax, cxmin:cxmax]
                            out_name = f"{img_p.stem}_fp_{saved}.jpg"
                            out_path = NEG_DIR / 'images' / out_name
                            cv2.imwrite(str(out_path), crop_img)
                            # write empty label file to indicate negative (no objects)
                            lbl_path = NEG_DIR / 'labels' / (out_name.replace('.jpg', '.txt'))
                            lbl_path.write_text('')
                            saved += 1
                except Exception as e:
                    print(f'Error processing {img_p}: {e}')
                    continue

    print('Hard-negative mining complete. Manifest at', manifest_path)
    print('Negatives saved in', (NEG_DIR / 'images'))

if __name__ == '__main__':
    main()

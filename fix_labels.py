#!/usr/bin/env python3
"""Fix YOLO label issues: clamp/normalize coords, convert polygons to bboxes, backup originals."""
import os
import glob
from PIL import Image

DATA_ROOT = "./datasets/weapons"

fixed_count = 0
removed_count = 0
backup_dir = os.path.join(DATA_ROOT, 'labels_backup')
os.makedirs(backup_dir, exist_ok=True)

print('Scanning label files...')
for split in ['train', 'valid', 'test']:
    label_dir = os.path.join(DATA_ROOT, split, 'labels')
    img_dir = os.path.join(DATA_ROOT, split, 'images')
    if not os.path.exists(label_dir):
        continue
    for lbl_path in glob.glob(os.path.join(label_dir, '*.txt')):
        rel = os.path.relpath(lbl_path)
        img_name = os.path.splitext(os.path.basename(lbl_path))[0]
        # find corresponding image
        candidates = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if os.path.splitext(f)[0] == img_name]
        if candidates:
            img_path = candidates[0]
            with Image.open(img_path) as im:
                W, H = im.size
        else:
            W, H = None, None

        # backup original
        bk_path = os.path.join(backup_dir, os.path.relpath(lbl_path).replace(os.sep, '_'))
        if not os.path.exists(bk_path):
            os.makedirs(os.path.dirname(bk_path), exist_ok=True)
            try:
                with open(lbl_path, 'r', encoding='utf-8') as f:
                    txt = f.read()
                with open(bk_path, 'w', encoding='utf-8') as f:
                    f.write(txt)
            except Exception:
                pass

        new_lines = []
        changed = False
        with open(lbl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line=line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    # invalid label, skip
                    removed_count += 1
                    changed = True
                    continue
                cls = parts[0]
                nums = parts[1:]
                try:
                    numsf = [float(x) for x in nums]
                except Exception:
                    removed_count += 1
                    changed = True
                    continue

                # if more than 4 numbers, assume polygon or extra fields
                if len(numsf) >= 4:
                    # handle polygon (odd length >4) -> convert to bbox
                    if len(numsf) > 4:
                        # polygon: list of x,y coords
                        coords = numsf
                        # if coords look like normalized (<=1.5) but polygon, we need image size to convert bbox properly
                        xs = coords[0::2]
                        ys = coords[1::2]
                        # if pixel coords (any >1.5) and W,H available, normalize
                        if (W and H) and (any(x > 1.5 for x in xs) or any(y > 1.5 for y in ys)):
                            minx = min(xs); maxx = max(xs)
                            miny = min(ys); maxy = max(ys)
                            cx = (minx + maxx) / 2.0 / W
                            cy = (miny + maxy) / 2.0 / H
                            bw = (maxx - minx) / W
                            bh = (maxy - miny) / H
                        else:
                            # assume polygon coords are normalized
                            minx = min(xs); maxx = max(xs)
                            miny = min(ys); maxy = max(ys)
                            cx = (minx + maxx) / 2.0
                            cy = (miny + maxy) / 2.0
                            bw = (maxx - minx)
                            bh = (maxy - miny)
                        x = cx; y = cy; w = bw; h = bh
                        # clamp
                        x = min(max(x, 0.0), 1.0)
                        y = min(max(y, 0.0), 1.0)
                        w = min(max(w, 1e-6), 1.0)
                        h = min(max(h, 1e-6), 1.0)
                        new_lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                        fixed_count += 1
                        changed = True
                    else:
                        # exactly 4 numbers
                        x,y,w,h = numsf[0], numsf[1], numsf[2], numsf[3]
                        # detect pixel coords (any >1.5) and image dims exist
                        if (W and H) and (x > 1.5 or y > 1.5 or w > 1.5 or h > 1.5):
                            # assume pixel coords: convert
                            x = x / W
                            y = y / H
                            w = w / W
                            h = h / H
                            fixed_count += 1
                            changed = True
                        # clamp to [0,1]
                        nx = min(max(x, 0.0), 1.0)
                        ny = min(max(y, 0.0), 1.0)
                        nw = min(max(w, 1e-6), 1.0)
                        nh = min(max(h, 1e-6), 1.0)
                        if nw <= 0 or nh <= 0:
                            removed_count += 1
                            changed = True
                            continue
                        new_lines.append(f"{cls} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")
                else:
                    removed_count += 1
                    changed = True
                    continue

        if changed:
            with open(lbl_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(new_lines) + ('\n' if new_lines else ''))

print('Fix complete')
print('Fixed labels:', fixed_count)
print('Removed labels:', removed_count)

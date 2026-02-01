"""
Apply negatives collected by `hard_negative_mining.py` into the training set.
Copies images and labels from datasets/weapons/negatives into datasets/weapons/train
and avoids filename collisions by prefixing filenames.

Usage:
    python apply_negatives.py
"""

import shutil
from pathlib import Path
import os

ROOT = Path('datasets/weapons')
NEG = ROOT / 'negatives'
TRAIN_IMAGES = ROOT / 'train' / 'images'
TRAIN_LABELS = ROOT / 'train' / 'labels'


def main():
    if not NEG.exists():
        print('No negatives folder found at', NEG)
        return

    neg_imgs = sorted((NEG / 'images').glob('*.jpg'))
    print(f'Found {len(neg_imgs)} negative images')

    copied = 0
    for p in neg_imgs:
        dst_name = f'neg_{p.name}'
        dst_img = TRAIN_IMAGES / dst_name
        dst_lbl = TRAIN_LABELS / dst_name.replace('.jpg', '.txt')
        # Copy image
        shutil.copy(p, dst_img)
        # Copy label (empty label or whatever mining emitted)
        lbl_src = NEG / 'labels' / p.name.replace('.jpg', '.txt')
        if lbl_src.exists():
            shutil.copy(lbl_src, dst_lbl)
        else:
            dst_lbl.write_text('')
        copied += 1

    print(f'Copied {copied} negatives into training set: {TRAIN_IMAGES}')

if __name__ == '__main__':
    main()

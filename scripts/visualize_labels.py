import os, random
from PIL import Image, ImageDraw, ImageFont
import yaml

base = 'datasets/weapons'
img_dir = os.path.join(base, 'train', 'images')
lbl_dir = os.path.join(base, 'train', 'labels')
out_dir = os.path.join(base, 'samples')
os.makedirs(out_dir, exist_ok=True)

# load class names
cfg = yaml.safe_load(open(os.path.join(base, 'data.yaml')))
names = cfg.get('names') or cfg.get('classes') or []

imgs = sorted(os.listdir(img_dir))
if not imgs:
    print('No train images found')
    raise SystemExit(1)

samples = random.sample(imgs, min(5, len(imgs)))
print('Saving samples to', out_dir)

for im_name in samples:
    im_path = os.path.join(img_dir, im_name)
    lbl_name = os.path.splitext(im_name)[0] + '.txt'
    lbl_path = os.path.join(lbl_dir, lbl_name)

    img = Image.open(im_path).convert('RGB')
    w, h = img.size
    draw = ImageDraw.Draw(img)

    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5: continue
                cls = int(float(parts[0]))
                x_c, y_c, bw, bh = map(float, parts[1:5])
                x1 = (x_c - bw/2) * w
                y1 = (y_c - bh/2) * h
                x2 = (x_c + bw/2) * w
                y2 = (y_c + bh/2) * h
                color = (255,0,0)
                draw.rectangle([x1,y1,x2,y2], outline=color, width=2)
                label = names[cls] if cls < len(names) else str(cls)
                draw.text((x1+3, y1+3), label, fill=color)
    else:
        draw.text((10,10),'NO LABEL', fill=(255,0,0))

    out_path = os.path.join(out_dir, im_name)
    img.save(out_path)
    print('Saved', out_path)

print('Done')

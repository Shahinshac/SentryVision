import yaml, os

p = 'datasets/weapons/data.yaml'
if not os.path.exists(p):
    print('data.yaml NOT found at', p)
    raise SystemExit(1)

print('data.yaml:')
print(yaml.safe_load(open(p)))

for s in ['train','valid','test']:
    img_dir = f'datasets/weapons/{s}/images'
    lbl_dir = f'datasets/weapons/{s}/labels'
    imgs = os.listdir(img_dir) if os.path.exists(img_dir) else []
    lbs = os.listdir(lbl_dir) if os.path.exists(lbl_dir) else []
    print(f"{s}: images={len(imgs)}, labels={len(lbs)}")

# Print a few sample filenames
print('\nSample train images (first 5):')
print(sorted(os.listdir('datasets/weapons/train/images'))[:5])
print('\nSample train labels (first 5):')
print(sorted(os.listdir('datasets/weapons/train/labels'))[:5])

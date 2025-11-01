import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A

parser = argparse.ArgumentParser()
parser.add_argument('--input-dir', required=True, help='Directory containing train.csv')
parser.add_argument('--img-dir', required=True, help='Directory containing original images')
parser.add_argument('--out-dir', required=True, help='Output directory for augmented dataset')
parser.add_argument('--n-aug', type=int, default=2, help='Number of augmented versions per image')
args = parser.parse_args()

csv_in = Path(args.input_dir) / 'train.csv'
if not csv_in.exists():
    raise SystemExit('train.csv not found in input dir')

df = pd.read_csv(csv_in)
dest_dir = Path(args.out_dir)
dest_dir.mkdir(parents=True, exist_ok=True)

transform = A.Compose([
    A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.Rotate(limit=25, p=0.5),
])

rows = []
for idx, row in df.iterrows():
    image_name = row.get('image', row.get('image_id'))
    if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_name += '.jpg'

    img_path = Path(args.img_dir) / image_name
    if not img_path.exists():
        print(f"Warning: Image {img_path} not found, skipping")
        continue

    img = Image.open(img_path).convert('RGB')
    img_np = np.array(img)

    img.save(dest_dir / image_name)
    rows.append({'image': image_name, 'label': row['label'], 'orig': image_name, 'aug': 'orig'})

    for i in range(args.n_aug):
        try:
            out = transform(image=img_np)
            aug_img = Image.fromarray(out['image'])
            out_name = f"{Path(image_name).stem}_aug{i}{Path(image_name).suffix}"
            aug_img.save(dest_dir / out_name)
            rows.append({'image': out_name, 'label': row['label'], 'orig': image_name, 'aug': f'aug_{i}'})
        except Exception as e:
            print(f"Error augmenting image {image_name}: {e}")
            continue

if rows:
    pd.DataFrame(rows).to_csv(dest_dir / 'train.csv', index=False)
    print(f'Augmented dataset saved to {args.out_dir}')
    print(f'Total images: {len(rows)}')
else:
    print('No images were processed. Check if images exist in the image directory.')
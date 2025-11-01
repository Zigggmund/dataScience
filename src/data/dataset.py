import pandas as pd
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class PlantDataset(Dataset):
    def __init__(self, csv_file, img_dir, transforms=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        self.transforms = transforms

        # Определяем колонку с изображением
        if 'image' in self.data.columns:
            self.image_col = 'image'
        elif 'image_id' in self.data.columns:
            self.image_col = 'image_id'
        else:
            raise ValueError("CSV must contain 'image' or 'image_id' column")

        # Проверяем колонку label
        if 'label' not in self.data.columns:
            raise ValueError("CSV must contain 'label' column")

        # Сопоставляем текстовые метки с числами
        self.label_map = {
            'healthy': 0,
            'multiple_diseases': 1,
            'rust': 2,
            'scab': 3
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_name = str(row[self.image_col])
        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_name += '.jpg'

        img_path = self.img_dir / image_name
        image = np.array(Image.open(img_path).convert('RGB'))

        if self.transforms:
            image = self.transforms(image=image)["image"]

        label_str = row['label']
        label = torch.tensor(self.label_map[label_str], dtype=torch.long)

        return image, label
import pandas as pd

csv_path = "data/train.csv"
out_path = "data/train_prepared.csv"

df = pd.read_csv(csv_path)

class_names = ['healthy', 'multiple_diseases', 'rust', 'scab']

df['label'] = df[class_names].idxmax(axis=1)

df_prepared = df[['image_id', 'label']].rename(columns={'image_id': 'image'})

df_prepared.to_csv(out_path, index=False)
print(f"✅ Saved prepared CSV to {out_path}")

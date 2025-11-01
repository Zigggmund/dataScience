import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split


parser = argparse.ArgumentParser()
parser.add_argument('--data-dir', default='data')
parser.add_argument('--out-dir', default='data/splits')
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()


os.makedirs(args.out_dir, exist_ok=True)
csv_path = os.path.join(args.data_dir, 'train.csv')
if not os.path.exists(csv_path):
    raise SystemExit(f"CSV not found: {csv_path}. Поместите train.csv в {args.data_dir}")


df = pd.read_csv(csv_path)

if 'label' not in df.columns:
    df['label'] = df[['healthy', 'multiple_diseases', 'rust', 'scab']].idxmax(axis=1)

train, temp = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=args.seed)
val, test = train_test_split(temp, test_size=0.5, stratify=temp['label'], random_state=args.seed)


train.to_csv(os.path.join(args.out_dir, 'train.csv'), index=False)
val.to_csv(os.path.join(args.out_dir, 'val.csv'), index=False)
test.to_csv(os.path.join(args.out_dir, 'test.csv'), index=False)


print('Splits created in', args.out_dir)
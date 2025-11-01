.PHONY: help download prepare augment train eval


help:
@echo "make download | prepare | augment | train | eval"


download:
bash scripts/download_data.sh

1
prepare:
python scripts/prepare_csv.py
python scripts/make_splits.py --data-dir data --out-dir data/splits --seed 42

2
augment:
python scripts/augment_and_save.py --input-dir data/splits --img-dir data/images --out-dir data_augmented --n-aug 2

3
train:
python -m src.train --config configurations/efficientnet_b0.yaml
python -m src.train --config configurations/mobilenet_v3.yaml
python -m src.train --config configurations/resnet18.yaml

4
train_aug:
python -m src.train --config configurations/efficientnet_b0_aug.yaml
python -m src.train --config configurations/mobilenet_v3_aug.yaml
python -m src.train --config configurations/resnet18_aug.yaml

5
eval:
python -m src.eval --model-path experiments/best_model.pth
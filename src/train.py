import argparse
import yaml
import random
import numpy as np
from pathlib import Path
import mlflow
import mlflow.pytorch
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.data.dataset import PlantDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.model_registry import get_model

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_from_configuration(cfg_path):
    try:
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        raise SystemExit(f"configuration file not found: {cfg_path}")
    except Exception as e:
        raise SystemExit(f"Failed to load configuration {cfg_path}: {e}")
    mlflow.set_experiment(cfg.get('experiment_name', 'plant_pathology'))
    with mlflow.start_run(run_name=f"{cfg['model']}_{Path(cfg_path).stem}"):
        mlflow.log_params({k: str(v) for k, v in cfg.items()})

        set_seed(cfg.get('seed', 42))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        train_csv = cfg.get('train_csv', 'data/splits/train.csv')
        val_csv = cfg.get('val_csv', 'data/splits/val.csv')
        img_dir_train = cfg.get('img_dir_train', 'data/splits')
        img_dir_val = cfg.get('img_dir_val', 'data/splits')
        if cfg.get('use_augmented', False):
            train_csv = cfg.get('aug_train_csv', 'data_augmented/train/train.csv')
            img_dir_train = cfg.get('aug_img_dir', 'data_augmented/train')

        train_ds = PlantDataset(train_csv, img_dir_train, transforms=get_train_transforms())
        val_ds = PlantDataset(val_csv, img_dir_val, transforms=get_val_transforms())

        train_loader = DataLoader(train_ds, batch_size=cfg.get('batch_size', 32), shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=cfg.get('batch_size', 32), shuffle=False, num_workers=4)

        model = get_model(cfg['model'], num_classes=cfg.get('num_classes', 4)).to(device)
        optimizer = optim.Adam(model.parameters(), lr=cfg.get('lr', 1e-3))
        epochs = cfg.get('epochs', 20)

        best_val = 0.0
        run_dir = Path('experiments') / f"{cfg['model']}_{Path(cfg_path).stem}"
        run_dir.mkdir(parents=True, exist_ok=True)

        mlflow.log_artifact(cfg_path, artifact_path="configuration")

        for epoch in range(1, epochs+1):
            model.train()
            train_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = F.cross_entropy(preds, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
            avg_train_loss = float(np.mean(train_losses))

            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    preds = model(xb)
                    pred_labels = preds.argmax(1)
                    all_preds.extend(pred_labels.cpu().numpy())
                    all_labels.extend(yb.cpu().numpy())

            val_acc = accuracy_score(all_labels, all_preds)
            val_f1 = f1_score(all_labels, all_preds, average='macro')

            mlflow.log_metric("val_acc", val_acc, step=epoch)
            mlflow.log_metric("val_f1", val_f1, step=epoch)
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)

            print(f"[{epoch}/{epochs}] train_loss={avg_train_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

            if val_acc > best_val:
                best_val = val_acc
                ckpt_path = run_dir / "best_model.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'cfg': cfg
                }, ckpt_path)
                mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")

        report = classification_report(all_labels, all_preds, output_dict=True)
        mlflow.log_metric("final_val_acc", val_acc)
        mlflow.log_metric("final_val_f1_macro", val_f1)

        report_path = run_dir / "classification_report.yaml"
        report_path.write_text(yaml.safe_dump(report))
        mlflow.log_artifact(str(report_path), artifact_path="reports")


        mlflow.pytorch.log_model(model, artifact_path="model")
        print("Done. Best val_acc:", best_val)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', required=True, help='path to yaml configuration')
    args = parser.parse_args()

    train_from_configuration(args.configuration)

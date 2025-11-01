import torch
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader
from src.data.dataset import PlantDataset
from src.data.transforms import get_val_transforms
from src.models.model_registry import get_model


def evaluate_model(model_name, checkpoint_path, test_csv='data/splits/test.csv', img_dir='data/images'):
    print(f"\n{'=' * 50}")
    print(f"Evaluating {model_name}")
    print(f"{'=' * 50}")

    try:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        cfg = ckpt.get('cfg', {})
        model = get_model(model_name, num_classes=cfg.get('num_classes', 4))
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        ds = PlantDataset(test_csv, img_dir, transforms=get_val_transforms())
        loader = DataLoader(ds, batch_size=32)
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in loader:
                preds = model(xb)
                all_preds.extend(preds.argmax(1).cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        report = classification_report(all_labels, all_preds, output_dict=True)
        cm = confusion_matrix(all_labels, all_preds)

        print(f"Test Accuracy: {acc:.4f}")
        print("\nPer-class metrics:")
        class_names = ['healthy', 'multiple_diseases', 'rust', 'scab']
        for i, name in enumerate(class_names):
            if str(i) in report:
                prec = report[str(i)]['precision']
                rec = report[str(i)]['recall']
                f1 = report[str(i)]['f1-score']
                print(f"  {name:20} Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")

        return {
            'model': model_name,
            'accuracy': acc,
            'precision_macro': report['macro avg']['precision'],
            'recall_macro': report['macro avg']['recall'],
            'f1_macro': report['macro avg']['f1-score'],
            'checkpoint': checkpoint_path
        }

    except Exception as e:
        print(f"Error evaluating {model_name}: {e}")
        return None


def main():
    models_to_evaluate = [
        {
            'name': 'mobilenet_v3',
            'checkpoint': 'experiments/mobilenet_v3_mobilenet_v3/best_model.pth'
        },
        {
            'name': 'resnet18',
            'checkpoint': 'experiments/resnet18_resnet18/best_model.pth'
        },
        {
            'name': 'efficientnet_b0',
            'checkpoint': 'experiments/efficientnet_b0_efficientnet_b0/best_model.pth'
        },

        {
            'name': 'mobilenet_v3',
            'checkpoint': 'experiments/mobilenet_v3_mobilenet_v3_aug/best_model.pth'
        },
        {
            'name': 'resnet18',
            'checkpoint': 'experiments/resnet18_resnet18_aug/best_model.pth'
        },
        {
            'name': 'efficientnet_b0',
            'checkpoint': 'experiments/efficientnet_b0_efficientnet_b0_aug/best_model.pth'
        }
    ]

    results = []
    for model_info in models_to_evaluate:
        result = evaluate_model(
            model_info['name'],
            model_info['checkpoint']
        )
        if result:
            if 'aug' in model_info['checkpoint']:
                result['augmented'] = True
                result['model_display'] = f"{model_info['name']} (aug)"
            else:
                result['augmented'] = False
                result['model_display'] = model_info['name']

            results.append(result)

    if results:
        df = pd.DataFrame(results)

        df = df[['model_display', 'augmented', 'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'checkpoint']]

        print(f"\n{'=' * 80}")
        print("COMPLETE MODEL COMPARISON TABLE")
        print(f"{'=' * 80}")
        print(df.round(4).to_string(index=False))

        df.to_csv('complete_model_comparison.csv', index=False)
        print(f"\nResults saved to 'complete_model_comparison.csv'")

        print(f"\n{'=' * 80}")
        print("SUMMARY FOR REPORT")
        print(f"{'=' * 80}")

        summary_df = df[['model_display', 'accuracy', 'f1_macro']].copy()
        summary_df.columns = ['Model', 'Accuracy', 'F1 Macro']
        print(summary_df.round(4).to_string(index=False))

        summary_df.to_csv('model_comparison_summary.csv', index=False)
        print(f"\nSummary saved to 'model_comparison_summary.csv'")


if __name__ == "__main__":
    main()
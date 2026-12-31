from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve
)

from models import DefectCNN
from train import CastingDataset


def evaluate(model, loader, name):

    model.eval()

    targets = []
    predictions = []
    probabilities = []

    with torch.inference_mode():

        for images, labels in loader:

            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)

            targets.extend(labels.tolist())

            predictions.extend(
                outputs.argmax(dim=1).tolist()
            )

            probabilities.extend(
                probs[:, 1].tolist()
            )

    metrics = {
        "model": name,
        "accuracy": accuracy_score(targets, predictions),
        "precision_macro": precision_score(
            targets, predictions,
            average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            targets, predictions,
            average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            targets, predictions,
            average="macro", zero_division=0
        ),
        "defect_recall": recall_score(
            targets, predictions,
            pos_label=1, zero_division=0
        ),
        "roc_auc": roc_auc_score(targets, probabilities)
    }

    print(f"\n--- {name} TEST RESULTS ---")

    for key, value in metrics.items():

        if key != "model":
            print(f"{key}: {value:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        targets,
        predictions,
        labels=[0, 1],
        target_names=["Acceptable", "Defective"],
        zero_division=0
    ))

    cm = confusion_matrix(
        targets, predictions, labels=[0, 1]
    )

    print("Confusion Matrix:")
    print(cm)

    print("Missed defects:", cm[1, 0])
    print("False defect alarms:", cm[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Acceptable", "Defective"]
    ).plot(ax=ax, cmap="Blues")

    ax.set_title(f"{name} Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        f"results/{name}_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    pd.DataFrame({
        "actual": targets,
        "predicted": predictions,
        "defect_probability": probabilities
    }).to_csv(
        f"results/{name}_predictions.csv",
        index=False
    )

    fpr, tpr, _ = roc_curve(targets, probabilities)

    return metrics, fpr, tpr


def main():

    torch.set_num_threads(4)

    Path("results").mkdir(exist_ok=True)

    test_dataset = CastingDataset("test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    print("--- INDEPENDENT MODEL EVALUATION ---")
    print("Test images:", len(test_dataset))
    print("Device: CPU")

    cnn = DefectCNN()

    cnn.load_state_dict(
        torch.load(
            "checkpoints/best_cnn.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    resnet = resnet18(weights=None)

    resnet.fc = nn.Linear(
        resnet.fc.in_features, 2
    )

    resnet.load_state_dict(
        torch.load(
            "checkpoints/best_resnet.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    cnn_metrics, cnn_fpr, cnn_tpr = evaluate(
        cnn, test_loader, "CNN"
    )

    resnet_metrics, resnet_fpr, resnet_tpr = evaluate(
        resnet, test_loader, "ResNet18"
    )

    comparison = pd.DataFrame([
        cnn_metrics,
        resnet_metrics
    ])

    comparison.to_csv(
        "results/test_comparison.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        cnn_fpr,
        cnn_tpr,
        label=f"CNN AUC = {cnn_metrics['roc_auc']:.3f}"
    )

    ax.plot(
        resnet_fpr,
        resnet_tpr,
        label=f"ResNet18 AUC = {resnet_metrics['roc_auc']:.3f}"
    )

    ax.plot(
        [0, 1], [0, 1], "k--",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("CNN vs ResNet18 ROC Curve")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        "results/roc_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\n--- FINAL MODEL COMPARISON ---")

    print(comparison.to_string(index=False))

    print("\nEvaluation completed successfully.")
    print("All results saved in the results folder.")


if __name__ == "__main__":
    main()
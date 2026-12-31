import random
import time
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, ResNet18_Weights

from train import CastingDataset, run_epoch


SEED = 42
EPOCHS = 15
BATCH_SIZE = 32


def extract_features(model, split):

    loader = DataLoader(
        CastingDataset(split),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    features = []
    labels = []

    model.eval()

    print(f"Extracting {split} features...", flush=True)

    with torch.no_grad():

        for images, targets in loader:

            features.append(model(images))
            labels.append(targets)

    x = torch.cat(features)
    y = torch.cat(labels)

    print(f"{split} features: {x.shape}", flush=True)

    return TensorDataset(x, y)


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    start = time.time()

    model = resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    for param in model.parameters():
        param.requires_grad = False

    feature_size = model.fc.in_features
    model.fc = nn.Identity()

    train_data = extract_features(model, "train")
    val_data = extract_features(model, "val")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    head = nn.Linear(feature_size, 2)

    optimizer = torch.optim.Adam(
        head.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    best_f1 = -1
    best_state = None
    history = []

    print("\n--- RESNET18 TRAINING ---")

    for epoch in range(1, EPOCHS + 1):

        train = run_epoch(
            head, train_loader, criterion, optimizer
        )

        val = run_epoch(
            head, val_loader, criterion
        )

        history.append({
            "epoch": epoch,
            "train_loss": train["loss"],
            "train_accuracy": train["accuracy"],
            "train_f1": train["f1"],
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_f1": val["f1"]
        })

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train loss: {train['loss']:.4f} | "
            f"Val loss: {val['loss']:.4f} | "
            f"Val accuracy: {val['accuracy']:.2%} | "
            f"Val F1: {val['f1']:.4f}",
            flush=True
        )

        if val["f1"] > best_f1:

            best_f1 = val["f1"]
            best_state = copy.deepcopy(head.state_dict())

            print("Best classifier selected.")

        pd.DataFrame(history).to_csv(
            "results/resnet_training.csv",
            index=False
        )

    head.load_state_dict(best_state)
    model.fc = head
    model.eval()

    torch.save(
        model.state_dict(),
        "checkpoints/best_resnet.pt"
    )

    print("\n--- TRAINING COMPLETE ---")
    print("Backbone: Pretrained ResNet18")
    print("Backbone frozen: True")
    print("Trainable classifier parameters:",
          sum(p.numel() for p in head.parameters()))
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Total time: {time.time() - start:.1f}s")
    print("Model: checkpoints/best_resnet.pt")


if __name__ == "__main__":
    main()
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score

from models import DefectCNN


SEED = 42
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001
IMAGE_SIZE = 128


class CastingDataset(Dataset):

    def __init__(self, split):

        df = pd.read_csv("dataset_manifest.csv")

        self.data = df[
            df["split"] == split
        ].reset_index(drop=True)

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(row["path"]) as img:
            image = self.transform(img.convert("RGB"))

        label = int(row["label"])

        return image, label


def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0
    predictions = []
    targets = []

    for images, labels in loader:

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(labels)

        predictions.extend(
            outputs.argmax(dim=1).detach().tolist()
        )

        targets.extend(labels.tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(targets, predictions),
        "f1": f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    }


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    train_loader = DataLoader(
        CastingDataset("train"),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        CastingDataset("val"),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = DefectCNN()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1.0
    history = []

    start = time.time()

    print("--- CNN TRAINING ---")
    print("Device: CPU")
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Epochs:", EPOCHS)

    for epoch in range(1, EPOCHS + 1):

        train = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val = run_epoch(
            model, val_loader, criterion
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

            torch.save(
                model.state_dict(),
                "checkpoints/best_cnn.pt"
            )

            print("Best model saved.", flush=True)

        pd.DataFrame(history).to_csv(
            "results/cnn_training.csv",
            index=False
        )

    print("\n--- TRAINING COMPLETE ---")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Training time: {time.time() - start:.1f}s")
    print("Model: checkpoints/best_cnn.pt")
    print("History: results/cnn_training.csv")


if __name__ == "__main__":
    main()
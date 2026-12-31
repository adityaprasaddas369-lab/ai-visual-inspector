from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from train import CastingDataset


def generate_gradcam(model, image):

    captured = {}

    def capture_activation(module, inputs, output):
        captured["activation"] = output

    handle = model.layer4.register_forward_hook(
        capture_activation
    )

    try:

        image = image.unsqueeze(0)

        with torch.enable_grad():

            outputs = model(image)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            prediction = outputs.argmax(dim=1).item()

            activation = captured["activation"]

            gradients = torch.autograd.grad(
                outputs[0, prediction],
                activation
            )[0]

            weights = gradients.mean(
                dim=(2, 3), keepdim=True
            )

            cam = (
                weights * activation
            ).sum(dim=1, keepdim=True)

            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=(128, 128),
                mode="bilinear",
                align_corners=False
            )

            cam = cam.squeeze().detach().numpy()

            cam -= cam.min()

            cam /= cam.max() + 1e-8

            confidence = probabilities[
                0, prediction
            ].item()

        return cam, prediction, confidence

    finally:

        handle.remove()


def main():

    torch.set_num_threads(4)

    Path("results/gradcam").mkdir(
        parents=True, exist_ok=True
    )

    model = resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features, 2
    )

    model.load_state_dict(
        torch.load(
            "checkpoints/best_resnet.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    dataset = CastingDataset("test")

    predictions = pd.read_csv(
        "results/ResNet18_predictions.csv"
    )

    assert len(predictions) == len(dataset)

    assert np.array_equal(
        predictions["actual"].to_numpy(),
        dataset.data["label"].to_numpy()
    )

    cases = {
        "true_positive": (1, 1),
        "true_negative": (0, 0),
        "false_positive": (0, 1),
        "false_negative": (1, 0)
    }

    names = ["Acceptable", "Defective"]

    print("--- GRAD-CAM EXPLAINABLE AI ---")

    for case, (actual, predicted) in cases.items():

        selected = predictions[
            (predictions["actual"] == actual)
            & (predictions["predicted"] == predicted)
        ]

        if selected.empty:

            print(f"No examples found for {case}")

            continue

        index = selected.index[0]

        image, label = dataset[index]

        path = dataset.data.iloc[index]["path"]

        with Image.open(path) as original:

            original = np.array(
                original.convert("RGB").resize((128, 128))
            )

        heatmap, prediction, confidence = (
            generate_gradcam(model, image)
        )

        fig, axes = plt.subplots(
            1, 3, figsize=(12, 4)
        )

        axes[0].imshow(original)
        axes[0].set_title("Original Image")

        axes[1].imshow(
            heatmap, cmap="jet", vmin=0, vmax=1
        )
        axes[1].set_title("Grad-CAM")

        axes[2].imshow(original)

        axes[2].imshow(
            heatmap,
            cmap="jet",
            alpha=0.4,
            vmin=0,
            vmax=1
        )

        axes[2].set_title(
            f"Prediction: {names[prediction]}\n"
            f"Confidence: {confidence:.1%}"
        )

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{case.replace('_', ' ').title()} | "
            f"Actual: {names[label]}"
        )

        fig.tight_layout()

        output = f"results/gradcam/{case}.png"

        fig.savefig(output, dpi=200)

        plt.close(fig)

        print(
            f"{case}: "
            f"Actual={names[label]} | "
            f"Predicted={names[prediction]} | "
            f"Confidence={confidence:.2%}"
        )

        print(f"Saved: {output}")

    print("\nGrad-CAM completed successfully.")


if __name__ == "__main__":
    main()
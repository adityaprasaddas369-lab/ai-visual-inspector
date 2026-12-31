import torch
from torch import nn


class DefectCNN(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":

    model = DefectCNN()
    sample = torch.rand(1, 3, 128, 128)

    with torch.no_grad():
        output = model(sample)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("--- CNN MODEL ---")
    print(model)
    print("\nInput shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Trainable parameters:", parameters)
    print("Model test successful.")
import io
import time
import torch

from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from fastapi import FastAPI, File, UploadFile, HTTPException


app = FastAPI(
    title="AI Visual Inspector API",
    description="Industrial defect detection using ResNet18",
    version="1.0.0"
)

torch.set_num_threads(4)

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

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.get("/")
def home():

    return {
        "service": "AI Visual Inspector",
        "status": "running",
        "model": "ResNet18",
        "developer": "Aditya Prasad Das"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": "CPU"
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    start = time.perf_counter()

    max_size = 10 * 1024 * 1024

    content = file.file.read(max_size + 1)

    if len(content) > max_size:

        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB"
        )

    try:

        with Image.open(io.BytesIO(content)) as source:

            if source.width * source.height > 20000000:
                raise ValueError("Image dimensions too large")

            image = source.convert("RGB")

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid or oversized image file"
        )

    tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

        prediction = probabilities.argmax().item()

        confidence = probabilities[prediction].item()

    elapsed = time.perf_counter() - start

    return {
        "filename": file.filename,
        "prediction": (
            "Defective" if prediction == 1
            else "Acceptable"
        ),
        "class_id": prediction,
        "confidence": round(confidence, 4),
        "defect_probability": round(
            probabilities[1].item(), 4
        ),
        "manual_review_recommended": confidence < 0.80,
        "processing_time_ms": round(
            elapsed * 1000, 2
        ),
        "model": "ResNet18"
    }
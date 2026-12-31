import io

from PIL import Image
from fastapi.testclient import TestClient

from api import app


client = TestClient(app)


def sample_image():

    image = Image.new(
        "RGB", (128, 128), color="gray"
    )

    buffer = io.BytesIO()

    image.save(buffer, format="JPEG")

    return buffer.getvalue()


def test_home():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["status"] == "running"


def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["model_loaded"] is True


def test_valid_image():

    response = client.post(
        "/predict",
        files={
            "file": (
                "sample.jpg",
                sample_image(),
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [
        "Acceptable", "Defective"
    ]

    assert 0 <= result["confidence"] <= 1

    assert 0 <= result["defect_probability"] <= 1

    assert result["class_id"] in [0, 1]

    assert result["processing_time_ms"] >= 0


def test_invalid_image():

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid.txt",
                b"Not an image",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_missing_file():

    response = client.post("/predict")

    assert response.status_code == 422


def test_oversized_file():

    response = client.post(
        "/predict",
        files={
            "file": (
                "large.jpg",
                b"x" * (11 * 1024 * 1024),
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 413


def test_reproducibility():

    image = sample_image()

    def predict():

        response = client.post(
            "/predict",
            files={
                "file": (
                    "sample.jpg",
                    image,
                    "image/jpeg"
                )
            }
        )

        assert response.status_code == 200

        return response.json()

    first = predict()
    second = predict()

    assert first["prediction"] == second["prediction"]

    assert first["confidence"] == second["confidence"]
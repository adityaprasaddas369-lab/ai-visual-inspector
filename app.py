import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

from gradcam import generate_gradcam


st.set_page_config(
    page_title="AI Visual Inspector",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def load_model():

    from threading import Lock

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

    return model, Lock()


torch.set_num_threads(4)

model, model_lock = load_model()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


st.title("AI Visual Inspector")

st.caption(
    "Intelligent industrial quality inspection "
    "powered by deep learning"
)

st.sidebar.title("Model Information")

st.sidebar.write("Architecture: ResNet18")
st.sidebar.write("Framework: PyTorch")
st.sidebar.write("Device: CPU")
st.sidebar.write("Explainability: Grad-CAM")
st.sidebar.write("Developer: Aditya Prasad Das")


c1, c2, c3, c4 = st.columns(4)

c1.metric("Test Accuracy", "92.82%")
c2.metric("Defect Recall", "95.73%")
c3.metric("Macro F1 Score", "92.45%")
c4.metric("ROC-AUC", "0.9783")

st.caption("Evaluation on 195 held-out test images.")

st.divider()

uploaded_file = st.file_uploader(
    "Upload a component image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

    except Exception:

        st.error("Unable to read the uploaded image.")
        st.stop()

    tensor = transform(image)

    with st.spinner("Inspecting component..."):

        with model_lock:

            heatmap, prediction, confidence = (
                generate_gradcam(model, tensor)
            )

    defect_probability = (
        confidence if prediction == 1
        else 1 - confidence
    )

    st.subheader("Inspection Result")

    if prediction == 1:

        st.error("DEFECT DETECTED")

    else:

        st.success("ACCEPTABLE COMPONENT")

    st.metric(
        "Model Confidence",
        f"{confidence:.2%}"
    )

    st.write(
        f"Defect probability: "
        f"{defect_probability:.2%}"
    )

    st.progress(float(defect_probability))

    if confidence < 0.80:

        st.warning(
            "Low model confidence. "
            "Manual inspection recommended."
        )

    original = np.array(
        image.resize((128, 128))
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4)
    )

    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        heatmap, cmap="jet", vmin=0, vmax=1
    )
    axes[1].set_title("AI Heatmap")

    axes[2].imshow(original)

    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.4,
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Grad-CAM Explanation")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Heatmaps indicate regions influencing "
        "the prediction, not verified defect locations. "
        "Model confidence is not calibrated."
    )

else:

    st.info(
        "Upload a casting component image "
        "to begin inspection."
    )

st.divider()

st.caption(
    "Developed by Aditya Prasad Das | "
    "MSc Artificial Intelligence | "
    "University of Bristol | Research Prototype"
)
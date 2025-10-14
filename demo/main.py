import streamlit as st
import torch
import numpy as np
from PIL import Image
from pathlib import Path

from model import TinyVGG_SE
from utils import *


def main():
    # Page config
    st.set_page_config(
        page_title="TinyOcuNet - Ocular Disease Classifier",
        page_icon="🧬",
        layout="wide"
    )

    # Dark background + white text
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #111111;
            color: white;
        }
        .stProgress > div > div > div > div {
            background-color: #1E90FF;  /* progress bar color */
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # Title
    st.markdown("<h1 style='text-align: center; color: white;'>Ocular Eye Disease Classifier</h1>", unsafe_allow_html=True)
    st.write("---")

    # Load trained model
    MODEL_SAVE_PATH = "models/MultipleEyeDiseaseDetectModel.pth"
    model_info = torch.load(MODEL_SAVE_PATH, map_location=device)

    # Instantiate model
    model = TinyVGG_SE(input_channels=3, hidden_units=64, output_classes=5).to(device)

    # Create folder for test images if not exists
    data_path = Path("demo/test_images/")
    data_path.mkdir(parents=True, exist_ok=True)

    # Upload image
    uploaded_file = st.file_uploader("Upload an eye image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Save uploaded image
        custom_image_path = data_path / uploaded_file.name
        with open(custom_image_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        # Display uploaded image
        st.image(Image.open(custom_image_path), caption="Uploaded Image")

        # Preprocess image
        custom_image_transformed = load_and_preprocess_image(custom_image_path)

        # Load model weights
        model.load_state_dict(model_info)
        model.eval()

        # Class names
        class_names = np.array(['AMD', 'Cataract', 'Glaucoma', 'Myopia', 'Normal'])

        # Predict
        predicted_label, image_pred_probs = predict_image(model, custom_image_transformed, class_names)

        # Show prediction
        st.write("---")

        st.markdown("<h3 style='color: white;'>Class Probabilities</h3>", unsafe_allow_html=True)

        # Convert tensor to numpy array
        probs_np = image_pred_probs.cpu().detach().numpy().flatten()

        # Find index of highest probability
        max_idx = np.argmax(probs_np)

        for i, (cls, prob) in enumerate(zip(class_names, probs_np)):
            col1, col2, col3 = st.columns([1, 4, 1])
            with col1:
                # Bold the class with highest probability
                if i == max_idx:
                    st.markdown(f"<span style='color: white; font-weight:bold;'>{cls}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span style='color: white;'>{cls}</span>", unsafe_allow_html=True)
            with col2:
                st.progress(int(float(prob) * 100))
            with col3:
                st.markdown(f"<span style='color: white;'>{float(prob)*100:.2f}%</span>", unsafe_allow_html=True)



if __name__ == "__main__":
    main()

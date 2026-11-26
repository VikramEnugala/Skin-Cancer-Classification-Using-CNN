import os

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DermaAI | Skin Lesion Classification",
    page_icon="🔬",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background-color: #111c2e;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #5eead4;
}
.subtitle {
    color: #a7b5c8;
    font-size: 16px;
}
.section-title {
    color: #5eead4;
    font-size: 23px;
    font-weight: 700;
}
.info-card {
    background: #142238;
    border: 1px solid #263b53;
    padding: 22px;
    border-radius: 14px;
}
.result-card {
    background: linear-gradient(135deg, #123b43, #142b40);
    border: 1px solid #2dd4bf;
    padding: 25px;
    border-radius: 16px;
}
.small-text {
    color: #a7b5c8;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD CNN V5 MODEL
# ==========================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "Models",
    "skin_cancer_cnn_v5_final.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load CNN V5 model: {e}")
    st.stop()

# ==========================================
# CLASS INFORMATION
# ==========================================

class_names = [
    "MEL", "NV", "BCC", "AKIEC",
    "BKL", "DF", "VASC"
]

disease_info = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevi",
    "BCC": "Basal Cell Carcinoma",
    "AKIEC": "Actinic Keratoses",
    "BKL": "Benign Keratosis",
    "DF": "Dermatofibroma",
    "VASC": "Vascular Lesions"
}

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 🔬 DermaAI")
    st.caption("AI-Based Skin Lesion Classification")
    st.divider()

    st.markdown("### Project Information")
    st.write("**Model:** Custom CNN V5")
    st.write("**Dataset:** HAM10000")
    st.write("**Classes:** 7")
    st.write("**Image Size:** 128 × 128")

    st.divider()
    st.markdown("### Skin Lesion Categories")

    for code, name in disease_info.items():
        st.write(f"• **{code}** — {name}")

    st.divider()
    st.caption("Academic Capstone Project")
    st.caption("Educational research prototype")

# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🔬 DermaAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Skin Lesion Classification using CNN V5'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        '<div class="info-card">'
        '<h4>🧠 Deep Learning</h4>'
        '<p class="small-text">Custom CNN V5 architecture</p>'
        '</div>',
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        '<div class="info-card">'
        '<h4>🖼️ Image Analysis</h4>'
        '<p class="small-text">128 × 128 RGB images</p>'
        '</div>',
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        '<div class="info-card">'
        '<h4>📊 Classification</h4>'
        '<p class="small-text">Seven lesion categories</p>'
        '</div>',
        unsafe_allow_html=True
    )

# ==========================================
# IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">Upload Skin Lesion Image</div>',
    unsafe_allow_html=True
)

st.caption(
    "Upload a JPG, JPEG or PNG image for educational classification."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:
            st.markdown("### Uploaded Image")
            st.image(
                image,
                caption="Image selected for analysis",
                use_container_width=True
            )

        with right:
            st.markdown("### Image Details")
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(
                f"**Original dimensions:** "
                f"{image.width} × {image.height}"
            )
            st.write("**Format:** RGB")

        if st.button("🔍 Analyze Skin Lesion"):

            with st.spinner("Analyzing image using CNN V5..."):

                # Resize image
                processed_image = image.resize((128, 128))

                # Convert to NumPy array
                image_array = np.array(
                    processed_image,
                    dtype=np.float32
                )

                # Normalize pixel values
                image_array = image_array / 255.0

                # Add batch dimension
                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # Model prediction
                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))
                predicted_code = class_names[predicted_index]
                predicted_name = disease_info[predicted_code]
                confidence = float(predictions[predicted_index] * 100)

            # ==================================
            # DISPLAY RESULTS
            # ==================================

            st.divider()

            st.markdown(
                '<div class="section-title">'
                'Classification Results'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <p class="small-text">MODEL PREDICTION</p>
                    <h2 style="color:#5eead4;">{predicted_name}</h2>
                    <h4 style="color:white;">
                        Category: {predicted_code}
                    </h4>
                    <p class="small-text">
                        Model confidence score: {confidence:.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")
            st.markdown("### Prediction Scores")

            sorted_indices = np.argsort(predictions)[::-1]

            for i in sorted_indices:
                code = class_names[i]
                probability = float(predictions[i] * 100)

                st.write(f"**{disease_info[code]} ({code})**")
                st.progress(
                    float(np.clip(predictions[i], 0, 1)),
                    text=f"{probability:.2f}%"
                )

            st.caption(
                "These scores are model outputs, not clinically "
                "validated diagnostic probabilities."
            )

    except Exception as e:
        st.error(f"Unable to process the uploaded image: {e}")

# ==========================================
# MEDICAL DISCLAIMER
# ==========================================

st.divider()

st.warning("""
**Medical Disclaimer**

This application is an educational research prototype developed
for an academic capstone project.

It is not a medical diagnostic tool and must not be used to
diagnose, treat, or rule out skin cancer.

The model was trained on HAM10000 dermoscopic images. Predictions
on ordinary photographs may be unreliable.

Consult a qualified dermatologist for professional medical evaluation.
""")

st.markdown(
    "<center><p style='color:#8293a8;'>"
    "DermaAI | Skin Cancer Classification | CNN V5"
    "</p></center>",
    unsafe_allow_html=True
)

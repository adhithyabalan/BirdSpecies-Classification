
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Bird Species Classification",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_transfer_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

TRAIN_DIR = (
    BASE_DIR / "dataset" / "archive (9)" / "train"
)

IMG_SIZE = (224, 224)


# --------------------------------------------------
# DARK FOREST GREEN DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */

.stApp {
    background: #101d18;
    color: #edf2ec;
}

/* Main content width */

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #14251e;
    border-right: 1px solid #2d493b;
}

[data-testid="stSidebar"] * {
    color: #e6eee7;
}

/* Sidebar heading */

.sidebar-heading {
    font-size: 22px;
    font-weight: 700;
    color: #dce9dc;
    letter-spacing: 0.5px;
    margin-bottom: 5px;
}

.sidebar-caption {
    color: #9aafa0;
    font-size: 13px;
    margin-bottom: 28px;
}

/* Main heading */

.main-heading {
    color: #edf3e9;
    font-size: 38px;
    font-weight: 750;
    letter-spacing: -1px;
    margin-bottom: 8px;
}

.main-subheading {
    color: #a8b9aa;
    font-size: 16px;
    line-height: 1.7;
    margin-bottom: 28px;
}

/* Section headings */

.section-heading {
    color: #e5eee4;
    font-size: 23px;
    font-weight: 650;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Information cards */

.info-card {
    background: #1a3026;
    border: 1px solid #345342;
    border-radius: 13px;
    padding: 21px;
    min-height: 115px;
}

.card-label {
    color: #a9bcae;
    font-size: 13px;
    margin-bottom: 10px;
}

.card-value {
    color: #e8f0e5;
    font-size: 25px;
    font-weight: 700;
}

.card-description {
    color: #91a898;
    font-size: 12px;
    margin-top: 5px;
}

/* Main panels */

.panel {
    background: #172a21;
    border: 1px solid #345342;
    border-radius: 15px;
    padding: 24px;
    margin-top: 15px;
    margin-bottom: 18px;
}

/* Prediction result */

.result-panel {
    background: #1c3529;
    border: 1px solid #52765d;
    border-radius: 15px;
    padding: 25px;
    margin-top: 20px;
}

.result-label {
    color: #a9c3ad;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

.result-name {
    color: #f0f5eb;
    font-size: 29px;
    font-weight: 750;
    margin-top: 10px;
    margin-bottom: 15px;
}

.result-confidence {
    color: #c5d9c5;
    font-size: 16px;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: #172a21;
    border: 1px dashed #66836d;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Buttons */

.stButton > button {
    background: #66866b;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #789879;
    color: #ffffff;
    border: none;
}

/* Select box */

div[data-baseweb="select"] > div {
    background: #20372b;
    border-color: #496653;
}

/* Progress bar */

.stProgress > div > div > div > div {
    background-color: #8eae8d;
}

/* Divider */

hr {
    border-color: #345342;
}

/* Footer */

.footer {
    color: #84998a;
    text-align: center;
    font-size: 12px;
    padding-top: 30px;
    margin-top: 45px;
    border-top: 1px solid #2d493b;
}

/* Remove default top decoration */

header {
    background: transparent !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

@st.cache_data
def load_class_names():

    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r") as file:
            names = json.load(file)

        return names

    if TRAIN_DIR.exists():
        return sorted([
            folder.name
            for folder in TRAIN_DIR.iterdir()
            if folder.is_dir()
        ])

    raise FileNotFoundError(
        "Class names file or training folder not found."
    )


try:
    model = load_model()
    class_names = load_class_names()

except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="sidebar-heading">AVIAN INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">Bird Species Classification System</div>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Identify Species",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**MODEL INFORMATION**")
    st.caption("Architecture: MobileNetV2")
    st.caption(f"Species supported: {len(class_names)}")
    st.caption("Framework: TensorFlow")

    st.divider()

    st.caption("Image classification using deep learning.")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        '<div class="main-heading">Bird Species Classification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subheading">'
        'An image-based classification system designed to identify '
        'bird species using deep learning and transfer learning.'
        '</div>',
        unsafe_allow_html=True
    )

    # Metrics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">SUPPORTED SPECIES</div>
            <div class="card-value">20</div>
            <div class="card-description">Bird categories</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">MODEL ARCHITECTURE</div>
            <div class="card-value">MobileNetV2</div>
            <div class="card-description">Transfer learning</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">TEST ACCURACY</div>
            <div class="card-value">~99%</div>
            <div class="card-description">Reported project result</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">
        <p style="color:#dce8dc; font-size:16px; line-height:1.8;">
            This application uses a trained deep learning model to
            recognize bird species from uploaded images. It processes
            the image and returns the predicted species along with
            its prediction confidence.
        </p>
        <p style="color:#a8b9aa; line-height:1.8;">
            The system is built using TensorFlow and MobileNetV2
            transfer learning, with a Streamlit interface for
            interactive predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">How It Works</div>',
        unsafe_allow_html=True
    )

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">STEP 01</div>
            <div class="card-value">Upload</div>
            <div class="card-description">
                Select a bird image from your device.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with step2:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">STEP 02</div>
            <div class="card-value">Analyze</div>
            <div class="card-description">
                The trained model processes the image.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with step3:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">STEP 03</div>
            <div class="card-value">Identify</div>
            <div class="card-description">
                View the predicted species and confidence.
            </div>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# IDENTIFY SPECIES PAGE
# --------------------------------------------------

elif page == "Identify Species":

    st.markdown(
        '<div class="main-heading">Identify a Bird Species</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subheading">'
        'Upload an image to generate a species prediction.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Upload Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        left_col, right_col = st.columns(
            [1, 1.2],
            gap="large"
        )

        with left_col:

            st.markdown("**UPLOADED IMAGE**")
            st.image(
                image,
                use_container_width=True
            )

        with right_col:

            st.markdown("**IMAGE DETAILS**")

            st.markdown(f"""
            <div class="panel">
                <p style="color:#a9bcae;">File name</p>
                <p style="color:#edf3e9; font-weight:600;">
                    {uploaded_file.name}
                </p>
                <p style="color:#a9bcae;">Image dimensions</p>
                <p style="color:#edf3e9; font-weight:600;">
                    {image.width} × {image.height}
                </p>
                <p style="color:#a9bcae;">File format</p>
                <p style="color:#edf3e9; font-weight:600;">
                    {image.format}
                </p>
            </div>
            """, unsafe_allow_html=True)

            predict_button = st.button(
                "Analyze Image",
                use_container_width=True
            )

        if predict_button:

            with st.spinner("Analyzing image..."):

                # Preprocess image
                resized_image = image.resize(IMG_SIZE)

                img_array = np.array(
                    resized_image,
                    dtype=np.float32
                )

               

                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                # Model prediction
                predictions = model.predict(
                    img_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                predicted_name = class_names[
                    predicted_index
                ]

                confidence = float(
                    predictions[predicted_index] * 100
                )

                top_indices = np.argsort(
                    predictions
                )[-3:][::-1]

            st.markdown(
                '<div class="section-heading">Prediction Result</div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="result-panel">
                <div class="result-label">PREDICTED SPECIES</div>
                <div class="result-name">{predicted_name}</div>
                <div class="result-confidence">
                    Confidence: {confidence:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(
                '<div class="section-heading">Top Predictions</div>',
                unsafe_allow_html=True
            )

            for index in top_indices:

                species_name = class_names[int(index)]
                score = float(predictions[index] * 100)

                st.markdown(
                    f"**{species_name}** — {score:.2f}%"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            st.caption(
                "Confidence represents the model's predicted probability "
                "for this image. It is not the same as test accuracy."
            )

    else:

        st.markdown("""
        <div class="panel">
            <p style="color:#dce8dc; font-size:17px; font-weight:600;">
                No image selected
            </p>
            <p style="color:#a8b9aa; line-height:1.7;">
                Upload a JPG, JPEG or PNG image to begin species
                identification.
            </p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<div class="main-heading">About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subheading">'
        'Technical overview of the bird species classification system.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Project Details</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">
        <p style="color:#e5eee4; font-size:17px; font-weight:650;">
            Bird Species Classification Using Deep Learning
        </p>
        <p style="color:#a8b9aa; line-height:1.8;">
            The project uses a convolutional neural network approach
            with MobileNetV2 transfer learning to classify bird images
            into 20 different species.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Technology Stack</div>',
        unsafe_allow_html=True
    )

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("""
        <div class="info-card">
            <div class="card-value">Python</div>
            <div class="card-description">Programming language</div>
        </div>
        """, unsafe_allow_html=True)

    with tech2:
        st.markdown("""
        <div class="info-card">
            <div class="card-value">TensorFlow</div>
            <div class="card-description">Deep learning framework</div>
        </div>
        """, unsafe_allow_html=True)

    with tech3:
        st.markdown("""
        <div class="info-card">
            <div class="card-value">Streamlit</div>
            <div class="card-description">Web application framework</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Model Information</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">
        <p style="color:#a9bcae;">Model architecture</p>
        <p style="color:#edf3e9; font-weight:600;">
            MobileNetV2 with transfer learning
        </p>
        <hr>
        <p style="color:#a9bcae;">Classification categories</p>
        <p style="color:#edf3e9; font-weight:600;">
            20 bird species
        </p>
        <hr>
        <p style="color:#a9bcae;">Input image size</p>
        <p style="color:#edf3e9; font-weight:600;">
            224 × 224 pixels
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    BIRD SPECIES CLASSIFICATION SYSTEM<br>
    Developed using Python, TensorFlow and Streamlit
</div>
""", unsafe_allow_html=True)

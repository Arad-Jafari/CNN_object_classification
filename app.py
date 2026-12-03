import tempfile
from pathlib import Path

import streamlit as st

from model.predict import PredictionError, predict_image


st.set_page_config(
    page_title="Object Classification",
    page_icon="",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background: #f6f8fb; }
    .block-container { max-width: 1100px; }
    .result-card {
        background: white;
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        border-left: 6px solid #2563eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Object Classification")
st.write(
    "Upload an image and classify it using our custom-trained CNN."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_file:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Image", type="primary", use_container_width=True):
        try:
            suffix = Path(uploaded_file.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(uploaded_file.getbuffer())
                temp_path = temp.name

            with st.spinner("Classifying image..."):
                result = predict_image(temp_path)

            with col2:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <h3>Classified Object</h3>
                        <h2>{result["display_name"]}</h2>
                        <p>Highest probability: {result["probability"]:.2%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.subheader("Top Three Predictions")
                for item in result["top_predictions"]:
                    st.write(
                        f"{item['display_name']}: "
                        f"{item['probability']:.2%}"
                    )
        except (PredictionError, FileNotFoundError) as error:
            st.error(str(error))

st.divider()
st.subheader("Supported Object Categories")
st.write(
    "Peugeot 206, Bird, Carpet, Cat, Cellphone, Dog, "
    "Fish, Horse, Laptop, Perfume, Sheep"
)
st.caption(
    "This model only recognizes the 11 categories listed above. "
    "Softmax probabilities are not calibrated confidence estimates."
)

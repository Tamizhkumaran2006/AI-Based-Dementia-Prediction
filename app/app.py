# streamlit run app/app.py

import streamlit as st
from PIL import Image
from utils import predict

st.set_page_config(
    page_title="AI Dementia Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 AI-Based Dementia Prediction")
st.write(
    "Upload an **MRI brain scan** to detect early-stage dementia.\n\n"
    "⚠ This tool is for screening purposes only and not a medical diagnosis."
)

uploaded_file = st.file_uploader(
    "📤 Upload MRI Scan (JPG / PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Analyze Scan"):
        with st.spinner("🧠 AI is analyzing the scan..."):
            label, confidence = predict(image)

        # ---------------- LOW CONFIDENCE ----------------
        if label is None:
            st.error(
                "❌ Unable to confidently analyze this image.\n\n"
                "Please upload a **clear MRI brain scan**."
            )
            st.stop()

        # ---------------- RESULTS ----------------
        st.success(f"🧪 Prediction: **{label}**")
        st.progress(int(confidence * 100))
        st.write(f"📊 Confidence: **{confidence * 100:.2f}%**")

        if label != "Non Demented":
            st.warning(
                "⚠ This result is not a medical diagnosis.\n"
                "Please consult a healthcare professional."
            )
        else:
            st.success("✅ No signs of dementia detected.")
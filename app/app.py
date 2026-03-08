# streamlit run app/app.py

import streamlit as st
from PIL import Image
from utils import predict

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="AI Dementia Prediction",
    page_icon="🧠",
    layout="centered"
)

# -------------------------------------------------
# CUSTOM STYLE
# -------------------------------------------------
st.markdown("""
<style>

.main-title {
    font-size:42px;
    font-weight:700;
    text-align:center;
    color:white;
}

.section-title {
    font-size:26px;
    font-weight:600;
    color:white;
    margin-top:20px;
}

.text-content {
    color:white;
    font-size:16px;
}

.footer {
    text-align:center;
    font-size:14px;
    color:white;
    margin-top:30px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# TITLE
# -------------------------------------------------
st.markdown('<p class="main-title">🧠 AI-Based Dementia Prediction System</p>', unsafe_allow_html=True)

st.markdown(
"""
<p class="text-content">
This AI system analyzes <b>MRI brain scans</b> to detect possible stages of <b>dementia</b> using a deep learning model.<br><br>

⚠ <b>Disclaimer:</b> This tool is intended for research and educational purposes only and should not replace professional medical diagnosis.
</p>
""",
unsafe_allow_html=True
)

st.divider()

# -------------------------------------------------
# ABOUT DEMENTIA
# -------------------------------------------------
st.markdown('<p class="section-title">📘 What is Dementia?</p>', unsafe_allow_html=True)

st.markdown(
"""
<p class="text-content">
Dementia is a neurological disorder that affects memory, thinking ability, and behavior. 
One of the most common causes of dementia is <b>Alzheimer's disease</b>.<br><br>

<b>Common symptoms include:</b><br>
• Memory loss<br>
• Difficulty concentrating<br>
• Confusion about time and place<br>
• Difficulty performing daily activities<br><br>

MRI brain scans help doctors observe <b>structural changes in the brain</b>, which helps in detecting dementia stages.
</p>
""",
unsafe_allow_html=True
)

st.divider()

# -------------------------------------------------
# HOW PROJECT WORKS
# -------------------------------------------------
st.markdown('<p class="section-title">⚙️ How This AI System Works</p>', unsafe_allow_html=True)

st.markdown(
"""
<p class="text-content">
The system uses a <b>Deep Learning Convolutional Neural Network (CNN)</b> based on the <b>ResNet-18 architecture</b>.

<br><br>
<b>Workflow:</b><br>
1️⃣ User uploads an MRI brain scan<br>
2️⃣ Image is preprocessed (grayscale + resized)<br>
3️⃣ CNN extracts brain features<br>
4️⃣ Model predicts dementia stage<br>
5️⃣ Confidence score is calculated<br>
6️⃣ Result is displayed to the user

<br><br>
<b>Possible prediction classes:</b><br>
• Non Demented<br>
• Very Mild Demented<br>
• Mild Demented<br>
• Moderate Demented
</p>
""",
unsafe_allow_html=True
)

st.divider()

# -------------------------------------------------
# UPLOAD SECTION
# -------------------------------------------------
st.markdown('<p class="section-title">📤 Upload MRI Brain Scan</p>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload MRI Scan Image (JPG / PNG)",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------------------------
# IMAGE DISPLAY
# -------------------------------------------------
if uploaded_file:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded MRI Image", use_column_width=True)

    if st.button("🔍 Analyze Scan"):

        with st.spinner("🧠 AI is analyzing the scan..."):
            label, confidence = predict(image)

        # LOW CONFIDENCE
        if label is None:
            st.error(
                "❌ Unable to confidently analyze this image.\n\n"
                "Please upload a clear MRI brain scan."
            )
            st.stop()

        # RESULTS
        st.success(f"🧪 Prediction Result: **{label}**")

        st.progress(int(confidence * 100))
        st.write(f"📊 Confidence Level: **{confidence * 100:.2f}%**")

        if label != "Non Demented":
            st.warning(
                "⚠ This result is not a medical diagnosis. "
                "Please consult a healthcare professional."
            )
        else:
            st.success("✅ No signs of dementia detected.")

st.divider()

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown(
"""
<p class="footer">
AI-Based Dementia Prediction using MRI Scans | Deep Learning (ResNet-18) | Streamlit Web Application
</p>
""",
unsafe_allow_html=True
)
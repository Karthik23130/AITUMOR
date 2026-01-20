import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from datetime import datetime
import uuid
import io

# Firebase
from firebase_db import save_scan_result

# Import custom modules
from model_loader import ModelLoader
from report_generator import generate_report

@st.cache_resource
def load_models():
    return ModelLoader()

model_loader = load_models()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

st.set_page_config(
    page_title="Brain Tumor Detection AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1e3a8a;
    text-align: center;
    margin-bottom: 2rem;
}
.stButton>button {
    background-color: #3b82f6;
    color: white;
    font-size: 1.1rem;
    padding: 0.5rem 2rem;
    border-radius: 0.5rem;
}
.result-box {
    background-color: #f0f9ff;
    padding: 1.5rem;
    border-radius: 0.5rem;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🧠 Brain Tumor Detection AI</h1>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "📜 History", "📊 Statistics"])

with tab1:
    st.header("Upload MRI Scan")

    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader(
            "Choose an MRI image...",
            type=['png', 'jpg', 'jpeg']
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded MRI Scan", use_container_width=True)

            st.subheader("Patient Information (Optional)")
            patient_name = st.text_input("Patient Name")
            patient_age = st.number_input("Age", min_value=0, max_value=120, value=0)
            patient_gender = st.selectbox("Gender", ["Male", "Female", "Other"])

    with col2:
        if uploaded_file:
            if st.button("🔬 Analyze Scan", use_container_width=True):
                with st.spinner("Analyzing MRI scan..."):

                    scan_id = str(uuid.uuid4())  # ✅ FIX

                    img_tensor = transform(image).unsqueeze(0)

                    tumor_type = model_loader.predict_classification(img_tensor)
                    mask = model_loader.predict_segmentation(img_tensor)

                    img_cv = cv2.cvtColor(
                        np.array(image.resize((224, 224))), cv2.COLOR_RGB2BGR
                    )

                    mask_uint8 = (mask * 255).astype(np.uint8)
                    heatmap = np.zeros_like(img_cv)
                    heatmap[:, :, 2] = mask_uint8

                    overlayed = cv2.addWeighted(img_cv, 0.7, heatmap, 0.3, 0)
                    overlayed_rgb = cv2.cvtColor(overlayed, cv2.COLOR_BGR2RGB)

                    tumor_size = int(np.sum(mask))

                    # ✅ Save to Firebase
                    save_scan_result(scan_id, tumor_type, tumor_size)

                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.subheader("📋 Analysis Results")
                    st.metric("Detected Tumor Type", tumor_type)
                    st.metric("Tumor Size (pixels)", tumor_size)

                    if tumor_type != "No Tumor":
                        risk = "High Risk" if tumor_size > 1000 else "Low Risk"
                        color = "red" if tumor_size > 1000 else "green"
                        st.markdown(
                            f"**Risk Assessment:** <span style='color:{color}'>{risk}</span>",
                            unsafe_allow_html=True
                        )

                    st.markdown('</div>', unsafe_allow_html=True)

                    st.image(
                        overlayed_rgb,
                        caption="Segmented Tumor Region",
                        use_container_width=True
                    )

                    if st.button("📄 Generate PDF Report"):
                        with st.spinner("Generating report..."):

                            temp_original = f"/tmp/{scan_id}_original.jpg"
                            temp_segmented = f"/tmp/{scan_id}_segmented.jpg"
                            report_path = f"/tmp/report_{scan_id}.pdf"

                            image.save(temp_original)
                            Image.fromarray(overlayed_rgb).save(temp_segmented)

                            generate_report(
                                patient_id=scan_id[:8],
                                classification=tumor_type,
                                tumor_size=tumor_size,
                                original_img_path=temp_original,
                                segmented_img_path=temp_segmented,
                                output_path=report_path
                            )

                            with open(report_path, "rb") as f:
                                st.download_button(
                                    "📥 Download Report",
                                    f,
                                    file_name=f"brain_tumor_report_{scan_id[:8]}.pdf",
                                    mime="application/pdf"
                                )

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280;'>
<p>⚠️ AI-assisted tool. Consult medical professionals.</p>
<p>© 2026 Brain Tumor Detection AI</p>
</div>
""", unsafe_allow_html=True)

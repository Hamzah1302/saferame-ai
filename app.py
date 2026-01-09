import streamlit as st
import io
import pandas as pd
from utils.image_utils import load_image, pil_to_cv2, cv2_to_pil
from protection.pipeline import ProtectionPipeline

st.set_page_config(page_title="SafeFrame AI", page_icon="", layout="wide")

@st.cache_resource
def get_pipeline():
    return ProtectionPipeline()

pipeline = get_pipeline()

st.title(" SafeFrame AI: Adversarial Protection System")
st.markdown("Implementasi proteksi citra menggunakan **Fast Gradient Sign Method (FGSM)** dan **Semantic Segmentation**.")

# --- Sidebar ---
st.sidebar.header(" Control Panel")
intensity = st.sidebar.slider("Attack Strength (Epsilon)", 1, 10, 3)

uploaded_file = st.file_uploader("Upload Foto Target", type=["jpg", "png"])

if uploaded_file:
    original_pil = load_image(uploaded_file)
    original_cv = pil_to_cv2(original_pil)
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(original_pil, caption="Original Image", use_container_width=True)

    if st.sidebar.button(" RUN PROTECTION", type="primary"):
        with st.spinner("Mengalkulasi gradien dan generate adversarial noise..."):
            
            # Run Pipeline
            protected_cv, mask, metrics = pipeline.run(original_cv, intensity=intensity)
            protected_pil = cv2_to_pil(protected_cv)
            
            with col2:
                st.image(protected_pil, caption=f"Protected Image (Epsilon: {intensity/100})", use_container_width=True)

            # --- Evaluation Section ---
            st.divider()
            st.subheader(" Laporan Evaluasi Teknis")
            
            m1, m2, m3 = st.columns(3)
            
            with m1:
                st.metric("Visual Similarity (SSIM)", 
                          value=metrics['ssim'], 
                          help="Skor 1.0 berarti identik. Target kita > 0.90 agar tidak terlihat mata manusia.")
                
            with m2:
                delta = metrics['new_conf'] - metrics['orig_conf']
                st.metric("AI Confidence (Target Class)", 
                          value=f"{metrics['new_conf']}%", 
                          delta=f"{delta:.2f}%",
                          delta_color="inverse", # Hijau kalau turun (bagus)
                          help="Seberapa yakin AI mengenali objek ini setelah diserang.")
            
            with m3:
                status = " SUKSES" if metrics['new_conf'] < 50 else "⚠️ LEMAH"
                st.metric("Status Proteksi", status)

            # Penjelasan untuk Dosen/User
            st.info(f"""
            **Analisis:**
            Sebelum diproteksi, AI mengenali objek (Class ID: {metrics['class_id']}) dengan keyakinan **{metrics['orig_conf']}%**.
            Setelah ditambahkan noise FGSM, keyakinan AI turun menjadi **{metrics['new_conf']}%**.
            Visual tetap terjaga dengan skor SSIM **{metrics['ssim']}**.
            """)

            # Download
            buf = io.BytesIO()
            protected_pil.save(buf, format="PNG")
            st.download_button(" Download Result", buf.getvalue(), "protected_fgsm.png", "image/png")
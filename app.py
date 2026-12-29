
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
from collections import Counter
import pandas as pd
import time

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Motorcycle Helmet Detection",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F5F7FB;
}

.block-container {
    max-width: 1150px;
    padding-top: 1.5rem;
}

.main-title {
    text-align: center;
    color: #172554;
    font-size: 32px;
    font-weight: 800;
}

.subtitle {
    text-align: center;
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #E2E8F0;
}

.metric-value {
    color: #4F46E5;
    font-size: 28px;
    font-weight: 800;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
}

.section-title {
    color: #172554;
    font-weight: 700;
    font-size: 19px;
}

div.stButton > button {
    background-color: #4F46E5;
    color: white;
    border-radius: 9px;
    border: none;
    height: 45px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #3730A3;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD YOLOv9t MODEL
# ==========================================

MODEL_PATH = Path(__file__).parent / "best.pt"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("best.pt model file not found.")
    return YOLO(str(MODEL_PATH))

# ==========================================
# 4. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🏍️ Motorcycle Helmet Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Road Safety and Helmet Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================
# 5. MODEL INFORMATION
# ==========================================

st.markdown(
    '<div class="metric-card">'
    '<span style="color:#64748B;">SELECTED MODEL</span><br>'
    '<span style="font-size:23px;color:#4F46E5;'
    'font-weight:800;">YOLOv9t</span>'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

# ==========================================
# 6. DETECTION SETTINGS
# ==========================================

left, right = st.columns([1, 2])

with left:
    st.markdown('<p class="section-title">⚙️ Detection Settings</p>',
                unsafe_allow_html=True)

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    uploaded_file = st.file_uploader(
        "Upload Motorcycle Image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    run_detection = st.button(
        "🔍 Run Detection",
        use_container_width=True
    )

with right:
    st.markdown('<p class="section-title">📊 Model Information</p>',
                unsafe_allow_html=True)

    st.info("""
    **YOLOv9t – Selected Model**

    - Object Detection
    - Three detection classes
    - BikeWithRider
    - NoHelmet
    - Helmet
    """)

# ==========================================
# 7. IMAGE DETECTION
# ==========================================

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    st.markdown("---")
    st.markdown(
        '<p class="section-title">🔎 Live Image Detection</p>',
        unsafe_allow_html=True
    )

    if run_detection:

        try:
            model = load_model()

            with st.spinner("Analyzing image..."):

                start_time = time.time()

                results = model.predict(
                    source=original_image,
                    conf=confidence,
                    verbose=False
                )

                inference_time = time.time() - start_time

                result = results[0]

                # Convert annotated image from BGR to RGB
                annotated_image = result.plot()[:, :, ::-1]

                detections = []

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    score = float(box.conf[0])

                    detections.append({
                        "Class": class_name,
                        "Confidence": f"{score * 100:.2f}%"
                    })

            st.success("Detection completed successfully!")

            # ==================================
            # 8. DISPLAY IMAGES
            # ==================================

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Original Image**")
                st.image(
                    original_image,
                    use_container_width=True
                )

            with col2:
                st.markdown("**Detection Results**")
                st.image(
                    annotated_image,
                    use_container_width=True
                )

            # ==================================
            # 9. DETECTION SUMMARY
            # ==================================

            st.markdown("---")

            st.markdown(
                '<p class="section-title">📈 Detection Summary</p>',
                unsafe_allow_html=True
            )

            counts = Counter(
                item["Class"] for item in detections
            )

            total = len(detections)

            helmet_count = counts.get("Helmet", 0)
            nohelmet_count = counts.get("NoHelmet", 0)
            bike_count = counts.get("BikeWithRider", 0)

            m1, m2, m3, m4 = st.columns(4)

            metrics = [
                ("Total Detections", total),
                ("Bike With Rider", bike_count),
                ("Helmet", helmet_count),
                ("No Helmet", nohelmet_count)
            ]

            for col, (label, value) in zip(
                [m1, m2, m3, m4], metrics
            ):
                with col:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-value">{value}</div>
                            <div class="metric-label">{label}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.write("")

            if total > 0:
                st.markdown("**Individual Detection Results**")

                detection_df = pd.DataFrame(detections)

                st.dataframe(
                    detection_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.warning("No objects detected in this image.")

            st.caption(
                f"Inference time: {inference_time:.3f} seconds"
            )

            # ==================================
            # 10. DOWNLOAD RESULT
            # ==================================

            st.download_button(
                label="⬇️ Download Detection Image",
                data=Image.fromarray(
                    annotated_image
                ).convert("RGB").save(
                    output := __import__("io").BytesIO(),
                    format="PNG"
                ) or output.getvalue(),
                file_name="helmet_detection_result.png",
                mime="image/png",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Detection error: {e}")

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#64748B;padding:12px;">
    <b>Motorcycle Helmet Detection System</b><br>
    AI-Based Road Safety Project | YOLOv9t
</div>
""", unsafe_allow_html=True)

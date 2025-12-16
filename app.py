# app.py

import streamlit as st
import os
from video_processor import process_video

st.set_page_config(page_title="Smart Traffic Violation Detector", layout="centered")
st.title("🚦 Smart Traffic Violation Detection System")

st.markdown("""
Upload a traffic video to automatically detect:
- 🪖 Helmet violations  
- 🧍‍♂️ Triple riding  
- 🚦 Wrong lane  
- 📛 License plate numbers
""")

uploaded_file = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    st.video(uploaded_file)

    if "cancel_processing" not in st.session_state:
        st.session_state.cancel_processing = False

    if st.button("🔍 Process Video"):
        with st.spinner("Analyzing the video..."):
            # Reset cancel state
            st.session_state.cancel_processing = False
            # Save uploaded file temporarily
            input_path = os.path.join("temp", uploaded_file.name)
            os.makedirs("temp", exist_ok=True)
            with open(input_path, "wb") as f:
                f.write(uploaded_file.read())

            # Columns for progress and cancel
            col1, col2 = st.columns([5, 1])
            progress_bar = col1.progress(0.0, text="🔍 Analyzing the video...")
            cancel_button = col2.button("❌ Cancel")

            # Define the callback to update it
            def update_progress(val):
                if st.session_state.cancel_processing:
                    raise RuntimeError("⚠️ Processing canceled by user.")
                progress_bar.progress(val, text=f"🔍 Analyzing the video... {int(val * 100)}%")

            if cancel_button:
                st.session_state.cancel_processing = True

            # Process video and get image paths and OCR text
            # saved_images, license_texts = process_video(input_path)
            saved_images, license_texts, csv_path = process_video(input_path, progress_callback=update_progress)


            st.success("✅ Processing complete!")

            # Display all images and their corresponding OCR outputs
            st.markdown("## 📸 Detected Violations and OCR Results")

            for img_path, text in license_texts:
                st.image(img_path, caption=os.path.basename(img_path), use_column_width=True)
                if text.strip():
                    st.markdown("**📛 Detected License Plate:**")
                    st.code(text)
                else:
                    st.markdown("_No license plate text detected._")
            
            # Download button for CSV
            with open(csv_path, "rb") as f:
                st.download_button(
                    label="📥 Download Violation Report CSV",
                    data=f,
                    file_name="violation_report.csv",
                    mime="text/csv"
                )
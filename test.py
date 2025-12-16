# test.py

from paddleocr import PaddleOCR
import cv2
import os
from paddle.fluid.libpaddle import AnalysisConfig
print(hasattr(AnalysisConfig(), "set_optimization_level"))


# === Set your test image path ===
img_path = r"C:\Users\HP\OneDrive\Pictures\Screenshots\Screenshot 2025-07-19 002834.png"

# Check if image exists
if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found: {img_path}")

# Initialize PaddleOCR
ocr = PaddleOCR(lang='en')  # You can use 'en|hi' if multilingual

# Read and preprocess the image
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Run OCR
results = ocr.ocr(img_rgb)

# Display results
if not results[0]:
    print("❌ No text detected.")
else:
    for line in results[0]:  # results[0] is the list of detected boxes and texts
        text = line[1][0]
        conf = line[1][1]
        print(f"✅ Detected: {text}, Confidence: {conf:.2f}")

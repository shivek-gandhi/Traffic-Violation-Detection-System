# video_processor.py
import os
from PIL import Image, ImageDraw
import cv2
from datetime import datetime, timezone, timedelta
import requests
import json
from tqdm import tqdm
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient, InferenceConfiguration
from super_image import DrlnModel, ImageLoader
import warnings
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
# import pytesseract

# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe' 
# from paddleocr import PaddleOCR
import easyocr
import streamlit as st
easyocr_reader = easyocr.Reader(['en'], gpu=True)

# if "ocr_engine" not in st.session_state:
#     from paddleocr import PaddleOCR
#     st.session_state.ocr_engine = PaddleOCR(use_angle_cls=True, lang='en')

# ocr_engine = st.session_state.ocr_engine


warnings.filterwarnings('ignore')
load_dotenv()  # Load API keys from .env file

# Check required API keys
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
OCR_SPACE_API = os.getenv("OCR_SPACE_API")

if not ROBOFLOW_API_KEY or not OCR_SPACE_API:
    raise ValueError("ROBOFLOW_API_KEY and OCR_SPACE_API must be set in the .env file.")

# Functions
def upscale_image(image_path, scale):
    image = Image.open(image_path)
    image_name = os.path.splitext(image_path)[0]
    model = DrlnModel.from_pretrained('eugenesiow/drln', scale=scale)
    inputs = ImageLoader.load_image(image)
    preds = model(inputs)
    ImageLoader.save_image(preds, f'{image_name}_{scale}x.png')

def ocr_space_file(filename, overlay, api_key, language):
    payload = {
        'isOverlayRequired': overlay,
        'apikey': api_key,
        'language': language,
        'OCREngine': 2,
    }
    with open(filename, 'rb') as f:
        r = requests.post('https://api.ocr.space/parse/image', files={filename: f}, data=payload)
    data = json.loads(r.content.decode())
    if len(data["ParsedResults"]) == 0:
        return ""
    return data["ParsedResults"][0]["ParsedText"].replace('\n', '').replace('\\n', '').strip()

def draw_detections(p1, p2, p3, img):
    class_colors = {
        'helmet': 'blue',
        'motorcyclist': 'green',
        'license_plate': 'red',
        'face': 'darkmagenta',
        'front': 'darkgoldenrod',
        'rear': 'darkorchid'
    }
    draw = ImageDraw.Draw(img)
    preds = {'predictions': p1['predictions'] + p2['predictions'] + p3['predictions']}

    for prediction in preds['predictions']:
        x, y, width, height = prediction['x'], prediction['y'], prediction['width'], prediction['height']
        x1, y1 = x - width / 2, y - height / 2
        x2, y2 = x + width / 2, y + height / 2
        class_name = prediction['class']
        confidence = prediction['confidence']
        label_color = class_colors.get(class_name, 'black')

        if class_name == 'motorcyclist':
            draw.rectangle([x1, y1, x2, y1+14], fill=label_color)
            label_pos = (x1+5, y1+2)
        else:
            draw.rectangle([x1, y1-14, x2, y1], fill=label_color)
            label_pos = (x1+5, y1-12)

        draw.rectangle([x1, y1, x2, y2], outline=label_color, width=2)
        draw.text(label_pos, f"{class_name} ({confidence:.2f})", fill='white')
    return img

def local_ocr_paddle(image_path):
    try:
        from paddleocr import PaddleOCR
        import numpy as np
        ocr_engine = PaddleOCR(use_angle_cls=True, lang='en')
        
        img = Image.open(image_path).convert("RGB")
        img_array = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        results = ocr_engine.ocr(img_array, cls=True)
        
        if not results or not results[0]:
            print(f"❌ No text found in {image_path}")
            return ""
        
        texts = [line[1][0] for line in results[0]]
        print(f"✅ OCR result for {image_path}: {texts}")
        return " ".join(texts).strip()
    except Exception as e:
        print(f"PaddleOCR failed on {image_path}: {e}")
        return ""

def local_ocr_easyocr(image_path):
    try:
        # reader = easyocr.Reader(['en'], gpu=True)
        results = reader.readtext(image_path)

        if not results:
            print(f"❌ No text found in {image_path}")
            return ""

        texts = [text for _, text, _ in results]
        print(f"✅ OCR result for {image_path}: {texts}")
        return " ".join(texts).strip()
    except Exception as e:
        print(f"EasyOCR failed on {image_path}: {e}")
        return ""

def infer_model(client, model_id, image_path):
    return client.infer(image_path, model_id=model_id)

def ocr_plate_image(image_path):
    try:
        results = easyocr_reader.readtext(image_path)
        texts = [text for _, text, _ in results]
        return " ".join(texts).strip()
    except Exception as e:
        print(f"EasyOCR failed on {image_path}: {e}")
        return ""

def process_video(video_path, progress_callback=None):
    license_texts = []
    saved_images = []
    plate_texts = {}
    ocr_futures = []
    ocr_image_paths = []
    ocr_executor = ThreadPoolExecutor(max_workers=4)  # You can adjust the number of workers based on your GPU capability

    clients = [InferenceHTTPClient("https://detect.roboflow.com", api_key=ROBOFLOW_API_KEY) for _ in range(3)]
    thresholds = [(0.4, 0.4), (0.4, 0.3), (0.1, 0.1)]
    for client, (conf, iou) in zip(clients, thresholds):
        client.configure(InferenceConfiguration(confidence_threshold=conf, iou_threshold=iou))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Couldn't open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    IST = timezone(timedelta(hours=5, minutes=30))
    timestamp = datetime.now(IST).strftime("%H-%M-%S") 
    current_date = datetime.now(IST).strftime("%d-%m-%Y")
    folder_path = os.path.join(os.getcwd(), f"Violations/{current_date}/{timestamp}")
    os.makedirs(folder_path, exist_ok=True)

    for frame_number in tqdm(range(0, total_frames, 180), desc="Processing frames", file=sys.stdout):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            break
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        temp_dir = os.path.join("temp", "frames")
        os.makedirs(temp_dir, exist_ok=True)
        temp = os.path.join(temp_dir, f"temp_frame_{frame_number}.jpg")

        pil.save(temp)

        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [
                    executor.submit(infer_model, clients[0], "helmet-detection-and-number-plate-detection-gqppa-clsv9/1", temp),
                    executor.submit(infer_model, clients[1], "face-detection-mik1i-nczuu/1", temp),
                    executor.submit(infer_model, clients[2], "two-wheeler-lane-detection-wv9uf/1", temp),
                ]
                r1, r2, r3 = [f.result() for f in futures]

        except Exception as e:
            print(f"Frame {frame_number} inference error:", e)
            os.remove(temp)
            continue

        # Check for violation — e.g., absence of helmet or multiple persons (triple riding)
        violation_detected = any(pred['class'] in ['face', 'rear', 'front'] for pred in r2['predictions']) or \
                             len([p for p in r1['predictions'] if p['class'] == 'motorcyclist']) >= 3

        if violation_detected:
            # Draw boxes and save image
            img_boxes = draw_detections(r1, r2, r3, pil)
            out_path = os.path.join(folder_path, f"frame_{frame_number}.jpg")
            img_boxes.save(out_path)
            saved_images.append(out_path)

            # OCR only on license plates
            for pred in r1["predictions"]:
                if pred["class"] == "license_plate":
                    x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
                    pad_w = int(w * 0.15)
                    pad_h = int(h * 0.15)

                    left = max(int(x - w / 2) - pad_w, 0)
                    top = max(int(y - h / 2) - pad_h, 0)
                    right = int(x + w / 2) + pad_w
                    bottom = int(y + h / 2) + pad_h
                    plate_crop = pil.crop((left, top, right, bottom))
                    plate_path = os.path.join(folder_path, f"plate_{frame_number}.jpg")
                    plate_crop.save(plate_path)
                    ocr_futures.append(ocr_executor.submit(ocr_plate_image, plate_path))
                    ocr_image_paths.append(plate_path)



        if progress_callback:
            progress_callback(frame_number / total_frames)
    
    cap.release()

    ocr_executor.shutdown(wait=True)

    # Optional: save a CSV report if needed
    csv_path = os.path.join(folder_path, "violation_report.csv")
    with open(csv_path, "w", encoding='utf-8') as f:
        f.write("Image,License Plate\n")
        for img_path, plate_text in license_texts:
            f.write(f"{img_path},{plate_text}\n")


    license_texts = list(zip(ocr_image_paths, [f.result() for f in ocr_futures]))

    return saved_images, license_texts, csv_path

# def process_video(video_path):
#     license_texts = []
#     saved_images = []
#     plate_texts = {}


#     clients = [InferenceHTTPClient("https://detect.roboflow.com", api_key=ROBOFLOW_API_KEY) for _ in range(3)]
#     thresholds = [(0.4,0.4), (0.4,0.3), (0.1,0.1)]
#     for client, (conf, iou) in zip(clients, thresholds):
#         client.configure(InferenceConfiguration(confidence_threshold=conf, iou_threshold=iou))

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"Couldn't open video: {video_path}")

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     IST = timezone(timedelta(hours=5, minutes=30))  # India Standard Time
#     current_date = datetime.now(IST).strftime("%d-%m-%Y")
#     folder_path = os.path.join(os.getcwd(), f"Violations/{current_date}")
#     os.makedirs(folder_path, exist_ok=True)

    

#     for frame_number in tqdm(range(0, total_frames, 180), desc="Processing frames"):
#         cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
#         ret, frame = cap.read()
#         if not ret:
#             break
#         pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#         temp = f"temp_frame_{frame_number}.jpg"
#         pil.save(temp)

#         try:
#             r1 = clients[0].infer(temp, model_id="helmet-detection-and-number-plate-detection-gqppa-clsv9/1")
#             r2 = clients[1].infer(temp, model_id="face-detection-mik1i-nczuu/1")
#             r3 = clients[2].infer(temp, model_id="two-wheeler-lane-detection-wv9uf/1")
#         except Exception as e:
#             print(f"Frame {frame_number} inference error:", e)
#             os.remove(temp)
#             continue

#         # OCR for license plates
#         license_plates = [pred for pred in r1['predictions'] if pred['class'] == 'license_plate']
#         frame_plate_texts = []

#         for i, plate in enumerate(license_plates):
#             x, y, w, h = plate['x'], plate['y'], plate['width'], plate['height']
#             x1, y1 = int(x - w / 2), int(y - h / 2)
#             x2, y2 = int(x + w / 2), int(y + h / 2)
#             cropped_plate = pil.crop((x1, y1, x2, y2))
#             cropped_path = f"plate_crop_{frame_number}_{i}.jpg"
#             cropped_plate.save(cropped_path)

#             try:
#                 text = ocr_space_file(cropped_path, overlay=False, api_key=OCR_SPACE_API, language='eng')
#                 if text:
#                     frame_plate_texts.append(text)
#             except Exception as e:
#                 print(f"OCR error on frame {frame_number}: {e}")
#             finally:
#                 os.remove(cropped_path)

#         # img_boxes = draw_detections(r1, r2, r3, pil)
#         # out_path = os.path.join(folder_path, f"frame_{frame_number}.jpg")
#         # img_boxes.save(out_path)
#         # saved_images.append(out_path)
#         # Draw detections
#         img_boxes = draw_detections(r1, r2, r3, pil)

#         # Save frame image
#         out_path = os.path.join(folder_path, f"frame_{frame_number}.jpg")
#         img_boxes.save(out_path)
#         saved_images.append(out_path)

#         # --- Plate Detection ---
#         for pred in r1["predictions"]:
#             if pred["class"] == "license_plate":
#                 x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
#                 left = int(x - w / 2)
#                 top = int(y - h / 2)
#                 right = int(x + w / 2)
#                 bottom = int(y + h / 2)
#                 plate_crop = pil.crop((left, top, right, bottom))
#                 plate_path = os.path.join(folder_path, f"plate_{frame_number}.jpg")
#                 plate_crop.save(plate_path)
#                 text = local_ocr(plate_path)
#                 license_texts.append((plate_path, text))

#                 plate_texts[out_path] = frame_plate_texts
        
#         os.remove(temp)

#     cap.release()

#     import csv

#     csv_path = os.path.join(folder_path, "violation_report.csv")
#     with open(csv_path, mode='w', newline='') as csv_file:
#         writer = csv.writer(csv_file)
#         writer.writerow(["Image", "Detected License Plate"])
#         for img_path, text in license_texts:
#             writer.writerow([os.path.basename(img_path), text])

#     return saved_images, license_texts, csv_path


# def process_video(video_path):
#     clients = [InferenceHTTPClient("https://detect.roboflow.com", api_key=ROBOFLOW_API_KEY) for _ in range(3)]
#     thresholds = [(0.4,0.4), (0.4,0.3), (0.1,0.1)]
#     for client, (conf, iou) in zip(clients, thresholds):
#         client.configure(InferenceConfiguration(confidence_threshold=conf, iou_threshold=iou))

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"Couldn't open video: {video_path}")

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     current_date = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=5, minutes=30))).strftime("%d-%m-%Y")
#     folder_path = os.path.join(os.getcwd(), f"Violations/{current_date}")
#     os.makedirs(folder_path, exist_ok=True)

#     saved_images = []

#     for frame_number in tqdm(range(0, total_frames, 180), desc="Processing frames"):
#         cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
#         ret, frame = cap.read()
#         if not ret:
#             break
#         pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#         temp = f"temp_frame_{frame_number}.jpg"
#         pil.save(temp)

#         try:
#             r1 = clients[0].infer(temp, model_id="helmet-detection-and-number-plate-detection-gqppa-clsv9/1")
#             r2 = clients[1].infer(temp, model_id="face-detection-mik1i-nczuu/1")
#             r3 = clients[2].infer(temp, model_id="two-wheeler-lane-detection-wv9uf/1")
#         except Exception as e:
#             print(f"Frame {frame_number} inference error:", e)
#             os.remove(temp)
#             continue

#         img_boxes = draw_detections(r1, r2, r3, pil)
#         out_path = os.path.join(folder_path, f"frame_{frame_number}.jpg")
#         img_boxes.save(out_path)
#         saved_images.append(out_path)
#         os.remove(temp)

#     cap.release()
#     return saved_images  # <-- for Streamlit UI to display results


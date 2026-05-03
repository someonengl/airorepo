import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
from google.colab.patches import cv2_imshow
from google.colab import files
import os

# 1. INITIALIZE MODELS
reader = easyocr.Reader(['en'])

# Path from your successful training session
model_path = '/content/runs/detect/train-2/weights/best.pt'
if not os.path.exists(model_path):
    print("❌ Model file not found. Please check your path!")
else:
    model = YOLO(model_path)

def professional_clean(img):
    #
    return img

# --- In your main loop ---
# We update the OCR call to be more flexible since we aren't cropping the AZ anymore
ocr_result = reader.readtext(processed_plate, 
                             detail=0, 
                             paragraph=False,
                             allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ- ')

if ocr_result:
    # Clean the string but keep it smart
    full_text = "".join(ocr_result).upper()
    # If the OCR picks up the 'AZ' at the start, we can keep it or filter it
    print(f"🚀 DETECTED PLATE: {full_text}")

# 2. UPLOAD AND PROCESS
print("📤 Upload your license plate photo:")
uploaded = files.upload()

for filename in uploaded.keys():
    img = cv2.imread(filename)

    # Run YOLO detection
    results = model.predict(source=filename, conf=0.2)

    found_any = False
    for r in results:
        for box in r.boxes:
            found_any = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop with padding
            plate_crop = img[max(0, y1-5):min(img.shape[0], y2+5),
                             max(0, x1-5):min(img.shape[1], x2+5)]

            # Apply the professional cleaning steps
            processed_plate = professional_clean(plate_crop)

            # 3. RUN OCR (This is the only place this code needs to be)
            ocr_result = reader.readtext(processed_plate,
                                         detail=0,
                                         paragraph=False, 
                                         allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ- ')

            print("\n" + "="*30)
            if ocr_result:
                # Join results and clean up extra characters
                final_text = "".join(ocr_result).replace(" ", "").replace("-", "").upper()
                print(f"🚀 DETECTED PLATE: {final_text}")
            else:
                print("❌ Detected plate area but could not read text.")

            print("Optimized Crop for OCR:")
            cv2_imshow(processed_plate)
            print("Original Detection:")
            cv2_imshow(r.plot())
            print("="*30 + "\n")

    if not found_any:
        print("❌ YOLO could not find a license plate in this image.")
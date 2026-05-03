import os
import cv2
import easyocr
from ultralytics import YOLO

# ======================================================
# CONFIGURATION
# ======================================================
TARGET_FOLDER = "train"        # Folder containing your images
NUM_TO_RENAME = 10             # Customize: How many files to rename?
MODEL_PATH = "best.pt"         # Path to your trained weights
# ======================================================

def get_plate_text(model, reader, image_path):
    """
    Runs YOLO detection and EasyOCR on an image to extract license plate text.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # Run YOLO detection
    # conf=0.2 matches your detect.py setting
    results = model.predict(source=image_path, conf=0.2, verbose=False)

    for r in results:
        for box in r.boxes:
            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop the plate with a small padding (as in detect.py)
            plate_crop = img[max(0, y1-5):min(img.shape[0], y2+5),
                             max(0, x1-5):min(img.shape[1], x2+5)]

            if plate_crop.size == 0:
                continue

            # Run OCR on the cropped plate
            ocr_result = reader.readtext(plate_crop, 
                                         detail=0, 
                                         paragraph=False,
                                         allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ- ')

            if ocr_result:
                # Clean text: remove spaces/hyphens and uppercase
                final_text = "".join(ocr_result).replace(" ", "").replace("-", "").upper()
                return final_text
    
    return None

def main():
    # 1. Validation
    if not os.path.exists(TARGET_FOLDER):
        print(f"❌ Error: Folder '{TARGET_FOLDER}' not found.")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model file '{MODEL_PATH}' not found. Please check the path.")
        return

    # 2. Initialize Models
    print("🚀 Loading OCR Reader and YOLO Model...")
    reader = easyocr.Reader(['en'])
    model = YOLO(MODEL_PATH)

    # 3. Get list of images
    valid_exts = ('.png', '.jpg', '.jpeg', '.webp')
    files = [f for f in os.listdir(TARGET_FOLDER) if f.lower().endswith(valid_exts)]
    files.sort() # Ensure we process files in order

    to_process = files[:NUM_TO_RENAME]
    print(f"📸 Found {len(files)} images. Processing the first {len(to_process)}...")

    # 4. Processing Loop
    success_count = 0
    for filename in to_process:
        old_path = os.path.join(TARGET_FOLDER, filename)
        
        print(f"🔍 Processing: {filename}...", end=" ", flush=True)
        detected_text = get_plate_text(model, reader, old_path)
        
        if detected_text:
            # Clean up the text for valid filename (remove characters that might be invalid)
            # though our allowlist already limits it to safe characters.
            new_name = f"{detected_text}.png"
            new_path = os.path.join(TARGET_FOLDER, new_name)

            # Check if name already exists (avoid overwriting)
            if os.path.exists(new_path) and old_path != new_path:
                count = 1
                while os.path.exists(os.path.join(TARGET_FOLDER, f"{detected_text}_{count}.png")):
                    count += 1
                new_name = f"{detected_text}_{count}.png"
                new_path = os.path.join(TARGET_FOLDER, new_name)

            try:
                os.rename(old_path, new_path)
                print(f"✅ Renamed to {new_name}")
                success_count += 1
            except Exception as e:
                print(f"❌ Rename Failed: {e}")
        else:
            print("⚠️ Skip: No text detected.")

    print(f"\n✨ Task Complete! Successfully renamed {success_count} files.")

if __name__ == "__main__":
    main()

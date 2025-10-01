import torch
from torchvision import transforms
from PIL import Image
import os
import csv
import time
from datetime import datetime
import numpy as np

# --- Configuration ---
# You need to ensure these paths and settings are correct for your environment
scripted_model_path = "/Users/raghavan/Desktop/intern project/try1/src/scrap_classifier_scripted.pt"
# The class names MUST be in alphabetical order as PyTorch's ImageFolder sorts them
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
CONFIDENCE_THRESHOLD = 0.95 # Threshold for flagging low confidence
CSV_OUTPUT_FILE = "conveyor_results.csv"

# Directory to simulate the conveyor belt from (using the validation set)
# IMPORTANT: Update this path to your actual 'val' directory!
IMAGE_FOLDER = "/Users/raghavan/Desktop/intern project/try1/waste_split/val" 
# You can adjust the simulation speed if needed (delay between 'frames')
FRAME_INTERVAL_SECONDS = 0.1 

# --- Image Transformation ---
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Core Classification Function (Reused from Stage 3) ---
def classify_image(image_full_path, model, transform):
    """Loads, preprocesses, and classifies a single image."""
    try:
        image = Image.open(image_full_path).convert('RGB')
    except Exception as e:
        # Handle cases where the file might be corrupted or non-image
        print(f"Error loading {image_full_path}: {e}")
        return None, None
    
    input_tensor = transform(image)
    input_batch = input_tensor.unsqueeze(0)

    with torch.no_grad():
        output = model(input_batch)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    confidence, predicted_index = torch.max(probabilities, 0)

    predicted_class = class_names[predicted_index.item()]
    confidence_value = confidence.item()

    return predicted_class, confidence_value

# --- Stage 4: Simulated Real-Time Loop ---
def run_conveyor_simulation(model):
    """
    Simulates a conveyor belt by looping through all images in a directory,
    classifying them, and logging the results.
    """
    
    # 1. Setup CSV output
    with open(CSV_OUTPUT_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write header row
        writer.writerow(['Timestamp', 'Image_File', 'Predicted_Class', 'Confidence', 'Low_Confidence_Flag'])
        
        print("\n--- Starting Conveyor Belt Simulation ---")
        print(f"Processing images from: {IMAGE_FOLDER}")
        print(f"Results are being logged to: {CSV_OUTPUT_FILE}")
        
        # 2. Collect all image paths from the subdirectories (e.g., 'val/glass', 'val/paper')
        image_files = []
        for root, _, files in os.walk(IMAGE_FOLDER):
            for file_name in files:
                # Basic check for image files and ignore system files
                if file_name.lower().endswith(('.jpg', '.jpeg', '.png')) and not file_name.startswith('.'):
                    image_files.append(os.path.join(root, file_name))

        total_images = len(image_files)
        if total_images == 0:
            print("❌ No images found in the IMAGE_FOLDER. Check the path configuration.")
            return

        # 3. Process images one by one (Simulated Frame Capture)
        for i, full_path in enumerate(image_files):
            file_name = os.path.basename(full_path)
            
            # Simulate frame capture interval
            time.sleep(FRAME_INTERVAL_SECONDS)
            
            # CLASSIFY
            predicted_class, confidence = classify_image(full_path, model, inference_transform)
            
            if predicted_class is None:
                continue # Skip if classification failed (e.g., file error)

            # Check for low confidence flag
            low_conf_flag = confidence < CONFIDENCE_THRESHOLD
            
            # Get current time for logging
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

            # 4. Log output to console
            log_message = (
                f"[T={timestamp}] | Frame {i+1}/{total_images} | "
                f"File: {file_name} | Pred: {predicted_class} | Conf: {confidence:.4f}"
            )
            
            # PRINT CONFIDENCE THRESHOLD FLAG
            if low_conf_flag:
                log_message += " ⚠️ LOW CONFIDENCE FLAG"
            
            print(log_message)

            # 5. Store in result CSV
            writer.writerow([
                timestamp, 
                file_name, 
                predicted_class, 
                f"{confidence:.4f}", 
                "YES" if low_conf_flag else "NO"
            ])
            
        print("\n--- Simulation Complete ---")
        print(f"Processed {total_images} frames. Results saved to {CSV_OUTPUT_FILE}")


if __name__ == "__main__":
    # 1. Load the TorchScript model
    try:
        scripted_model = torch.jit.load(scripted_model_path)
        scripted_model.eval()
        print(f"✅ Loaded TorchScript model: {scripted_model_path}")
    except Exception as e:
        print(f"❌ Error loading scripted model: {e}")
        print("Please ensure you ran the model conversion step (Stage 3A) correctly.")
        exit()
    
    run_conveyor_simulation(scripted_model)
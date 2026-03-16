import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os

# Set up paths and classes
base_dir = os.path.dirname(__file__)
models_dir = os.path.join(base_dir, '..', 'models')
class_names = ['blackspot', 'canker', 'fresh', 'grenning']

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading MobileNetV2 on {device}...")

model_weights_path = os.path.join(models_dir, 'mobilenet_v2.pth')
model = models.mobilenet_v2(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, len(class_names))

if os.path.exists(model_weights_path):
    model.load_state_dict(torch.load(model_weights_path, map_location=device))
    model = model.to(device)
    model.eval()
    print("Model loaded successfully.")
else:
    print(f"Error: Model not found at {model_weights_path}")
    exit(1)

# Setup ImageNet verifier to differentiate oranges from lemons/other objects
print("Loading ImageNet verifier for robust out-of-distribution detection...")
verifier_model = models.mobilenet_v2(pretrained=True)
verifier_model = verifier_model.to(device)
verifier_model.eval()

# Preprocessing transforms (Must match training preprocessing)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_orange(image_roi):
    """Run the cropped region of interest through the CNN"""
    # Convert BGR (OpenCV) to RGB (PIL)
    img_rgb = cv2.cvtColor(image_roi, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    
    input_tensor = preprocess(pil_img)
    input_batch = input_tensor.unsqueeze(0).to(device)
    
    # --- Step 1: Verify the object is actually an Orange (ImageNet Class 950) or Lemon (951) ---
    with torch.no_grad():
        out_verify = verifier_model(input_batch)
    probs_verify = torch.nn.functional.softmax(out_verify[0], dim=0)
    top5_prob, top5_idx = torch.topk(probs_verify, 5)
    
    # 950 = orange, 951 = lemon
    if 951 in top5_idx and 950 not in top5_idx:
        return "Lemon", 1.0
    elif 950 not in top5_idx:
        # Neither orange nor lemon is in top 5
        return "Unknown Obj", top5_prob[0].item()
        
    # --- Step 2: It is an orange, now classify the specific defect ---
    with torch.no_grad():
        output = model(input_batch)
        
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class_idx = torch.max(probabilities, 0)
    
    predicted_class = class_names[top_class_idx.item()]
    return predicted_class, top_prob.item()

def detect_and_classify_oranges(frame):
    """
    1. Threshold the frame in HSV color space to find oranges (orange/yellow/greenish hues).
    2. Find contours.
    3. If an orange is detected, crop the bounding box and pass to classification model.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define broad HSV range for oranges (includes greenish fresh/grenning oranges and actual orange colored ones)
    lower_hsv = np.array([5, 50, 50])
    upper_hsv = np.array([90, 255, 255])
    
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    
    # Morphological operations to clean up mask noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    found_orange = False
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Filter out small noise
        if area > 8000:
            found_orange = True
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Crop the bounding box for classification
            # Add a slight margin
            margin = 15
            y1 = max(0, y - margin)
            y2 = min(frame.shape[0], y + h + margin)
            x1 = max(0, x - margin)
            x2 = min(frame.shape[1], x + w + margin)
            
            roi = frame[y1:y2, x1:x2]
            
            if roi.shape[0] > 0 and roi.shape[1] > 0:
                pred_class, conf = predict_orange(roi)
                
                # Draw bounding box
                if pred_class == 'fresh':
                    color = (0, 255, 0)
                elif pred_class in ['Lemon', 'Unknown Obj']:
                    color = (0, 255, 255) # Yellow for warnings (not an orange)
                else:
                    color = (0, 0, 255) # Red for defects
                    
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                
                # Draw label
                label = f"{pred_class.upper()} ({conf*100:.1f}%)"
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
    if not found_orange:
        cv2.putText(frame, "No Orange Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    return frame

def run_webcam():
    print("Starting webcam... Press 'q' to quit.")
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting...")
            break
            
        # Optional: flip frame horizontally for a more natural mirror view
        frame = cv2.flip(frame, 1)
        
        # Process frame
        processed_frame = detect_and_classify_oranges(frame)
        
        # Display
        cv2.imshow('Live Orange Defect Detection', processed_frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_webcam()

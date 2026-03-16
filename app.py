import streamlit as st
import os
import torch
from torchvision import models, transforms
from torch import nn
from PIL import Image
import cv2
import numpy as np

# Set up paths
base_dir = os.path.dirname(__file__)
models_dir = os.path.join(base_dir, 'models')
class_names = ['blackspot', 'canker', 'fresh', 'grenning']

st.set_page_config(page_title="Orange Defect Detection", layout="wide")

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    
    model_path = os.path.join(models_dir, 'mobilenet_v2.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model
    return None

def predict_single_image(image, model):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)

    with torch.no_grad():
        output = model(input_batch)
    
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class_idx = torch.max(probabilities, 0)
    return class_names[top_class_idx.item()], top_prob.item()

def calculate_spoilage_from_image(img_numpy, defect_type):
    if defect_type == 'fresh':
        return 0.0, img_numpy

    img_rgb = img_numpy
    img_hsv = cv2.cvtColor(img_numpy, cv2.COLOR_RGB2HSV)
    
    lower_orange = np.array([5, 50, 50])
    upper_orange = np.array([80, 255, 255])
    fruit_mask = cv2.inRange(img_hsv, lower_orange, upper_orange)
    
    kernel = np.ones((5,5), np.uint8)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_CLOSE, kernel)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_OPEN, kernel)
    
    total_orange_pixels = cv2.countNonZero(fruit_mask)
    if total_orange_pixels == 0:
        return 0.0, img_numpy
        
    if defect_type == 'blackspot':
        lower_df = np.array([0, 0, 0])
        upper_df = np.array([180, 255, 80])
    elif defect_type == 'canker':
        lower_df = np.array([10, 20, 30])
        upper_df = np.array([30, 200, 150])
    elif defect_type == 'grenning':
        lower_df = np.array([35, 50, 50])
        upper_df = np.array([80, 255, 255])
    else:
        return 0.0, img_numpy
        
    raw_defect_mask = cv2.inRange(img_hsv, lower_df, upper_df)
    defect_mask = cv2.bitwise_and(raw_defect_mask, fruit_mask)
    defect_mask = cv2.morphologyEx(defect_mask, cv2.MORPH_OPEN, kernel)
    
    spoiled_pixels = cv2.countNonZero(defect_mask)
    spoilage_perc = (spoiled_pixels / total_orange_pixels) * 100
    
    result_overlay = img_rgb.copy()
    result_overlay[defect_mask > 0] = [255, 0, 0] # Highlight red
    
    return spoilage_perc, result_overlay

st.title("🍊 Orange Defect Detection & Spoilage Analysis")
st.markdown("Upload an image of an orange to classify its defect type and calculate the spoilage percentage.")

model = load_model()
if model is None:
    st.error("Model weights not found! Please train the MobileNetV2 model first.")
    st.stop()

uploaded_file = st.file_uploader("Choose an orange image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=False, width=300)
    
    with st.spinner('Analyzing...'):
        pred_class, conf = predict_single_image(image, model)
        
        st.subheader("Classification Results")
        st.write(f"**Predicted Defect:** `{pred_class.upper()}`")
        st.write(f"**Confidence:** `{conf*100:.2f}%`")
        
        st.subheader("Spoilage Analysis")
        if pred_class == 'fresh':
            st.success("This orange is fresh! No spoilage calculated.")
        else:
            img_cv = np.array(image)
            spoilage_perc, overlay_img = calculate_spoilage_from_image(img_cv, pred_class)
            
            st.warning(f"**Estimated Spoilage Percentage:** `{spoilage_perc:.2f}%`")
            st.image(overlay_img, caption='Spoilage Highlighted (Red)', use_column_width=False, width=300)

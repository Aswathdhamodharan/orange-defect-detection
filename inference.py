import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'test')
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(output_dir, exist_ok=True)

class_names = ['blackspot', 'canker', 'fresh', 'grenning']

def predict_image(image_path, model, device):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)
    
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class_idx = torch.max(probabilities, 0)
    predicted_class = class_names[top_class_idx.item()]
    
    return predicted_class, top_prob.item(), image

def run_inference():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading MobileNetV2 model...")
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    
    model_path = os.path.join(models_dir, 'mobilenet_v2.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
    else:
        print(f"Model not found at {model_path}.")
        return

    # Select one example image per class
    print("Running Inference on example images...")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    for idx, defect in enumerate(class_names):
        folder_path = os.path.join(data_dir, defect)
        if os.path.exists(folder_path):
            images = os.listdir(folder_path)
            if images:
                sample_img_path = os.path.join(folder_path, images[0])
                predicted_class, conf, img = predict_image(sample_img_path, model, device)
                
                color = 'green' if predicted_class == defect else 'red'
                
                axes[idx].imshow(img)
                axes[idx].set_title(f"True: {defect}\nPred: {predicted_class}\nConf: {conf:.2f}", color=color)
                axes[idx].axis('off')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'inference_results.png')
    plt.savefig(output_path)
    print(f"Inference completed. Results saved to {output_path}")

if __name__ == "__main__":
    run_inference()

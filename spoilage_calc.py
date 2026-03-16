import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'test')
output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(output_dir, exist_ok=True)

def calculate_spoilage(img_path, defect_type):
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error loading image: {img_path}")
        return
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Step 1: Isolate the total orange area
    # General orange/green mask excluding pure black/white background
    lower_orange_bound = np.array([5, 50, 50])
    upper_orange_bound = np.array([80, 255, 255])
    fruit_mask = cv2.inRange(img_hsv, lower_orange_bound, upper_orange_bound)
    
    # morphological operations to clean up fruit mask
    kernel = np.ones((5,5), np.uint8)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_CLOSE, kernel)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_OPEN, kernel)
    
    total_orange_pixels = cv2.countNonZero(fruit_mask)
    if total_orange_pixels == 0:
        print(f"Could not find orange in {img_path}")
        return
        
    # Step 2: Extract specific spoilage patterns based on defect type
    # These bounds are heuristics based on defect characteristics
    if defect_type == 'blackspot':
        # Dark spots: low value (brightness)
        lower_defect = np.array([0, 0, 0])
        upper_defect = np.array([180, 255, 80])
    elif defect_type == 'canker':
        # Brown/greyish scabs: mid saturation, lower brightness
        lower_defect = np.array([10, 20, 30])
        upper_defect = np.array([30, 200, 150])
    elif defect_type == 'grenning':
        # Greening: hue shifts more towards pure green (higher hue values)
        lower_defect = np.array([35, 50, 50])
        upper_defect = np.array([80, 255, 255])
    else:
        return
        
    raw_defect_mask = cv2.inRange(img_hsv, lower_defect, upper_defect)
    
    # The actual defect is the intersection of the defect color bounds and the fruit area
    defect_mask = cv2.bitwise_and(raw_defect_mask, fruit_mask)
    
    # Clean up defect mask
    defect_mask = cv2.morphologyEx(defect_mask, cv2.MORPH_OPEN, kernel)
    
    spoiled_pixels = cv2.countNonZero(defect_mask)
    spoilage_percentage = (spoiled_pixels / total_orange_pixels) * 100
    
    # Create visualization
    result_overlay = img_rgb.copy()
    
    # Highlight defect in red
    result_overlay[defect_mask > 0] = [255, 0, 0]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Original ({defect_type}.jpg)")
    axes[0].axis('off')
    
    axes[1].imshow(fruit_mask, cmap='gray')
    axes[1].set_title("Detected Fruit Area")
    axes[1].axis('off')
    
    axes[2].imshow(result_overlay)
    axes[2].set_title(f"Spoilage: {spoilage_percentage:.2f}%")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'spoilage_{defect_type}.png'))
    plt.close()
    
    print(f"[{defect_type}] Spoilage: {spoilage_percentage:.2f}%")
    return spoilage_percentage

# Test one image from each spoilage category
def run_spoilage_analysis():
    print("--- Spoilage Calculation Analysis ---")
    spoilage_classes = ['blackspot', 'canker', 'grenning']
    
    for defect in spoilage_classes:
        folder_path = os.path.join(data_dir, defect)
        if os.path.exists(folder_path):
            images = os.listdir(folder_path)
            if images:
                # take first image
                sample_img_path = os.path.join(folder_path, images[0])
                calculate_spoilage(sample_img_path, defect)
        else:
            print(f"Missing folder: {defect}")

if __name__ == "__main__":
    run_spoilage_analysis()

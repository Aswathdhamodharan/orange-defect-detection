import os
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(output_dir, exist_ok=True)

def analyze_dataset(split="train"):
    split_dir = os.path.join(data_dir, split)
    if not os.path.exists(split_dir):
        print(f"Directory {split_dir} not found.")
        return
    
    classes = os.listdir(split_dir)
    data = []
    
    print(f"Analyzing {split} dataset...")
    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
            
        images = os.listdir(cls_dir)
        for img_name in images:
            img_path = os.path.join(cls_dir, img_name)
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    data.append({
                        "class": cls,
                        "height": h,
                        "width": w,
                        "aspect_ratio": w / h if h > 0 else 0
                    })
            except Exception as e:
                pass
                
    df = pd.DataFrame(data)
    
    # Plot Class Distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='class', palette='viridis', order=df['class'].value_counts().index)
    plt.title(f'Class Distribution in {split} set')
    plt.ylabel('Number of Images')
    plt.savefig(os.path.join(output_dir, f'{split}_class_distribution.png'))
    plt.close()
    
    # Plot Image Sizes Scatter
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='width', y='height', hue='class', alpha=0.5)
    plt.title(f'Image Dimensions in {split} set')
    plt.savefig(os.path.join(output_dir, f'{split}_image_dimensions.png'))
    plt.close()
    
    # Save statistics
    stats = df.groupby('class').agg({
        'height': ['mean', 'std', 'min', 'max'],
        'width': ['mean', 'std', 'min', 'max']
    })
    print(f"\n--- {split.upper()} STATS ---")
    print(df['class'].value_counts())
    print("\nDimension Statistics:")
    print(stats)
    print(f"Total images in {split}: {len(df)}")
    
verify = analyze_dataset("train")
analyze_dataset("test")

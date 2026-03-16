import os
import cv2
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from skimage.feature import graycomatrix, graycoprops

data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(output_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

IMAGE_SIZE = (100, 100)

def extract_features(img_np):
    """ Extract Color Histogram AND GLCM Texture Features from a BGR image """
    # 1. Color Features (HSV Histogram)
    hsv = cv2.cvtColor(img_np, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 256])
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256])
    color_features = np.hstack([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])
    
    # Normalize color features
    if np.sum(color_features) > 0:
        color_features = color_features / np.sum(color_features)

    # 2. Texture Features (GLCM)
    gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    
    texture_features = np.array([contrast, dissimilarity, homogeneity, energy, correlation])
    
    # Combine features
    return np.hstack([color_features, texture_features])

def load_data(split="train"):
    split_dir = os.path.join(data_dir, split)
    X, y = [], []
    classes = sorted(os.listdir(split_dir))
    
    for cls_idx, cls in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
            
        images = os.listdir(cls_dir)
        for img_name in images:
            img_path = os.path.join(cls_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img_resized = cv2.resize(img, IMAGE_SIZE)
                features = extract_features(img_resized)
                X.append(features)
                y.append(cls_idx)
    return np.array(X), np.array(y), classes

print("Loading and extracting features from train dataset...")
X_train, y_train, classes = load_data('train')

print("Loading and extracting features from test dataset...")
X_test, y_test, _ = load_data('test')

print("Training SVM model...")
svm_model = SVC(kernel='rbf', class_weight='balanced', probability=True)
svm_model.fit(X_train, y_train)

with open(os.path.join(models_dir, 'svm_model.pkl'), 'wb') as f:
    pickle.dump(svm_model, f)
    
print("Evaluating model...")
y_pred = svm_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")
print("Classification Report:")
report = classification_report(y_test, y_pred, target_names=classes)
print(report)

# Save confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('SVM Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig(os.path.join(output_dir, 'svm_confusion_matrix.png'))
plt.close()

with open(os.path.join(output_dir, 'svm_report.txt'), 'w') as f:
    f.write(f"SVM Accuracy: {acc:.4f}\n\n")
    f.write(report)

print("SVM Model trained and evaluated successfully.")

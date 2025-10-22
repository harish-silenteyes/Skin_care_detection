"""
Utility functions for skin cancer detection project.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import Dict, Any, List
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms

class EarlyStopping:
    """Early stopping utility."""

    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

class MetricTracker:
    """Track training metrics."""

    def __init__(self):
        self.metrics = []

    def update(self, metric_dict):
        self.metrics.append(metric_dict.copy())

    def to_dataframe(self):
        return pd.DataFrame(self.metrics)

    def get_best(self, metric_name, mode='max'):
        if not self.metrics:
            return None

        if mode == 'max':
            best_idx = np.argmax([m[metric_name] for m in self.metrics])
        else:
            best_idx = np.argmin([m[metric_name] for m in self.metrics])

        return self.metrics[best_idx]

def save_checkpoint(state, filepath):
    """Save model checkpoint."""
    torch.save(state, filepath)

def load_checkpoint(filepath, model, optimizer=None):
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess single image for inference."""
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)

def encode_metadata(age, sex, localization, encoders=None):
    """Encode metadata for inference."""
    if encoders is None:
        # Default encodings (should match training)
        sex_map = {'male': 0, 'female': 1, 'unknown': 2}
        loc_map = {
            'torso': 0, 'lower extremity': 1, 'upper extremity': 2,
            'head/neck': 3, 'palms/soles': 4, 'oral/genital': 5, 'unknown': 6
        }
    else:
        sex_map = {cls: idx for idx, cls in enumerate(encoders['sex'].classes_)}
        loc_map = {cls: idx for idx, cls in enumerate(encoders['localization'].classes_)}

    # Normalize age (simple approach)
    age_norm = (age - 45) / 20

    return torch.tensor([
        age_norm,
        sex_map.get(sex, 2),
        loc_map.get(localization, 6)
    ], dtype=torch.float32).unsqueeze(0)

def calculate_metrics(y_true, y_pred, y_prob=None):
    """Calculate comprehensive metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

    if y_prob is not None:
        auc = roc_auc_score(y_true, y_prob)
        metrics['auc'] = auc

    return metrics

def load_model_weights(model_path, model, device='cpu'):
    """Load pre-trained model weights."""
    checkpoint = torch.load(model_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    return model

def create_inference_pipeline(model_path, device='auto'):
    """Create inference pipeline."""
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Import model (this would need to be adjusted based on actual model structure)
    from fusion_model import MultiModalSkinCancerModel

    # Load model
    model = MultiModalSkinCancerModel(num_classes=2)
    model = load_model_weights(model_path, model, device)
    model.to(device)
    model.eval()

    def predict(image_path, age, sex, localization):
        """Make prediction on single sample."""
        # Preprocess inputs
        image = preprocess_image(image_path)
        metadata = encode_metadata(age, sex, localization)

        # Move to device
        image = image.to(device)
        metadata = metadata.to(device)

        # Inference
        with torch.no_grad():
            output = model(image, metadata)
            probabilities = torch.softmax(output, dim=1)[0]
            predicted_class = torch.argmax(output, dim=1).item()

        return {
            'predicted_class': predicted_class,
            'probabilities': probabilities.cpu().numpy(),
            'confidence': probabilities.max().item()
        }

    return predict

# Data validation utilities
def validate_image(image_path):
    """Validate image file."""
    try:
        image = Image.open(image_path)
        # Check if image can be converted to RGB
        image.convert('RGB')
        return True
    except Exception as e:
        print(f"Invalid image {image_path}: {e}")
        return False

def validate_metadata(age, sex, localization):
    """Validate metadata inputs."""
    errors = []

    if not (0 <= age <= 100):
        errors.append("Age must be between 0 and 100")

    valid_sex = ['male', 'female', 'unknown']
    if sex not in valid_sex:
        errors.append(f"Sex must be one of: {valid_sex}")

    valid_loc = ['torso', 'lower extremity', 'upper extremity', 
                 'head/neck', 'palms/soles', 'oral/genital', 'unknown']
    if localization not in valid_loc:
        errors.append(f"Localization must be one of: {valid_loc}")

    return len(errors) == 0, errors

# Configuration management
def save_config(config, path):
    """Save configuration to JSON file."""
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)

def load_config(path):
    """Load configuration from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)

# Model comparison utilities
def compare_models(results_dict):
    """Compare multiple model results."""
    comparison_df = pd.DataFrame()

    for model_name, results in results_dict.items():
        row_data = {
            'Model': model_name,
            'Test Accuracy': results.get('test_accuracy', 0),
            'Test AUC': results.get('test_auc', 0),
            'Val AUC': results.get('best_val_auc', 0)
        }
        comparison_df = pd.concat([comparison_df, pd.DataFrame([row_data])], ignore_index=True)

    return comparison_df.sort_values('Test AUC', ascending=False)

print("Utility functions created!")

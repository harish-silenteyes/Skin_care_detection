"""
Multi-modal fusion model for skin cancer detection.
Combines CNN features from dermatoscopic images with clinical metadata.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import models
import numpy as np

class ImageEncoder(nn.Module):
    """CNN encoder for dermatoscopic images using pre-trained models."""
    
    def __init__(self, model_name='resnet18', num_classes=2, pretrained=True, 
                 feature_dim=512):
        super(ImageEncoder, self).__init__()
        self.model_name = model_name
        self.feature_dim = feature_dim
        
        if model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            backbone_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove classification head
            
        elif model_name == 'efficientnet_b0':
            self.backbone = timm.create_model('efficientnet_b0', 
                                            pretrained=pretrained, 
                                            num_classes=0)  # No classification head
            backbone_features = 1280
            
        elif model_name == 'mobilenet_v2':
            self.backbone = models.mobilenet_v2(pretrained=pretrained)
            backbone_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Feature projection layer
        self.feature_projector = nn.Sequential(
            nn.Linear(backbone_features, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim)
        )
        
        # Classification head for image-only prediction
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feature_dim, num_classes)
        )
        
    def forward(self, x, return_features=False):
        # Extract backbone features
        features = self.backbone(x)
        
        # Project to common feature space
        projected_features = self.feature_projector(features)
        
        if return_features:
            return projected_features
        else:
            # Classification
            output = self.classifier(projected_features)
            return output, projected_features

class MetadataEncoder(nn.Module):
    """MLP encoder for clinical metadata (age, sex, localization)."""
    
    def __init__(self, input_dim=3, hidden_dim=64, feature_dim=128, 
                 num_classes=2):
        super(MetadataEncoder, self).__init__()
        
        # FIXED: Replace BatchNorm1d with LayerNorm to avoid batch size issues
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),  # FIXED: Use LayerNorm instead of BatchNorm1d
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),  # FIXED: Use LayerNorm instead of BatchNorm1d
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # Classification head for metadata-only prediction
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feature_dim, num_classes)
        )
        
    def forward(self, x, return_features=False):
        features = self.feature_extractor(x)
        
        if return_features:
            return features
        else:
            output = self.classifier(features)
            return output, features

class AttentionFusion(nn.Module):
    """Attention-based fusion mechanism."""
    
    def __init__(self, image_dim=512, metadata_dim=128, hidden_dim=256):
        super(AttentionFusion, self).__init__()
        
        # Transform features to same dimension
        self.image_transform = nn.Linear(image_dim, hidden_dim)
        self.metadata_transform = nn.Linear(metadata_dim, hidden_dim)
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),  # 2 attention weights
            nn.Softmax(dim=1)
        )
        
    def forward(self, image_features, metadata_features):
        # Transform to same dimension
        img_transformed = self.image_transform(image_features)
        meta_transformed = self.metadata_transform(metadata_features)
        
        # Compute attention weights
        combined = torch.cat([img_transformed, meta_transformed], dim=1)
        attention_weights = self.attention(combined)
        
        # Apply attention
        img_weight = attention_weights[:, 0:1]
        meta_weight = attention_weights[:, 1:2]
        
        fused_features = (img_weight * img_transformed + 
                         meta_weight * meta_transformed)
        
        return fused_features, attention_weights

class MultiModalSkinCancerModel(nn.Module):
    """Complete multi-modal model for skin cancer detection."""
    
    def __init__(self, image_model='resnet18', num_classes=2, 
                 fusion_type='attention', image_feature_dim=512, 
                 metadata_feature_dim=128):
        super(MultiModalSkinCancerModel, self).__init__()
        
        self.fusion_type = fusion_type
        self.num_classes = num_classes
        
        # Image encoder
        self.image_encoder = ImageEncoder(
            model_name=image_model, 
            num_classes=num_classes,
            feature_dim=image_feature_dim
        )
        
        # Metadata encoder  
        self.metadata_encoder = MetadataEncoder(
            input_dim=3,  # age, sex, localization
            feature_dim=metadata_feature_dim,
            num_classes=num_classes
        )
        
        # Fusion mechanism
        if fusion_type == 'attention':
            self.fusion = AttentionFusion(
                image_dim=image_feature_dim,
                metadata_dim=metadata_feature_dim,
                hidden_dim=256
            )
            fused_dim = 256
            
        elif fusion_type == 'concatenation':
            self.fusion = None
            fused_dim = image_feature_dim + metadata_feature_dim
            
        elif fusion_type == 'weighted_sum':
            self.fusion = None
            # Both features must have same dimension
            assert image_feature_dim == metadata_feature_dim
            fused_dim = image_feature_dim
            self.fusion_weight = nn.Parameter(torch.tensor(0.5))
            
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")
        
        # Final classification head
        self.final_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(fused_dim, fused_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fused_dim // 2, num_classes)
        )
        
    def forward(self, image, metadata, return_individual_predictions=False):
        # Get features from both encoders
        img_output, img_features = self.image_encoder(image)
        meta_output, meta_features = self.metadata_encoder(metadata)
        
        # Fusion
        if self.fusion_type == 'attention':
            fused_features, attention_weights = self.fusion(img_features, meta_features)
            
        elif self.fusion_type == 'concatenation':
            fused_features = torch.cat([img_features, meta_features], dim=1)
            attention_weights = None
            
        elif self.fusion_type == 'weighted_sum':
            # Ensure same dimension
            if img_features.size(1) != meta_features.size(1):
                # Project metadata features to image feature dimension
                meta_features = nn.Linear(meta_features.size(1), 
                                        img_features.size(1)).to(img_features.device)(meta_features)
            
            weight = torch.sigmoid(self.fusion_weight)
            fused_features = weight * img_features + (1 - weight) * meta_features
            attention_weights = torch.tensor([weight, 1-weight]).unsqueeze(0).repeat(image.size(0), 1).to(image.device)
        
        # Final prediction
        final_output = self.final_classifier(fused_features)
        
        if return_individual_predictions:
            return {
                'final_output': final_output,
                'image_output': img_output,
                'metadata_output': meta_output,
                'fused_features': fused_features,
                'image_features': img_features,
                'metadata_features': meta_features,
                'attention_weights': attention_weights
            }
        else:
            return final_output

# Specialized models for different fusion strategies
class EarlyFusionModel(nn.Module):
    """Early fusion: concatenate raw inputs before processing."""
    
    def __init__(self, image_model='resnet18', num_classes=2):
        super(EarlyFusionModel, self).__init__()
        
        # Modified image encoder that accepts additional channels
        if image_model == 'resnet18':
            self.backbone = models.resnet18(pretrained=True)
            # Modify first conv layer to accept 3 + 3 channels (RGB + metadata)
            self.backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, 
                                          stride=2, padding=3, bias=False)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, image, metadata):
        # Expand metadata to image spatial dimensions
        batch_size, metadata_dim = metadata.shape
        _, _, h, w = image.shape
        
        # Repeat metadata across spatial dimensions
        metadata_expanded = metadata.unsqueeze(-1).unsqueeze(-1)
        metadata_expanded = metadata_expanded.expand(batch_size, metadata_dim, h, w)
        
        # Concatenate along channel dimension
        combined_input = torch.cat([image, metadata_expanded], dim=1)
        
        return self.backbone(combined_input)

class LateFusionModel(nn.Module):
    """Late fusion: combine predictions from separate models."""
    
    def __init__(self, image_model='resnet18', num_classes=2):
        super(LateFusionModel, self).__init__()
        
        self.image_model = ImageEncoder(image_model, num_classes)
        self.metadata_model = MetadataEncoder(num_classes=num_classes)
        
        # Fusion weights
        self.fusion_weights = nn.Parameter(torch.tensor([0.7, 0.3]))
        
    def forward(self, image, metadata):
        img_pred, _ = self.image_model(image)
        meta_pred, _ = self.metadata_model(metadata)
        
        # Weighted combination of predictions
        weights = torch.softmax(self.fusion_weights, dim=0)
        final_pred = weights[0] * img_pred + weights[1] * meta_pred
        
        return final_pred

# Example usage and testing
if __name__ == "__main__":
    # Test the multi-modal model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = MultiModalSkinCancerModel(
        image_model='resnet18',
        num_classes=2,
        fusion_type='attention'
    ).to(device)
    
    # Test input
    batch_size = 4
    image = torch.randn(batch_size, 3, 224, 224).to(device)
    metadata = torch.randn(batch_size, 3).to(device)  # age, sex, localization
    
    # Forward pass
    with torch.no_grad():
        output = model(image, metadata, return_individual_predictions=True)
    
    print("Model output shapes:")
    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.shape}")
    
    print(f"\nModel created successfully!")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
"""
Test cases for skin cancer detection models.
"""

import pytest
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from fusion_model import MultiModalSkinCancerModel, ImageEncoder, MetadataEncoder

class TestMultiModalModel:
    """Test cases for the multi-modal model."""

    def test_model_creation(self):
        """Test that model can be created successfully."""
        model = MultiModalSkinCancerModel(
            image_model='resnet18',
            num_classes=2,
            fusion_type='attention'
        )

        assert model is not None
        assert hasattr(model, 'image_encoder')
        assert hasattr(model, 'metadata_encoder')
        assert hasattr(model, 'final_classifier')

    def test_model_forward_pass(self):
        """Test forward pass with dummy data."""
        model = MultiModalSkinCancerModel(
            image_model='resnet18',
            num_classes=2,
            fusion_type='attention'
        )

        # Create dummy inputs
        batch_size = 2
        image = torch.randn(batch_size, 3, 224, 224)
        metadata = torch.randn(batch_size, 3)

        # Forward pass
        with torch.no_grad():
            output = model(image, metadata)

        assert output.shape == (batch_size, 2)
        assert not torch.isnan(output).any()

    def test_image_encoder(self):
        """Test image encoder separately."""
        encoder = ImageEncoder(
            model_name='resnet18',
            num_classes=2,
            feature_dim=512
        )

        batch_size = 2
        image = torch.randn(batch_size, 3, 224, 224)

        with torch.no_grad():
            output, features = encoder(image)

        assert output.shape == (batch_size, 2)
        assert features.shape == (batch_size, 512)

    def test_metadata_encoder(self):
        """Test metadata encoder separately."""
        encoder = MetadataEncoder(
            input_dim=3,
            feature_dim=128,
            num_classes=2
        )

        batch_size = 2
        metadata = torch.randn(batch_size, 3)

        with torch.no_grad():
            output, features = encoder(metadata)

        assert output.shape == (batch_size, 2)
        assert features.shape == (batch_size, 128)

if __name__ == "__main__":
    pytest.main([__file__])

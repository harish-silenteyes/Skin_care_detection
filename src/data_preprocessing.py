"""
Data preprocessing module for skin cancer detection project.
Handles HAM10000 dataset loading, image preprocessing, and metadata cleaning.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore')

class HAM10000Dataset(Dataset):
    """Custom Dataset class for HAM10000 skin lesion images."""
    
    def __init__(self, df, img_dir, transform=None, target_size=(224, 224)):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        self.target_size = target_size
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = os.path.join(self.img_dir, row['image_id'] + '.jpg')
        if not os.path.exists(img_path):
            # Try different extensions if jpg not found
            for ext in ['.png', '.jpeg', '.bmp']:
                alt_path = os.path.join(self.img_dir, row['image_id'] + ext)
                if os.path.exists(alt_path):
                    img_path = alt_path
                    break
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image if loading fails
            image = torch.zeros(3, self.target_size[0], self.target_size[1])
        
        # Prepare metadata - use normalized age
        metadata = {
            'age': row.get('age_normalized', 0),  # Use normalized age
            'sex': row.get('sex_encoded', 0),
            'localization': row.get('localization_encoded', 0)
        }
        
        # FIXED: Use binary_label instead of dx_encoded for binary classification
        if 'binary_label' in row:
            label = row['binary_label']
        else:
            # Fallback to original encoding if binary_label not available
            label = row['dx_encoded']
        
        return {
            'image': image,
            'metadata': torch.tensor([metadata['age'], metadata['sex'], 
                                    metadata['localization']], dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long),
            'image_id': row['image_id']
        }

class DataPreprocessor:
    """Main data preprocessing class for HAM10000 dataset."""
    
    def __init__(self, data_dir='data/ham10000'):
        self.data_dir = data_dir
        self.metadata_df = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_metadata(self, metadata_path=None):
        """Load and preprocess metadata CSV file."""
        if metadata_path is None:
            metadata_path = os.path.join(self.data_dir, 'HAM10000_metadata.csv')
        
        print(f"Loading metadata from: {metadata_path}")
        self.metadata_df = pd.read_csv(metadata_path)
        
        print(f"Loaded {len(self.metadata_df)} samples")
        print(f"Columns: {list(self.metadata_df.columns)}")
        
        # Display class distribution
        if 'dx' in self.metadata_df.columns:
            print("\nClass distribution:")
            print(self.metadata_df['dx'].value_counts())
        
        return self.metadata_df
    
    def clean_metadata(self):
        """Clean and encode metadata features."""
        if self.metadata_df is None:
            raise ValueError("Metadata not loaded. Call load_metadata() first.")
        
        df = self.metadata_df.copy()
        
        # Handle missing values
        df['age'].fillna(df['age'].median(), inplace=True)
        df['sex'].fillna('unknown', inplace=True)
        df['localization'].fillna('unknown', inplace=True)
        
        # Encode categorical variables
        categorical_columns = ['dx', 'sex', 'localization']
        
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                print(f"Encoded {col}: {dict(enumerate(le.classes_))}")
        
        # FIXED: Normalize age properly
        if 'age' in df.columns:
            age_values = df[['age']].values
            age_normalized = self.scaler.fit_transform(age_values)
            df['age_normalized'] = age_normalized.flatten()
            print(f"Age normalization: mean={age_values.mean():.1f}, std={age_values.std():.1f}")
        
        self.metadata_df = df
        return df
    
    def create_binary_classification(self, target_class='mel'):
        """Convert multi-class to binary classification (melanoma vs non-melanoma)."""
        if self.metadata_df is None:
            raise ValueError("Metadata not loaded and cleaned.")
        
        # Create binary labels: 1 for melanoma, 0 for others
        self.metadata_df['binary_label'] = (self.metadata_df['dx'] == target_class).astype(int)
        
        print(f"\nBinary classification created:")
        print(f"Melanoma (1): {sum(self.metadata_df['binary_label'])}")
        print(f"Non-melanoma (0): {len(self.metadata_df) - sum(self.metadata_df['binary_label'])}")
        
        # FIXED: Verify label range
        unique_labels = sorted(self.metadata_df['binary_label'].unique())
        print(f"Label range: {unique_labels}")
        assert all(label in [0, 1] for label in unique_labels), "Binary labels must be 0 or 1"
        
        return self.metadata_df
    
    def get_image_transforms(self, is_training=True, target_size=(224, 224)):
        """Get image preprocessing transforms."""
        if is_training:
            transform = transforms.Compose([
                transforms.Resize((target_size[0] + 32, target_size[1] + 32)),
                transforms.RandomCrop(target_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, 
                                     saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize(target_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        
        return transform
    
    def create_data_splits(self, test_size=0.2, val_size=0.2, random_state=42):
        """Create train/validation/test splits."""
        if self.metadata_df is None:
            raise ValueError("Metadata not processed.")
        
        # FIXED: Use binary_label for stratification
        if 'binary_label' in self.metadata_df.columns:
            stratify_col = 'binary_label'
            print("Using binary_label for stratification")
        else:
            stratify_col = 'dx_encoded'
            print("Using dx_encoded for stratification")
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            self.metadata_df,
            test_size=test_size,
            stratify=self.metadata_df[stratify_col],
            random_state=random_state
        )
        
        # Second split: train vs val
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size,
            stratify=train_val_df[stratify_col],
            random_state=random_state
        )
        
        print(f"\nData splits created:")
        print(f"Train: {len(train_df)} samples")
        print(f"Validation: {len(val_df)} samples") 
        print(f"Test: {len(test_df)} samples")
        
        # FIXED: Verify label distribution in splits
        if 'binary_label' in self.metadata_df.columns:
            print(f"\nLabel distribution:")
            print(f"Train - Melanoma: {train_df['binary_label'].sum()}, Non-melanoma: {len(train_df) - train_df['binary_label'].sum()}")
            print(f"Val - Melanoma: {val_df['binary_label'].sum()}, Non-melanoma: {len(val_df) - val_df['binary_label'].sum()}")
            print(f"Test - Melanoma: {test_df['binary_label'].sum()}, Non-melanoma: {len(test_df) - test_df['binary_label'].sum()}")
        
        return train_df, val_df, test_df
    
    def create_dataloaders(self, train_df, val_df, test_df, img_dir, 
                          batch_size=32, num_workers=0):  # FIXED: Set num_workers=0 for Windows
        """Create PyTorch DataLoaders."""
        
        # Get transforms
        train_transform = self.get_image_transforms(is_training=True)
        val_test_transform = self.get_image_transforms(is_training=False)
        
        # Create datasets
        train_dataset = HAM10000Dataset(train_df, img_dir, train_transform)
        val_dataset = HAM10000Dataset(val_df, img_dir, val_test_transform)
        test_dataset = HAM10000Dataset(test_df, img_dir, val_test_transform)
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=False  # FIXED: Disable pin_memory for stability
        )
        
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False
        )
        
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False
        )
        
        return train_loader, val_loader, test_loader

# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = DataPreprocessor('data/ham10000')
    
    # Load and clean metadata
    metadata = preprocessor.load_metadata()
    clean_metadata = preprocessor.clean_metadata()
    
    # Create binary classification
    binary_metadata = preprocessor.create_binary_classification()
    
    # Create data splits
    train_df, val_df, test_df = preprocessor.create_data_splits()
    
    # Create dataloaders
    img_dir = 'data/ham10000/images'
    train_loader, val_loader, test_loader = preprocessor.create_dataloaders(
        train_df, val_df, test_df, img_dir
    )
    
    print("\nData preprocessing completed successfully!")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # FIXED: Test a batch to verify labels
    print("\nTesting batch loading...")
    for batch in train_loader:
        print(f"Image shape: {batch['image'].shape}")
        print(f"Metadata shape: {batch['metadata'].shape}")
        print(f"Label shape: {batch['label'].shape}")
        print(f"Label range: {batch['label'].min().item()} to {batch['label'].max().item()}")
        break
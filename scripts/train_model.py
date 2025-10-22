"""
Main training script for skin cancer detection model.
Handles data loading, model training, and evaluation.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append('src')

from data_preprocessing import DataPreprocessor
from fusion_model import MultiModalSkinCancerModel
from utils import EarlyStopping, MetricTracker, save_checkpoint

def setup_logging(log_dir):
    """Setup logging configuration."""
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, batch in enumerate(train_loader):
        # FIXED: Skip batches with size 1 to avoid BatchNorm issues
        if batch['image'].size(0) == 1:
            continue
            
        # Move data to device
        images = batch['image'].to(device)
        metadata = batch['metadata'].to(device)  
        labels = batch['label'].to(device)
        
        # FIXED: Debug label range (only for first batch)
        if batch_idx == 0:
            print(f"Debug - Label range in batch: {labels.min().item()} to {labels.max().item()}")
            print(f"Debug - Labels dtype: {labels.dtype}")
            print(f"Debug - Unique labels: {torch.unique(labels).tolist()}")
        
        # FIXED: Verify labels are in correct range [0, 1] for binary classification
        assert labels.min().item() >= 0 and labels.max().item() <= 1, f"Labels out of range: {labels.min().item()} to {labels.max().item()}"
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images, metadata)
        
        # FIXED: Debug output shape (only for first batch)
        if batch_idx == 0:
            print(f"Debug - Output shape: {outputs.shape}")
            print(f"Debug - Expected: ({labels.shape[0]}, 2)")
        
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if batch_idx % 100 == 0:  # FIXED: Reduced logging frequency
            print(f'Epoch: {epoch}, Batch: {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item():.4f}, Acc: {100.*correct/total:.2f}%')
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy

def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in val_loader:
            # FIXED: Skip batches with size 1
            if batch['image'].size(0) == 1:
                continue
                
            images = batch['image'].to(device)
            metadata = batch['metadata'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, metadata)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Store for metrics
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            probs = torch.softmax(outputs, dim=1)[:, 1]  # Malignant probability
            all_probs.extend(probs.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * correct / total
    
    # Calculate AUC
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
    
    return avg_loss, accuracy, auc, all_preds, all_labels, all_probs

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train skin cancer detection model')
    parser.add_argument('--data-dir', default='data/ham10000', help='Data directory')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')  # FIXED: Increased default
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--model', default='resnet18', choices=['resnet18', 'efficientnet_b0', 'mobilenet_v2'])
    parser.add_argument('--fusion', default='attention', choices=['attention', 'concatenation', 'weighted_sum'])
    parser.add_argument('--output-dir', default='outputs/experiments', help='Output directory')
    parser.add_argument('--resume', help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = Path(args.output_dir) / f'exp_{timestamp}'
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(exp_dir)
    logger.info(f'Starting experiment: {exp_dir}')
    logger.info(f'Arguments: {vars(args)}')
    
    # Save config
    with open(exp_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    if torch.cuda.is_available():
        logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
    
    # FIXED: Enable CUDA debugging for better error messages
    if device.type == 'cuda':
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        logger.info("CUDA debugging enabled")
    
    # Data loading
    logger.info('Loading and preprocessing data...')
    preprocessor = DataPreprocessor(args.data_dir)
    
    # Load metadata
    try:
        metadata = preprocessor.load_metadata()
        clean_metadata = preprocessor.clean_metadata()
        binary_metadata = preprocessor.create_binary_classification()
    except Exception as e:
        logger.error(f'Error loading data: {e}')
        sys.exit(1)
    
    # Create data splits
    train_df, val_df, test_df = preprocessor.create_data_splits()
    
    # FIXED: Look for images in multiple possible directories
    img_dirs_to_try = [
        Path(args.data_dir) / 'images',
        Path(args.data_dir) / 'HAM10000_images_part_1',
        Path(args.data_dir) / 'HAM10000_images_part_2'
    ]
    
    img_dir = None
    for dir_path in img_dirs_to_try:
        if dir_path.exists():
            img_dir = str(dir_path)
            logger.info(f"Found images directory: {img_dir}")
            break
    
    if img_dir is None:
        logger.error(f"No image directory found. Tried: {[str(d) for d in img_dirs_to_try]}")
        logger.error("Please ensure HAM10000 images are downloaded and extracted.")
        sys.exit(1)
    
    # FIXED: Use drop_last=True to avoid single-sample batches
    train_loader, val_loader, test_loader = preprocessor.create_dataloaders(
        train_df, val_df, test_df, img_dir, 
        batch_size=args.batch_size, num_workers=0
    )
    
    # FIXED: Manually set drop_last=True for training loader
    from torch.utils.data import DataLoader
    from data_preprocessing import HAM10000Dataset
    
    train_transform = preprocessor.get_image_transforms(is_training=True)
    val_test_transform = preprocessor.get_image_transforms(is_training=False)
    
    train_dataset = HAM10000Dataset(train_df, img_dir, train_transform)
    val_dataset = HAM10000Dataset(val_df, img_dir, val_test_transform)
    test_dataset = HAM10000Dataset(test_df, img_dir, val_test_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=False, drop_last=True  # FIXED: Added drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False, drop_last=True  # FIXED: Added drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False, drop_last=False  # Keep all test samples
    )
    
    logger.info(f'Data loaded: Train={len(train_loader.dataset)}, '
               f'Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}')
    
    # FIXED: Test data loading before training
    logger.info("Testing data loading...")
    try:
        test_batch = next(iter(train_loader))
        logger.info(f"Test batch loaded successfully:")
        logger.info(f"  Image shape: {test_batch['image'].shape}")
        logger.info(f"  Metadata shape: {test_batch['metadata'].shape}")
        logger.info(f"  Label shape: {test_batch['label'].shape}")
        logger.info(f"  Label range: {test_batch['label'].min().item()} to {test_batch['label'].max().item()}")
    except Exception as e:
        logger.error(f"Error testing data loading: {e}")
        sys.exit(1)
    
    # Model creation
    logger.info(f'Creating {args.model} model with {args.fusion} fusion...')
    model = MultiModalSkinCancerModel(
        image_model=args.model,
        num_classes=2,  # FIXED: Explicitly set to 2 for binary classification
        fusion_type=args.fusion
    ).to(device)
    
    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Loss and optimizer
    # FIXED: Use class weights to handle imbalanced dataset
    class_counts = [len(train_df) - train_df['binary_label'].sum(), train_df['binary_label'].sum()]
    class_weights = [1.0/count for count in class_counts]
    class_weights = [weight/sum(class_weights) * len(class_weights) for weight in class_weights]
    weights_tensor = torch.FloatTensor(class_weights).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    logger.info(f"Using class weights: {class_weights}")
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=10, min_delta=0.001)
    
    # Tensorboard
    writer = SummaryWriter(exp_dir / 'tensorboard')
    
    # Metric tracking
    metrics = MetricTracker()
    
    # Resume from checkpoint
    start_epoch = 0
    best_auc = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_auc = checkpoint['best_auc']
        logger.info(f'Resumed from epoch {start_epoch}')
    
    # Training loop
    logger.info('Starting training...')
    for epoch in range(start_epoch, args.epochs):
        try:
            # Train
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
            
            # Validate
            val_loss, val_acc, val_auc, val_preds, val_labels, val_probs = validate_epoch(
                model, val_loader, criterion, device
            )
            
            # Update scheduler
            scheduler.step(val_loss)
            
            # Log metrics
            logger.info(f'Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, '
                       f'Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%, Val AUC={val_auc:.4f}')
            
            # Tensorboard logging
            writer.add_scalar('Loss/Train', train_loss, epoch)
            writer.add_scalar('Loss/Val', val_loss, epoch)
            writer.add_scalar('Accuracy/Train', train_acc, epoch)
            writer.add_scalar('Accuracy/Val', val_acc, epoch)
            writer.add_scalar('AUC/Val', val_auc, epoch)
            writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
            
            # Update metrics
            metrics.update({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_auc': val_auc
            })
            
            # Save best model
            if val_auc > best_auc:
                best_auc = val_auc
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_auc': best_auc,
                    'val_acc': val_acc,
                    'config': vars(args)
                }, exp_dir / 'best_model.pth')
                
                # Save to main models directory
                models_dir = Path('models')
                models_dir.mkdir(exist_ok=True)
                save_checkpoint({
                    'model_state_dict': model.state_dict(),
                    'best_auc': best_auc,
                    'val_acc': val_acc,
                    'config': vars(args)
                }, models_dir / 'best_model.pth')
                
                logger.info(f'New best model saved! AUC: {best_auc:.4f}')
            
            # Early stopping check
            if early_stopping(val_loss):
                logger.info('Early stopping triggered')
                break
                
        except Exception as e:
            logger.error(f'Error during epoch {epoch}: {e}')
            if device.type == 'cuda':
                logger.error("Try reducing batch size further")
            raise
    
    # Final evaluation on test set
    logger.info('Evaluating on test set...')
    model.load_state_dict(torch.load(exp_dir / 'best_model.pth')['model_state_dict'])
    test_loss, test_acc, test_auc, test_preds, test_labels, test_probs = validate_epoch(
        model, test_loader, criterion, device
    )
    
    logger.info(f'Test Results: Loss={test_loss:.4f}, Acc={test_acc:.2f}%, AUC={test_auc:.4f}')
    
    # Classification report
    report = classification_report(test_labels, test_preds, 
                                  target_names=['Benign', 'Malignant'],
                                  output_dict=True)
    logger.info('\nClassification Report:')
    logger.info(classification_report(test_labels, test_preds,
                                     target_names=['Benign', 'Malignant']))
    
    # Save final results
    final_results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'test_auc': test_auc,
        'best_val_auc': best_auc,
        'classification_report': report,
        'config': vars(args)
    }
    
    with open(exp_dir / 'final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    writer.close()
    logger.info(f'Training completed! Results saved to: {exp_dir}')

if __name__ == '__main__':
    main()
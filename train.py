"""
Training script for UNet-ResNet50 change detection model
Optimized for CPU processing (Intel i7 11th Gen)
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, jaccard_score

from config import *
from model import create_model
from data_loader import get_data_loaders

# Create necessary directories
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


class DiceLoss(nn.Module):
    """Dice Loss for binary segmentation"""
    
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        # Reshape tensors
        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)
        
        # Calculate Dice loss
        intersection = (predictions * targets).sum()
        dice = (2. * intersection + self.smooth) / (predictions.sum() + targets.sum() + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined CrossEntropy and Dice Loss"""
    
    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
    
    def forward(self, predictions, targets):
        # Reshape targets for cross entropy
        ce = self.ce_loss(predictions, targets)
        
        # Get softmax predictions for dice loss
        probs = torch.softmax(predictions, dim=1)
        dice = self.dice_loss(probs[:, 1], targets.float())
        
        return self.ce_weight * ce + self.dice_weight * dice


def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    predictions = []
    targets = []
    
    progress_bar = tqdm(train_loader, desc='Training')
    
    for batch_idx, (images, masks) in enumerate(progress_bar):
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Accumulate loss
        total_loss += loss.item()
        
        # Store predictions for metrics
        preds = torch.argmax(outputs, dim=1)
        predictions.extend(preds.cpu().numpy().flatten())
        targets.extend(masks.cpu().numpy().flatten())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, average='binary', zero_division=0)
    iou = jaccard_score(targets, predictions, average='binary', zero_division=0)
    
    return avg_loss, accuracy, f1, iou


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc='Validation')
        
        for images, masks in progress_bar:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Accumulate loss
            total_loss += loss.item()
            
            # Store predictions for metrics
            preds = torch.argmax(outputs, dim=1)
            predictions.extend(preds.cpu().numpy().flatten())
            targets.extend(masks.cpu().numpy().flatten())
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, average='binary', zero_division=0)
    iou = jaccard_score(targets, predictions, average='binary', zero_division=0)
    
    return avg_loss, accuracy, f1, iou


def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': metrics['val_loss'],
        'val_f1': metrics['val_f1'],
        'val_iou': metrics['val_iou']
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")


def plot_training_history(history, save_path):
    """Plot and save training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Acc')
    axes[0, 1].plot(history['val_acc'], label='Val Acc')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # F1 Score
    axes[1, 0].plot(history['train_f1'], label='Train F1')
    axes[1, 0].plot(history['val_f1'], label='Val F1')
    axes[1, 0].set_title('F1 Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # IoU
    axes[1, 1].plot(history['train_iou'], label='Train IoU')
    axes[1, 1].plot(history['val_iou'], label='Val IoU')
    axes[1, 1].set_title('IoU Score')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('IoU')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history saved: {save_path}")


def main():
    """Main training function"""
    print("=" * 70)
    print("AI-Driven Urban Change Detection - Model Training")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print("=" * 70)
    
    # Check if dataset exists
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Training data not found at {TRAIN_DIR}")
        print("Please ensure the LEVIR-CD dataset is properly organized.")
        return
    
    # Get data loaders
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader = get_data_loaders(
        DATASET_PATH,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        augment=USE_AUGMENTATION
    )
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(num_classes=NUM_CLASSES, pretrained=False)
    model.to(DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Define loss and optimizer
    criterion = CombinedLoss()
    
    if OPTIMIZER == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    
    # Learning rate scheduler
    if SCHEDULER_TYPE == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=SCHEDULER_STEP_SIZE, 
            gamma=SCHEDULER_GAMMA
        )
    else:
        scheduler = None
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_f1': [], 'val_f1': [],
        'train_iou': [], 'val_iou': []
    }
    
    best_f1 = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Training loop
    print("\nStarting training...")
    start_time = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 70)
        
        # Train
        train_loss, train_acc, train_f1, train_iou = train_epoch(
            model, train_loader, optimizer, criterion, DEVICE
        )
        
        # Validate
        val_loss, val_acc, val_f1, val_iou = validate(
            model, val_loader, criterion, DEVICE
        )
        
        # Update learning rate
        if scheduler:
            scheduler.step()
        
        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_iou'].append(val_iou)
        history['val_f1'].append(val_f1)
        
        # Print metrics
        print(f"\nTrain - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}, IoU: {train_iou:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}, IoU: {val_iou:.4f}")
        
        # Save checkpoint
        if epoch % CHECKPOINT_SAVE_INTERVAL == 0:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pt')
            metrics = {'val_loss': val_loss, 'val_f1': val_f1, 'val_iou': val_iou}
            save_checkpoint(model, optimizer, epoch, metrics, checkpoint_path)
        
        # Save best model
        if SAVE_BEST_ONLY:
            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_counter = 0
                save_checkpoint(model, optimizer, epoch, 
                              {'val_loss': val_loss, 'val_f1': val_f1, 'val_iou': val_iou},
                              MODEL_PATH)
                print(f"Best model saved with F1: {best_f1:.4f}")
            else:
                patience_counter += 1
                
                if patience_counter >= EARLY_STOPPING_PATIENCE:
                    print(f"\nEarly stopping after {epoch} epochs")
                    break
    
    # Training complete
    end_time = time.time()
    training_time = (end_time - start_time) / 3600  # Convert to hours
    
    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Total time: {training_time:.2f} hours")
    print(f"Best F1 score: {best_f1:.4f}")
    print("=" * 70)
    
    # Plot and save training history
    if SAVE_TRAINING_HISTORY:
        history_path = os.path.join(CHECKPOINT_DIR, 'training_history.png')
        plot_training_history(history, history_path)
    
    print("\nTraining finished successfully!")


if __name__ == '__main__':
    main()


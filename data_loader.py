"""
Data loader and preprocessing utilities for LEVIR-CD dataset
Optimized for CPU processing
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2


class LEVIRCDDataset(Dataset):
    """
    Dataset class for LEVIR-CD bitemporal change detection dataset.
    Loads image pairs and their corresponding ground truth masks.
    """
    
    def __init__(self, data_dir, split='train', transform=None, augment=False):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Root directory of the dataset
            split: 'train', 'val', or 'test'
            transform: Optional preprocessing transforms
            augment: Whether to apply data augmentation
        """
        self.data_dir = data_dir
        self.split = split
        self.augment = augment
        
        # Determine the correct directory based on split
        if split == 'test':
            self.before_dir = os.path.join(data_dir, 'Testing_data', 'A')
            self.after_dir = os.path.join(data_dir, 'Testing_data', 'B')
            self.label_dir = os.path.join(data_dir, 'Testing_data', 'label')
        elif split == 'val':
            self.before_dir = os.path.join(data_dir, 'Training_data', 'val', 'A')
            self.after_dir = os.path.join(data_dir, 'Training_data', 'val', 'B')
            self.label_dir = os.path.join(data_dir, 'Training_data', 'val', 'label')
        else:  # train
            self.before_dir = os.path.join(data_dir, 'Training_data', 'A')
            self.after_dir = os.path.join(data_dir, 'Training_data', 'B')
            self.label_dir = os.path.join(data_dir, 'Training_data', 'label')
        
        # Get list of image files
        self.image_files = sorted([f for f in os.listdir(self.before_dir) 
                                  if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        # Define augmentation pipeline
        if augment:
            self.aug_transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Transpose(p=0.5),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),
                    A.RandomGamma(gamma_limit=(80, 120), p=1),
                ], p=0.5),
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0), p=1),
                    A.GaussianBlur(blur_limit=3, p=1),
                ], p=0.3),
            ])
        else:
            self.aug_transform = None
        
        # Standard transformation to tensor
        self.to_tensor = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Get a single data sample.
        
        Returns:
            image_pair: Concatenated before and after images (6 channels)
            mask: Ground truth change mask
        """
        # Load images
        before_path = os.path.join(self.before_dir, self.image_files[idx])
        after_path = os.path.join(self.after_dir, self.image_files[idx])
        mask_path = os.path.join(self.label_dir, self.image_files[idx])
        
        # Read images
        before_img = np.array(Image.open(before_path).convert('RGB'))
        after_img = np.array(Image.open(after_path).convert('RGB'))
        
        # Read mask (convert to binary)
        mask = np.array(Image.open(mask_path).convert('L'))
        mask = (mask > 128).astype(np.uint8)  # Binary threshold
        
        # Apply augmentation to all three images
        # Apply augmentation if enabled
        if self.augment and self.aug_transform is not None:
            augmented = self.aug_transform(image=before_img, image0=after_img, mask=mask)
            before_img = augmented['image']
            after_img = augmented['image0']
            mask = augmented['mask']
        
        # Convert to tensor
        before_tensor = self.to_tensor(image=before_img)['image']
        after_tensor = self.to_tensor(image=after_img)['image']
        mask_tensor = torch.from_numpy(mask).long()
        
        # Concatenate images along channel dimension
        image_pair = torch.cat([before_tensor, after_tensor], dim=0)
        
        return image_pair, mask_tensor


def get_data_loaders(data_dir, batch_size=2, num_workers=2, augment=True):
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        data_dir: Root directory of the dataset
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        augment: Whether to apply data augmentation
        
    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
    """
    # Create datasets
    train_dataset = LEVIRCDDataset(data_dir, split='train', augment=augment)
    val_dataset = LEVIRCDDataset(data_dir, split='val', augment=False)
    test_dataset = LEVIRCDDataset(data_dir, split='test', augment=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # Not needed for CPU
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, val_loader, test_loader


def load_image_pair(image_a_path, image_b_path):
    """
    Load and preprocess a pair of images for inference.
    
    Args:
        image_a_path: Path to first image
        image_b_path: Path to second image
        
    Returns:
        image_tensor: Preprocessed image tensor (1, 6, H, W)
    """
    # Load images
    before_img = np.array(Image.open(image_a_path).convert('RGB'))
    after_img = np.array(Image.open(image_b_path).convert('RGB'))
    
    # Resize to model input size
    transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    before_tensor = transform(image=before_img)['image']
    after_tensor = transform(image=after_img)['image']
    
    # Concatenate and add batch dimension
    image_pair = torch.cat([before_tensor, after_tensor], dim=0).unsqueeze(0)
    
    return image_pair


if __name__ == '__main__':
    # Test data loader
    print("Testing data loader...")
    
    data_dir = 'Dataset'
    
    # Check if dataset exists
    if not os.path.exists(data_dir):
        print(f"Dataset directory not found: {data_dir}")
        print("Please ensure the LEVIR-CD dataset is properly organized.")
    else:
        # Test with a small batch
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir, 
            batch_size=2, 
            num_workers=0,  # Use 0 for debugging
            augment=False
        )
        
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print(f"Test samples: {len(test_loader.dataset)}")
        
        # Get a sample
        for image_pair, mask in train_loader:
            print(f"Image pair shape: {image_pair.shape}")
            print(f"Mask shape: {mask.shape}")
            print("Data loader test completed successfully!")
            break


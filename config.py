"""
Configuration settings for AI-Driven Urban Change Detection System
Optimized for CPU processing (Intel Iris Xe Graphics)
"""

import os
import torch

# Device Configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# If no CUDA GPU available, use CPU (optimized for Intel i7 11th Gen)
if DEVICE == 'cpu':
    # Set number of CPU threads for optimal performance
    torch.set_num_threads(4)  # Adjust based on your i7 cores

# Model Configuration
MODEL_NAME = 'unet_resnet50'
MODEL_PATH = os.path.join('models', 'best_model.pt')
INPUT_SIZE = (512, 512)  # Smaller input for CPU processing
NUM_CLASSES = 2  # Change/No Change
NUM_CHANNELS = 3  # RGB
ENCODER_WEIGHTS = None  # Start from scratch for custom training

# Training Configuration (CPU optimized)
BATCH_SIZE = 2  # Reduced for CPU/memory constraints
LEARNING_RATE = 0.001
EPOCHS = 30  # Reduced for faster training on CPU
NUM_WORKERS = 2  # CPU workers for data loading
PIN_MEMORY = False  # Not needed for CPU

# Loss and Optimizer
LOSS_TYPE = 'combined'  # CrossEntropy + Dice Loss
OPTIMIZER = 'adam'
SCHEDULER_TYPE = 'step'
SCHEDULER_STEP_SIZE = 10
SCHEDULER_GAMMA = 0.5

# Dataset Configuration
DATASET_PATH = 'Dataset'
TRAIN_DIR = os.path.join(DATASET_PATH, 'Training_data')
TEST_DIR = os.path.join(DATASET_PATH, 'Testing_data')
VAL_DIR = os.path.join(TRAIN_DIR, 'val')

# Data Augmentation
USE_AUGMENTATION = True
AUGMENTATION_PROBABILITY = 0.5

# Validation Configuration
VAL_SPLIT = 0.2  # 20% for validation
SAVE_BEST_ONLY = True
EARLY_STOPPING_PATIENCE = 10

# Web Application Configuration
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB max file size
SECRET_KEY = 'your-secret-key-change-in-production'

# Demo Mode (UI works without trained model)
DEMO_MODE = False  # Set to False since we have a trained model
DEMO_THRESHOLD = 30  # Pixel diff threshold for demo mask generation (0-255)

# Flask Configuration
FLASK_HOST = '127.0.0.1'
FLASK_PORT = 5000
FLASK_DEBUG = True

# Performance Settings (CPU Optimized)
INFERENCE_TIME_WARNING = 10.0  # Warn if inference takes longer than 10 seconds
ENABLE_MULTIPROCESSING = True

# Model Checkpointing
CHECKPOINT_DIR = 'models'
CHECKPOINT_SAVE_INTERVAL = 5  # Save every 5 epochs
LOAD_CHECKPOINT = False
CHECKPOINT_PATH = None

# Logging
LOG_DIR = 'logs'
LOG_LEVEL = 'INFO'
SAVE_TRAINING_HISTORY = True

# Visualization
SAVE_SAMPLE_PREDICTIONS = True
NUM_SAMPLE_PREDICTIONS = 10

# CPU-Specific Optimizations
USE_TORCH_NATIVE = True  # Use native PyTorch operations
ENABLE_PROFILING = False  # Enable code profiling



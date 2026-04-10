# AI-Based Monitoring of Urban Development using high resolution drone imagery

A deep learning-based system for detecting urban changes using satellite imagery, built with PyTorch and Flask for academic research at CMR Technical Campus.

## 🚀 Project Overview

This project implements an AI-powered system that detects urban changes (construction, deforestation, road expansions, etc.) by comparing bitemporal satellite images using a UNet-ResNet50 deep learning model trained on the LEVIR-CD dataset.

### Key Features

- **Deep Learning Model**: UNet-ResNet50 architecture for accurate change detection
- **Web Interface**: User-friendly Flask web application for image upload and results visualization
- **Real-time Processing**: GPU-accelerated inference using NVIDIA RTX 3060
- **Detailed Reports**: Comprehensive analysis including change type, confidence scores, and visualizations
- **Multiple Formats**: Support for PNG, JPG, and JPEG image formats

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Training](#model-training)
- [API Documentation](#api-documentation)
- [Hardware Requirements](#hardware-requirements)
- [Troubleshooting](#troubleshooting)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)

## 🛠 Installation

### Prerequisites

- Python 3.7 or higher
- NVIDIA GPU with CUDA support (recommended) or CPU
- 8GB+ RAM (16GB recommended)
- 10GB+ free storage

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd "AI Based Urban Monitoring"
```

### Step 2: Install Dependencies

**Option A: Automated Setup (Recommended)**

**Windows:**
```bash
setup.bat
```

**Linux/Mac:**
```bash
chmod +x setup.sh
./setup.sh
```

This will:
- Create a virtual environment
- Install all required dependencies
- Set up the project structure

**Option B: Manual Setup**

1. Create virtual environment (recommended):
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import flask, cv2, PIL, numpy; print('All dependencies installed successfully!')"
```

**Note for VS Code users:** Make sure to select the correct Python interpreter (the one in your virtual environment) by pressing `Ctrl+Shift+P` and selecting "Python: Select Interpreter".

## 🚀 Quick Start

### Prerequisites
- **Trained Model**: The model has been trained and saved at `models/best_model.pt`
- **Model Performance**: 
  - Accuracy: 97.84%
  - F1 Score: 0.7505
  - IoU Score: 0.6006

### Option 1: Windows Batch Files (Recommended)

**Start the System:**
```bash
start_system.bat
```

### Option 2: Manual Command

**Start Web Application:**
```bash
python app.py
```

The application will be available at `http://localhost:5000`

**Note**: The model is already trained. If you need to retrain, use `python train.py` or `train_model.bat`

### 3. Use the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Click "Upload Images" to upload two satellite images
3. Click "Detect Changes" to process the images
4. View the detailed results and visualizations

## 📁 Project Structure

```
AI Based Urban Monitroing _ Review-1/
├── Dataset/
│   ├── Training_data/
│   │   ├── A/                    # Before images (445 files)
│   │   ├── B/                    # After images (445 files)
│   │   └── label/                # Ground truth masks (445 files)
│   └── Testing_data/
│       ├── A/                    # Test before images (128 files)
│       ├── B/                    # Test after images (128 files)
│       └── label/                # Test ground truth masks (128 files)
├── models/                       # Trained model storage
├── uploads/                      # Temporary upload directory
├── static/
│   ├── css/
│   │   └── style.css            # Custom CSS styles
│   ├── js/
│   │   └── main.js              # JavaScript functionality
│   └── images/                  # Static images
├── templates/
│   ├── base.html                # Base template
│   ├── index.html               # Home page
│   ├── upload.html              # Upload page
│   ├── result.html              # Results page
│   ├── about.html               # About page
│   └── demo.html                # Demo page
├── app.py                       # Flask web application
├── model.py                     # UNet-ResNet50 model definition
├── data_loader.py               # Data loading and preprocessing
├── train.py                     # Model training script
├── config.py                    # Configuration settings
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 💻 Usage

### Web Interface

1. **Home Page**: Overview of the system and features
2. **Upload Page**: Upload two satellite images for change detection
3. **Results Page**: View detailed analysis and visualizations
4. **Demo Page**: Try the system with sample images
5. **About Page**: Technical details and project information

### Command Line Usage

```bash
# Train the model
python train.py

# Run the web application
python app.py

# Test data loading
python data_loader.py

# Test model creation
python model.py
```

### API Usage

```python
import requests

# Upload images for change detection
files = {
    'image_a': open('before.png', 'rb'),
    'image_b': open('after.png', 'rb')
}

response = requests.post('http://localhost:5000/api/predict', files=files)
result = response.json()

print(f"Change type: {result['change_type']}")
print(f"Confidence: {result['average_confidence']}")
```

## 🧠 Model Training

### Current Model Status

✅ **Model Trained Successfully**
- **Model File**: `models/best_model.pt`
- **Architecture**: UNet-ResNet50
- **Training Epochs**: 12 epochs
- **Best Validation F1**: 0.7505
- **Final Performance**:
  - Accuracy: 97.84%
  - F1 Score: 0.7505
  - IoU Score: 0.6006

### Dataset

The model was trained on the LEVIR-CD dataset:
- **637 high-resolution image pairs** (1024x1024 pixels, resized to 512x512)
- **0.5m/pixel resolution** from Google Earth
- **Time period**: 2002-2018
- **Coverage**: 20 Texas regions
- **Change types**: Construction, deforestation, road expansion, urban growth
- **Training samples**: 445 pairs
- **Validation samples**: 64 pairs
- **Test samples**: 128 pairs

### Training Configuration

```python
# Training parameters used
BATCH_SIZE = 1  # Optimized for memory constraints
LEARNING_RATE = 0.001
EPOCHS = 15
INPUT_SIZE = (512, 512)
NUM_CLASSES = 2  # Change/No Change
```

### Training Process

1. **Loss Function**: Combined CrossEntropy + Dice Loss
2. **Optimizer**: Adam with StepLR scheduler
3. **Validation**: 20% of training data used for validation
4. **Early Stopping**: Patience of 10 epochs
5. **Model Saving**: Best model saved based on validation F1-score

### Retraining

To retrain the model:
```bash
python train.py
# or
train_model.bat
```

## 🔧 API Documentation

### Endpoints

#### POST `/api/predict`

Upload two images for change detection.

**Request:**
- `image_a`: Before image file (PNG/JPG/JPEG)
- `image_b`: After image file (PNG/JPG/JPEG)

**Response:**
```json
{
    "timestamp": "2025-09-13 13:40:00",
    "change_type": "Major changes detected",
    "change_ratio": 0.15,
    "change_pixels": 393216,
    "total_pixels": 262144,
    "average_confidence": 0.85,
    "change_regions": [
        {
            "id": 1,
            "area": 5000,
            "bbox": [100, 150, 200, 300],
            "confidence": 0.92
        }
    ],
    "processing_time": 2.3,
    "model_confidence": "High"
}
```

## 💻 Hardware Requirements

### Minimum Requirements
- **CPU**: Intel i5 or AMD Ryzen 5
- **RAM**: 8GB
- **Storage**: 100GB available space
- **GPU**: Any CUDA-compatible GPU (optional but recommended)

### Recommended Configuration
- **CPU**: Intel i7 or AMD Ryzen 7
- **RAM**: 16-32GB
- **Storage**: 500GB SSD
- **GPU**: NVIDIA RTX 3060 or better
- **OS**: Windows 10/11, Ubuntu 18.04+

### Performance Benchmarks

| Hardware | Training Time | Inference Time | Memory Usage |
|----------|---------------|----------------|--------------|
| RTX 3060 | ~2 hours | ~2.3 seconds | ~8GB |
| RTX 3080 | ~1.5 hours | ~1.8 seconds | ~10GB |
| CPU Only | ~8 hours | ~15 seconds | ~4GB |

## 🐛 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Reduce batch size in config.py
BATCH_SIZE = 2  # or 1
```

#### 2. Model Not Found Error
```bash
# The model should be at models/best_model.pt
# If missing, train the model first:
python train.py
```

#### 3. File Upload Issues
- Ensure files are in PNG, JPG, or JPEG format
- Check file size is under 16MB
- Verify file permissions

#### 4. Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Debug Mode

Enable debug mode for detailed error messages:

```python
# In app.py
app.run(debug=True, host='0.0.0.0', port=5000)
```

### Logging

Check console output for detailed error messages and processing information.

## 🔮 Future Enhancements

### Planned Features
- [ ] Integration with Mini Hi-UCD dataset
- [ ] Real-time processing capabilities
- [ ] Multi-scale change detection
- [ ] 3D change visualization
- [ ] Mobile application
- [ ] Georeferenced mapping integration
- [ ] Change trend analysis over time
- [ ] Automated report generation
- [ ] API for third-party integration
- [ ] Cloud deployment and scaling

### Research Directions
- [ ] Transformer-based architectures
- [ ] Few-shot learning for new change types
- [ ] Temporal sequence analysis
- [ ] Multi-modal data fusion
- [ ] Uncertainty quantification

## 🤝 Contributing

This is an academic project for CMR Technical Campus. For contributions:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is developed for academic purposes at CMR Technical Campus, India.

## 📞 Support

For technical support or questions:
- **Institution**: CMR Technical Campus
- **Course**: CSE (AI & ML)
- **Review Date**: September 13, 2025

## 🙏 Acknowledgments

- **Dataset**: LEVIR-CD dataset for providing high-quality satellite imagery
- **Frameworks**: PyTorch, Flask, OpenCV, and Bootstrap
- **Institution**: CMR Technical Campus for academic support
- **Hardware**: NVIDIA for GPU acceleration support

---

**Note**: This project is designed for academic demonstration and research purposes. For production use, additional testing, optimization, and security measures would be required.




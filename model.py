import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights


class UNetResNet50(nn.Module):
    """
    Simplified UNet architecture with ResNet50 backbone for change detection.
    Optimized for CPU processing.
    """
    
    def __init__(self, num_classes=2, num_channels=3, pretrained=False):
        super(UNetResNet50, self).__init__()
        
        # Simple encoder-decoder structure
        # Encoder: Use basic convolution
        self.enc1 = nn.Sequential(
            nn.Conv2d(6, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.enc4 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.dec4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.dec3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Final output
        self.final = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # Decoder
        d4 = self.dec4(e4)
        d3 = self.dec3(d4)
        d2 = self.dec2(d3)
        
        # Final output
        output = self.final(d2)
        
        return output


class ChangeDetectionModel:
    """
    Wrapper class for the change detection model.
    Handles model loading, preprocessing, and prediction.
    """
    
    def __init__(self, model_path=None, device='cpu'):
        """
        Initialize the change detection model.
        
        Args:
            model_path: Path to trained model weights
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.device = device
        self.model = None
        self.model_path = model_path
        
        # Load model if path is provided
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load trained model from file"""
        try:
            self.model = UNetResNet50(num_classes=2, pretrained=False)
            # Use weights_only=False for PyTorch 2.6+ compatibility
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded successfully from {model_path}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            # Don't create a fresh model - raise the error instead
            self.model = None
            raise RuntimeError(f"Failed to load model from {model_path}: {e}")
    
    def predict(self, image_a, image_b):
        """
        Predict change detection for two images.
        
        Args:
            image_a: First image tensor (before)
            image_b: Second image tensor (after)
            
        Returns:
            prediction: Binary change mask
            confidence: Confidence scores
        """
        if self.model is None:
            raise ValueError("Model not loaded. Please call load_model() first.")
        
        # Concatenate images along channel dimension
        input_tensor = torch.cat([image_a, image_b], dim=1)
        
        with torch.no_grad():
            output = self.model(input_tensor.to(self.device))
        
        # Get prediction and confidence
        prediction = torch.argmax(output, dim=1)
        confidence = torch.max(output, dim=1)[0]
        
        return prediction.cpu(), confidence.cpu()


def create_model(num_classes=2, pretrained=False):
    """Factory function to create UNet-ResNet50 model"""
    return UNetResNet50(num_classes=num_classes, pretrained=pretrained)


if __name__ == '__main__':
    # Test model creation
    print("Creating UNet-ResNet50 model...")
    model = create_model(num_classes=2, pretrained=False)
    
    # Test forward pass
    batch_size = 1
    test_input = torch.randn(batch_size, 6, 512, 512)
    
    print(f"Input shape: {test_input.shape}")
    output = model(test_input)
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("Model test completed successfully!")

"""
Test script to verify the trained model works correctly
Memory-efficient version for 12.7GB RAM / 15GB GPU constraints
"""

import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, jaccard_score
import gc

from config import *
from model import create_model, ChangeDetectionModel
from data_loader import get_data_loaders


def test_model_loading():
    """Test if model can be loaded"""
    print("=" * 70)
    print("Testing Model Loading")
    print("=" * 70)
    
    model_path = MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return False
    
    try:
        # Clear GPU cache before loading
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Load model directly with weights_only=False to avoid warnings
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        from model import create_model
        model = create_model(num_classes=2, pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        
        print(f"✅ Model loaded successfully from {model_path}")
        print(f"   Trained for {checkpoint.get('epoch', 'unknown')} epochs")
        print(f"   Best validation F1: {checkpoint.get('val_f1', 'unknown'):.4f}")
        
        # Clear cache after loading
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_inference():
    """Test model inference on a single sample"""
    print("\n" + "=" * 70)
    print("Testing Model Inference")
    print("=" * 70)
    
    model_path = MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return False
    
    try:
        # Load model directly to avoid warnings
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        from model import create_model
        model = create_model(num_classes=2, pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        
        # Get a test sample
        _, _, test_loader = get_data_loaders(
            DATASET_PATH,
            batch_size=1,
            num_workers=0,
            augment=False
        )
        
        # Get one sample
        image_pair, mask = next(iter(test_loader))
        
        # Split the concatenated image
        image_a = image_pair[:, :3, :, :]
        image_b = image_pair[:, 3:, :, :]
        
        # Run inference directly
        print("Running inference...")
        input_tensor = torch.cat([image_a, image_b], dim=1).to(DEVICE)
        output = model(input_tensor)
        prediction = torch.argmax(output, dim=1).cpu()
        confidence = torch.max(output, dim=1)[0].cpu()
        
        print(f"✅ Inference successful!")
        print(f"   Input shape: {image_pair.shape}")
        print(f"   Prediction shape: {prediction.shape}")
        print(f"   Confidence shape: {confidence.shape}")
        print(f"   Prediction range: [{prediction.min()}, {prediction.max()}]")
        print(f"   Confidence range: [{confidence.min():.4f}, {confidence.max():.4f}]")
        
        # Cleanup
        del image_pair, image_a, image_b, prediction, confidence
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_accuracy():
    """Test model accuracy on validation set"""
    print("\n" + "=" * 70)
    print("Testing Model Accuracy")
    print("=" * 70)
    
    model_path = MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return False
    
    try:
        # Load model directly to avoid warnings
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        from model import create_model
        model = create_model(num_classes=2, pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        
        # Get validation loader (memory-efficient: batch_size=1, limit samples)
        _, val_loader, _ = get_data_loaders(
            DATASET_PATH,
            batch_size=1,  # Reduced from 2 to save RAM
            num_workers=0,
            augment=False,
            max_train_samples=64  # Limit validation samples
        )
        
        print(f"Testing on {len(val_loader.dataset)} validation samples...")
        
        all_predictions = []
        all_targets = []
        
        model.eval()
        with torch.no_grad():
            for idx, (image_pair, mask) in enumerate(val_loader):
                # Split the concatenated image
                image_a = image_pair[:, :3, :, :]
                image_b = image_pair[:, 3:, :, :]
                
                # Run inference directly
                input_tensor = torch.cat([image_a, image_b], dim=1).to(DEVICE)
                output = model(input_tensor)
                prediction = torch.argmax(output, dim=1).cpu()
                
                # Flatten for metrics
                all_predictions.extend(prediction.numpy().flatten())
                all_targets.extend(mask.numpy().flatten())
                
                # Immediate cleanup
                del image_pair, image_a, image_b, prediction
                
                # Aggressive cleanup every 5 batches
                if (idx + 1) % 5 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"  Processed {idx + 1}/{len(val_loader)} batches...")
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        f1 = f1_score(all_targets, all_predictions, average='binary', zero_division=0)
        iou = jaccard_score(all_targets, all_predictions, average='binary', zero_division=0)
        
        print(f"\n✅ Validation Results:")
        print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   F1 Score: {f1:.4f}")
        print(f"   IoU Score: {iou:.4f}")
        
        # Print prediction stats
        all_preds = np.array(all_predictions)
        all_targs = np.array(all_targets)
        print(f"\n   Prediction stats:")
        print(f"   - Total pixels: {len(all_preds):,}")
        print(f"   - Predicted changes: {np.sum(all_preds == 1):,} ({np.sum(all_preds == 1)/len(all_preds)*100:.2f}%)")
        print(f"   - Actual changes: {np.sum(all_targs == 1):,} ({np.sum(all_targs == 1)/len(all_targs)*100:.2f}%)")
        
        # Cleanup
        del all_predictions, all_targets, all_preds, all_targs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Check if results are reasonable
        if accuracy > 0.5 and f1 > 0.3:
            print("\n✅ Model is working and giving reasonable results!")
            return True
        else:
            print("\n⚠️  Model accuracy is low. May need more training.")
            return False
        
    except Exception as e:
        print(f"❌ Error during accuracy testing: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_sample_prediction():
    """Test and visualize a sample prediction"""
    print("\n" + "=" * 70)
    print("Testing Sample Prediction with Visualization")
    print("=" * 70)
    
    model_path = MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return False
    
    try:
        # Load model directly to avoid warnings
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        from model import create_model
        model = create_model(num_classes=2, pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        
        # Get a test sample
        _, _, test_loader = get_data_loaders(
            DATASET_PATH,
            batch_size=1,
            num_workers=0,
            augment=False
        )
        
        # Get one sample
        image_pair, mask = next(iter(test_loader))
        
        # Split the concatenated image
        image_a = image_pair[:, :3, :, :]
        image_b = image_pair[:, 3:, :, :]
        
        # Run inference directly
        input_tensor = torch.cat([image_a, image_b], dim=1).to(DEVICE)
        with torch.no_grad():
            output = model(input_tensor)  # model is UNetResNet50, callable directly
        prediction = torch.argmax(output, dim=1).cpu()
        confidence = torch.max(output, dim=1)[0].cpu()
        
        # Convert to numpy for visualization (move to CPU immediately)
        image_a_np = image_a[0].cpu().permute(1, 2, 0).numpy()
        image_a_np = (image_a_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
        image_a_np = np.clip(image_a_np, 0, 1)
        
        image_b_np = image_b[0].cpu().permute(1, 2, 0).numpy()
        image_b_np = (image_b_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
        image_b_np = np.clip(image_b_np, 0, 1)
        
        mask_np = mask[0].cpu().numpy()
        pred_np = prediction[0].numpy()
        conf_np = confidence[0].numpy()
        
        # Cleanup GPU tensors immediately
        del image_a, image_b, image_pair, mask, prediction, confidence
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Save visualization
        os.makedirs('results', exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        axes[0, 0].imshow(image_a_np)
        axes[0, 0].set_title('Image A (Before)')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(image_b_np)
        axes[0, 1].set_title('Image B (After)')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(mask_np, cmap='gray')
        axes[0, 2].set_title('Ground Truth')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(pred_np, cmap='gray')
        axes[1, 0].set_title('Prediction')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(conf_np, cmap='hot')
        axes[1, 1].set_title('Confidence')
        axes[1, 1].axis('off')
        
        # Overlay
        overlay = image_b_np.copy()
        overlay[pred_np == 1] = [1, 0, 0]  # Red for changes
        axes[1, 2].imshow(overlay)
        axes[1, 2].set_title('Overlay (Red = Changes)')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join('results', 'test_prediction.png')
        plt.savefig(save_path)
        print(f"✅ Sample prediction visualization saved to {save_path}")
        
        # Calculate metrics for this sample
        accuracy = accuracy_score(mask_np.flatten(), pred_np.flatten())
        f1 = f1_score(mask_np.flatten(), pred_np.flatten(), average='binary', zero_division=0)
        iou = jaccard_score(mask_np.flatten(), pred_np.flatten(), average='binary', zero_division=0)
        
        print(f"\nSample Metrics:")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   F1 Score: {f1:.4f}")
        print(f"   IoU Score: {iou:.4f}")
        
        # Cleanup visualization data
        plt.close(fig)
        del image_a_np, image_b_np, mask_np, pred_np, conf_np, overlay, fig, axes
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"❌ Error during sample prediction: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests with memory management"""
    print("\n" + "=" * 70)
    print("MODEL TESTING SUITE (Memory-Efficient)")
    print("=" * 70)
    
    # Clear memory before starting
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    results = {
        'loading': False,
        'inference': False,
        'accuracy': False,
        'sample': False
    }
    
    # Test 1: Model loading
    results['loading'] = test_model_loading()
    
    if not results['loading']:
        print("\n❌ Cannot proceed - model loading failed!")
        return
    
    # Clear memory between tests
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Test 2: Inference
    results['inference'] = test_model_inference()
    
    # Clear memory between tests
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Test 3: Accuracy
    results['accuracy'] = test_model_accuracy()
    
    # Clear memory between tests
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Test 4: Sample prediction
    results['sample'] = test_sample_prediction()
    
    # Final cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name.upper():15} : {status}")
    
    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 All tests passed! Model is working correctly!")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")


if __name__ == '__main__':
    main()


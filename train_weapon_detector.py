"""
YOLOv8 Weapon Detection Training Script

This script trains YOLOv8 models (nano, small, medium) for weapon detection
with optimized hyperparameters and GPU acceleration.

Features:
- Trains YOLOv8n, YOLOv8s, YOLOv8m models
- 50 epochs with early stopping
- GPU acceleration (CUDA)
- Hyperparameter tuning
- Model comparison and evaluation
- TensorBoard logging

Usage:
    python train_weapon_detector.py
    
    # Train specific model only:
    python train_weapon_detector.py --model yolov8m
    
    # Custom epochs:
    python train_weapon_detector.py --epochs 80
"""

import os
# Enforce offline telemetry disabled when running training
os.environ.setdefault('WANDB_DISABLED', 'true')
os.environ.setdefault('WANDB_MODE', 'offline')
import argparse
import torch
import yaml
from ultralytics import YOLO
from datetime import datetime
import json

# Configuration
DATASET_PATH = "./datasets/weapons"
DATA_YAML = os.path.join(DATASET_PATH, "data.yaml")
OUTPUT_DIR = "./models/trained"
RUNS_DIR = "./runs"

# Training configurations
MODELS_CONFIG = {
    'yolov8n': {
        'name': 'YOLOv8 Nano',
        'base_model': 'yolov8n.pt',
        'img_size': 640,
        'batch_size': 16,
        'description': 'Fastest, lowest accuracy - Good for edge devices'
    },
    'yolov8s': {
        'name': 'YOLOv8 Small', 
        'base_model': 'yolov8s.pt',
        'img_size': 512,          # reduced default to help fit 6GB GPUs
        'batch_size': 8,          # lower batch size to avoid OOM
        'description': 'Balanced speed and accuracy'
    },
    'yolov8m': {
        'name': 'YOLOv8 Medium',
        'base_model': 'yolov8m.pt',
        'img_size': 512,   # reduced from 640 to help fit 6GB GPUs
        'batch_size': 4,    # lowered batch size to reduce memory usage
        'description': 'Best accuracy, slower - Recommended for production'
    }
}

def check_gpu():
    """Check if GPU is available for training."""
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print("⚠️  No GPU detected. Training will use CPU (much slower)")
        print("   Consider using Google Colab or a GPU-enabled machine")
        return False

def verify_dataset():
    """Verify dataset exists and is properly formatted."""
    print("\n📂 Verifying dataset...")
    
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Dataset not found at: {DATASET_PATH}")
        print("   Please run: python download_dataset.py")
        return False
    
    if not os.path.exists(DATA_YAML):
        print(f"❌ data.yaml not found at: {DATA_YAML}")
        return False
    
    # Load and display dataset info
    with open(DATA_YAML, 'r') as f:
        data = yaml.safe_load(f)
    
    print(f"✅ Dataset verified!")
    print(f"   Classes: {data.get('names', [])}")
    print(f"   Number of classes: {data.get('nc', 'N/A')}")
    
    # Check train/val paths
    for split in ['train', 'val', 'test']:
        split_path = data.get(split, '')
        if split_path:
            # Handle relative paths
            if not os.path.isabs(split_path):
                split_path = os.path.join(DATASET_PATH, split_path)
            
            if os.path.exists(split_path):
                num_images = len([f for f in os.listdir(split_path) 
                                if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   {split.capitalize()}: {num_images} images")
    
    return True

def create_optimized_hyperparameters():
    """
    Create optimized hyperparameters for weapon detection.
    Based on YOLOv8 best practices for small object detection.
    """
    return {
        # Optimizer
        'lr0': 0.01,              # Initial learning rate
        'lrf': 0.001,             # Final learning rate (lr0 * lrf)
        'momentum': 0.937,        # SGD momentum/Adam beta1
        'weight_decay': 0.0005,   # Optimizer weight decay
        'warmup_epochs': 3.0,     # Warmup epochs (fractions ok)
        'warmup_momentum': 0.8,   # Warmup initial momentum
        'warmup_bias_lr': 0.1,    # Warmup initial bias lr
        
        # Loss
        'box': 7.5,               # Box loss gain
        'cls': 0.5,               # Class loss gain  
        'dfl': 1.5,               # DFL loss gain
        
        # Data augmentation
        'hsv_h': 0.015,           # HSV-Hue augmentation
        'hsv_s': 0.7,             # HSV-Saturation augmentation
        'hsv_v': 0.4,             # HSV-Value augmentation
        'degrees': 0.0,           # Rotation (+/- deg)
        'translate': 0.1,         # Translation (+/- fraction)
        'scale': 0.5,             # Scale (+/- gain)
        'shear': 0.0,             # Shear (+/- deg)
        'perspective': 0.0,       # Perspective (+/- fraction)
        'flipud': 0.0,            # Flip up-down probability
        'fliplr': 0.5,            # Flip left-right probability
        'mosaic': 1.0,            # Mosaic augmentation probability
        'mixup': 0.0,             # Mixup augmentation probability
        'copy_paste': 0.0,        # Copy-paste augmentation probability
        
        # Advanced
        'close_mosaic': 10,       # Disable mosaic for final epochs
    }

def train_model(model_key, epochs=50, device='auto', weights=None):
    """
    Train a specific YOLOv8 model.
    
    Args:
        model_key (str): Model identifier (yolov8n, yolov8s, yolov8m)
        epochs (int): Number of training epochs
        device (str): Device to use ('auto', 'cpu', or cuda device number)
    
    Returns:
        dict: Training results and metrics
    """
    config = MODELS_CONFIG[model_key]
    
    print("\n" + "=" * 70)
    print(f"TRAINING: {config['name']}")
    print("=" * 70)
    print(f"Description: {config['description']}")
    print(f"Base Model: {config['base_model']}")
    print(f"Image Size: {config['img_size']}")
    print(f"Batch Size: {config['batch_size']}")
    print(f"Epochs: {epochs}")
    print("=" * 70)
    
    # Determine base model path (allow weights override for finetuning)
    base_model_path = weights if weights else config['base_model']
    if not os.path.exists(base_model_path):
        raise FileNotFoundError(
            f"Offline safety: required base model not found locally: '{base_model_path}'. "
            "Place the .pt file in the repository root, pass via --weights, or update MODELS_CONFIG to a local path."
        )

    # Load pretrained model
    model = YOLO(base_model_path)
    
    # Get optimized hyperparameters
    hyp = create_optimized_hyperparameters()
    
    # Training arguments
    train_args = {
        'data': DATA_YAML,
        'epochs': epochs,
        'imgsz': config['img_size'],
        'batch': config['batch_size'],
        'device': device,
        'workers': 4,
        'project': RUNS_DIR,
        'name': f'{model_key}_weapon_detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'AdamW',  # AdamW optimizer
        'verbose': True,
        'seed': 42,
        'deterministic': True,
        'single_cls': False,
        'rect': False,         # Rectangular training
        'cos_lr': True,        # Cosine learning rate scheduler
        'patience': 50,        # Early stopping patience (epochs)
        'save': True,
        'save_period': -1,     # Save checkpoint every x epochs (-1 to disable)
        'cache': False,        # Cache images for faster training
        'amp': False,          # Automatic Mixed Precision disabled to avoid AMP check issues
        'fraction': 1.0,       # Dataset fraction to train on
        'plots': True,         # Save training plots
        **hyp                  # Include hyperparameters
    }
    
    print(f"\n🚀 Starting training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Add PyTorch memory config to reduce fragmentation
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    # Attempt training with OOM handling: reduce batch size / imgsz and retry
    attempt = 0
    max_attempts = 3
    last_exception = None
    while attempt < max_attempts:
        try:
            print(f"\n--- Training attempt {attempt+1}/{max_attempts} ---")
            results = model.train(**train_args)

            # Save the best model
            output_path = os.path.join(OUTPUT_DIR, f'{model_key}_best.pt')
            os.makedirs(OUTPUT_DIR, exist_ok=True)

            # Copy best weights
            best_weights = os.path.join(results.save_dir, 'weights', 'best.pt')
            if os.path.exists(best_weights):
                import shutil
                shutil.copy(best_weights, output_path)
                print(f"\n✅ Best model saved to: {output_path}")

            # Validate the model
            print("\n📊 Running validation...")
            val_results = model.val()

            # Return results
            return {
                'model': model_key,
                'name': config['name'],
                'success': True,
                'save_dir': str(results.save_dir),
                'best_model_path': output_path,
                'metrics': {
                    'mAP50': float(val_results.box.map50),
                    'mAP50-95': float(val_results.box.map),
                    'precision': float(val_results.box.mp),
                    'recall': float(val_results.box.mr),
                }
            }

        except RuntimeError as e:
            last_exception = e
            msg = str(e).lower()
            if 'out of memory' in msg or 'cuda out of memory' in msg:
                print(f"\n⚠️ CUDA out of memory on attempt {attempt+1}: reducing batch/imgsz and retrying...")
                # Try to reduce memory usage
                # Halve the batch size (min 1)
                old_batch = train_args.get('batch', config['batch_size'])
                new_batch = max(1, old_batch // 2)
                train_args['batch'] = new_batch
                # Reduce image size if possible
                old_imgsz = train_args.get('imgsz', config['img_size'])
                new_imgsz = max(320, old_imgsz - 128)
                train_args['imgsz'] = new_imgsz
                # Clear GPU cache and retry
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                attempt += 1
                continue
            else:
                # Non-OOM runtime error -> abort
                print(f"\n❌ Runtime error during training: {e}")
                import traceback
                traceback.print_exc()
                return {
                    'model': model_key,
                    'name': config['name'],
                    'success': False,
                    'error': str(e)
                }
        except Exception as e:
            last_exception = e
            print(f"\n❌ Error training {config['name']}: {e}")
            import traceback
            traceback.print_exc()
            return {
                'model': model_key,
                'name': config['name'],
                'success': False,
                'error': str(e)
            }

    # If we reach here, all attempts failed (likely OOM)
    print(f"\n❌ All training attempts failed for {config['name']}. Last error: {last_exception}")
    return {
        'model': model_key,
        'name': config['name'],
        'success': False,
        'error': str(last_exception)
    }

def compare_models(results_list):
    """
    Compare trained models and display results.
    
    Args:
        results_list (list): List of training results dictionaries
    """
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    successful_results = [r for r in results_list if r['success']]
    
    if not successful_results:
        print("❌ No models trained successfully")
        return
    
    # Sort by mAP50-95
    successful_results.sort(key=lambda x: x['metrics']['mAP50-95'], reverse=True)
    
    print(f"\n{'Model':<20} {'mAP50':<10} {'mAP50-95':<10} {'Precision':<10} {'Recall':<10}")
    print("-" * 70)
    
    for result in successful_results:
        metrics = result['metrics']
        print(f"{result['name']:<20} "
              f"{metrics['mAP50']:<10.4f} "
              f"{metrics['mAP50-95']:<10.4f} "
              f"{metrics['precision']:<10.4f} "
              f"{metrics['recall']:<10.4f}")
    
    # Recommendation
    best_model = successful_results[0]
    print("\n" + "=" * 70)
    print("RECOMMENDATION")
    print("=" * 70)
    print(f"🏆 Best Model: {best_model['name']}")
    print(f"   mAP50-95: {best_model['metrics']['mAP50-95']:.4f}")
    print(f"   Location: {best_model['best_model_path']}")
    print("\n💡 Update config.py:")
    print(f"   MODEL_PATH = '{best_model['best_model_path']}'")
    print("=" * 70)
    
    # Save comparison results
    comparison_file = os.path.join(OUTPUT_DIR, 'model_comparison.json')
    with open(comparison_file, 'w') as f:
        json.dump(successful_results, f, indent=2)
    print(f"\n📄 Comparison saved to: {comparison_file}")

def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 weapon detection models')
    parser.add_argument('--model', type=str, choices=['yolov8n', 'yolov8s', 'yolov8m', 'all'],
                       default='all', help='Model to train (default: all)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use: auto, cpu, 0, 1, etc. (default: auto)')
    parser.add_argument('--weights', type=str, default=None,
                       help='Optional path to weights .pt file to start training from (finetune)')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("YOLOv8 WEAPON DETECTION TRAINING")
    print("=" * 70)
    
    # Check GPU
    has_gpu = check_gpu()
    if not has_gpu and args.device == 'auto':
        args.device = 'cpu'
    
    # Verify dataset
    if not verify_dataset():
        return
    
    # Determine which models to train
    if args.model == 'all':
        models_to_train = list(MODELS_CONFIG.keys())
    else:
        models_to_train = [args.model]
    
    print(f"\n📋 Models to train: {', '.join(models_to_train)}")
    print(f"⚙️  Epochs: {args.epochs}")
    print(f"🖥️  Device: {args.device}")
    
    # Train models
    results = []
    for model_key in models_to_train:
        result = train_model(model_key, epochs=args.epochs, device=args.device, weights=args.weights)
        results.append(result)
    
    # Compare models
    if len(results) > 1:
        compare_models(results)
    elif results and results[0]['success']:
        print("\n✅ Training completed successfully!")
        print(f"   Best model: {results[0]['best_model_path']}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Review training results in the runs directory")
    print("2. Update config.py with the best model path")
    print("3. Test the model: python test_model.py")
    print("=" * 70)

if __name__ == "__main__":
    main()

"""
Quick Setup and Training Pipeline for SentryVision Weapon Detection

This script automates the entire setup, download, and training process.

Usage:
    python setup_and_train.py
"""

import os
import sys
import subprocess
import platform

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def run_command(command, description):
    """Run a shell command and handle errors."""
    print(f"\n▶ {description}")
    print(f"  Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=False, text=True)
        print("  ✅ Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ❌ Error: {e}")
        return False

def check_gpu():
    """Check if CUDA GPU is available."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  ✅ GPU Available: {gpu_name}")
            return True
        else:
            print("  ⚠️  No GPU detected. Training will be slower.")
            return False
    except ImportError:
        print("  ⚠️  PyTorch not installed yet.")
        return False

def main():
    print_section("SENTRYVISION WEAPON DETECTION - AUTOMATED SETUP")
    
    print("\n📋 This script will:")
    print("  1. Install required Python packages")
    print("  2. Download weapon detection dataset (10k+ images)")
    print("  3. Train YOLOv8m model with GPU acceleration")
    print("  4. Evaluate the trained model")
    print("  5. Update configuration files")
    
    response = input("\n🔄 Continue? (y/n): ")
    if response.lower() != 'y':
        print("❌ Setup cancelled.")
        return
    
    # Step 1: Install dependencies
    print_section("STEP 1: Installing Dependencies")
    
    if not run_command(
        "pip install -r requirements.txt",
        "Installing Python packages from requirements.txt"
    ):
        print("\n❌ Failed to install dependencies. Please check your Python environment.")
        return
    
    # Check GPU after torch installation
    print("\n🖥️  Checking GPU availability...")
    has_gpu = check_gpu()
    
    # Step 2: Download dataset
    print_section("STEP 2: Downloading Weapon Detection Dataset")
    
    print("\n📝 Note: You may need a Roboflow API key for the full dataset.")
    print("   The script will use a public dataset if no API key is provided.")
    print("   Get your free API key at: https://app.roboflow.com/")
    
    if not run_command(
        "python download_dataset.py",
        "Downloading weapon detection dataset"
    ):
        print("\n⚠️  Dataset download had issues, but continuing...")
        print("   You can manually download from: https://universe.roboflow.com/")
    
    # Verify dataset
    dataset_path = "./datasets/weapons"
    if not os.path.exists(dataset_path):
        print(f"\n❌ Dataset not found at {dataset_path}")
        print("   Please download the dataset manually and try again.")
        return
    
    # Step 3: Train model
    print_section("STEP 3: Training YOLOv8 Models")
    
    print("\n🎯 Training Options:")
    print("  1. YOLOv8n (Nano) - Fastest, ~6M parameters")
    print("  2. YOLOv8s (Small) - Balanced, ~11M parameters")
    print("  3. YOLOv8m (Medium) - Best accuracy, ~25M parameters [RECOMMENDED]")
    print("  4. Train all models (takes longer)")
    
    choice = input("\nSelect option (1-4) [3]: ").strip() or "3"
    
    model_map = {
        '1': 'yolov8n',
        '2': 'yolov8s', 
        '3': 'yolov8m',
        '4': 'all'
    }
    
    model_choice = model_map.get(choice, 'yolov8m')
    
    # Get epochs
    epochs = input("\n⏱️  Number of epochs [50]: ").strip() or "50"
    
    device = '0' if has_gpu else 'cpu'
    
    train_command = f"python train_weapon_detector.py --model {model_choice} --epochs {epochs} --device {device}"
    
    if not run_command(train_command, f"Training {model_choice} model"):
        print("\n❌ Training failed. Check error messages above.")
        return
    
    # Step 4: Evaluate model
    print_section("STEP 4: Evaluating Trained Model")
    
    if not run_command(
        "python evaluate_model.py --compare",
        "Comparing all trained models"
    ):
        print("\n⚠️  Evaluation had issues, but training completed successfully.")
    
    # Step 5: Final instructions
    print_section("SETUP COMPLETE! 🎉")
    
    print("\n✅ Your weapon detection system is ready!")
    print("\n📁 Generated Files:")
    print("  - Trained models: ./models/trained/")
    print("  - Training results: ./runs/")
    print("  - Evaluation results: ./evaluation_results/")
    
    print("\n🚀 Next Steps:")
    print("  1. Review model performance in ./evaluation_results/")
    print("  2. Update config.py with the best model path")
    print("  3. Run the application: python main.py")
    print("  4. Access dashboard: http://localhost:5000")
    
    print("\n💡 Tips:")
    print("  - Best model is typically YOLOv8m for production")
    print("  - Adjust CONFIDENCE_THRESHOLD in config.py (0.4-0.6)")
    print("  - Test with: python evaluate_model.py --image path/to/image.jpg")
    
    print("\n" + "=" * 70)
    print("  Thank you for using SentryVision!")
    print("=" * 70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Setup interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

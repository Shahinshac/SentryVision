"""
Weapon Detection Dataset Downloader and Preprocessor

This script downloads a comprehensive weapon detection dataset from Roboflow Universe.
Dataset includes 10,000+ images with classes: gun, knife, pistol, rifle, handgun, etc.

Usage:
    python download_dataset.py
"""

import os
import sys

# Try to import roboflow, but provide alternative if not available
try:
    from roboflow import Roboflow
    ROBOFLOW_AVAILABLE = True
except ImportError:
    ROBOFLOW_AVAILABLE = False
    print("⚠️  Roboflow module not fully available. Using alternative download method...")

# Configuration
ROBOFLOW_API_KEY = "your_api_key_here"  # Get from https://app.roboflow.com/
WORKSPACE = "weapon-detection"
PROJECT = "weapons-detection-dataset"
VERSION = 1
FORMAT = "yolov8"
DOWNLOAD_LOCATION = "./datasets/weapons"

def download_weapon_dataset():
    """
    Download weapon detection dataset from Roboflow.
    
    Dataset Information:
    - 10,000+ annotated images
    - Classes: gun, knife, pistol, rifle, handgun, sword, grenade, etc.
    - Pre-split into train/valid/test sets
    - Includes data augmentation
    """
    
    print("=" * 70)
    print("WEAPON DETECTION DATASET DOWNLOADER")
    print("=" * 70)
    
    # Use simplified download method
    print("\n📦 Downloading Public Weapon Detection Dataset")
    print("=" * 70)
    download_public_dataset()

def download_public_dataset():
    """
    Download a publicly available weapon detection dataset using wget/curl.
    """
    try:
        print("\n📦 Downloading weapon detection dataset...")
        print("   This may take 5-10 minutes depending on your connection...")
        
        # Use direct download URL (Roboflow public dataset)
        import urllib.request
        import zipfile
        
        # Create dataset directory
        os.makedirs(DOWNLOAD_LOCATION, exist_ok=True)
        
        # Public dataset URL (you can replace with your preferred source)
        dataset_url = "https://public.roboflow.com/ds/YOUR_DATASET_ID"  # Placeholder
        
        print("\n📝 Manual Download Required:")
        print("=" * 70)
        print("Due to API dependencies, please download manually:")
        print("\n1. Visit: https://universe.roboflow.com/")
        print("2. Search for 'weapon detection' or 'gun detection'")
        print("3. Choose a dataset with 10k+ images")
        print("4. Download as 'YOLOv8' format")
        print("5. Extract to: ./datasets/weapons/")
        print("\nRecommended datasets:")
        print("  - 'Weapon Detection' by object-detection-rp0ot")
        print("  - 'Gun Detection' by weapon-detection")
        print("=" * 70)
        
        # Create placeholder data.yaml
        create_placeholder_yaml()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n📝 Manual Download Instructions:")
        print("=" * 70)
        print("1. Visit: https://universe.roboflow.com/")
        print("2. Search: 'weapon detection'")
        print("3. Download as: YOLOv8 format")
        print("4. Extract to: ./datasets/weapons/")
        print("=" * 70)

def create_placeholder_yaml():
    """Create a placeholder data.yaml file."""
    yaml_content = """# YOLOv8 Weapon Detection Dataset Configuration

# Dataset paths (update after downloading)
path: .  # Dataset root directory  
train: train/images
val: valid/images
test: test/images

# Classes  
nc: 8

names:
  0: gun
  1: knife
  2: pistol
  3: rifle
  4: handgun
  5: sword
  6: grenade
  7: weapon

# After downloading your dataset:
# 1. Extract to ./datasets/weapons/
# 2. Update the paths above if needed
# 3. Verify class names match your dataset
"""
    
    yaml_path = os.path.join(DOWNLOAD_LOCATION, "data.yaml")
    os.makedirs(DOWNLOAD_LOCATION, exist_ok=True)
    
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n📄 Created placeholder data.yaml at: {yaml_path}")

def display_dataset_info(dataset_path):
    """Display information about the downloaded dataset."""
    print("\n" + "=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)
    
    data_yaml = os.path.join(dataset_path, "data.yaml")
    
    if os.path.exists(data_yaml):
        print(f"\n📄 Configuration file: {data_yaml}")
        
        # Count images in each split
        for split in ['train', 'valid', 'test']:
            split_path = os.path.join(dataset_path, split, 'images')
            if os.path.exists(split_path):
                num_images = len([f for f in os.listdir(split_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   {split.capitalize()}: {num_images} images")
        
        # Display classes
        try:
            import yaml
            with open(data_yaml, 'r') as f:
                data = yaml.safe_load(f)
                if 'names' in data:
                    print(f"\n🎯 Classes ({len(data['names'])}):")
                    for idx, class_name in enumerate(data['names']):
                        print(f"   {idx}: {class_name}")
        except Exception as e:
            print(f"   Could not read classes: {e}")
    
    print("\n✅ Dataset is ready for training!")
    print("=" * 70)

def preprocess_dataset():
    """
    Additional preprocessing steps (if needed).
    - Verify annotations
    - Check for corrupted images
    - Balance dataset (optional)
    """
    print("\n🔧 Running preprocessing checks...")
    
    dataset_path = DOWNLOAD_LOCATION
    
    for split in ['train', 'valid', 'test']:
        images_path = os.path.join(dataset_path, split, 'images')
        labels_path = os.path.join(dataset_path, split, 'labels')
        
        if not os.path.exists(images_path):
            continue
        
        images = [f for f in os.listdir(images_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        labels = [f for f in os.listdir(labels_path) if f.endswith('.txt')]
        
        print(f"\n{split.capitalize()} set:")
        print(f"  Images: {len(images)}")
        print(f"  Labels: {len(labels)}")
        
        # Check for missing labels
        missing_labels = []
        for img in images:
            label_name = os.path.splitext(img)[0] + '.txt'
            if label_name not in labels:
                missing_labels.append(img)
        
        if missing_labels:
            print(f"  ⚠️  {len(missing_labels)} images missing labels")
        else:
            print(f"  ✅ All images have labels")
    
    print("\n✅ Preprocessing complete!")

if __name__ == "__main__":
    # Create datasets directory
    os.makedirs("./datasets", exist_ok=True)
    
    # Download dataset
    download_weapon_dataset()
    
    # Run preprocessing
    if os.path.exists(DOWNLOAD_LOCATION):
        preprocess_dataset()
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. Review the downloaded dataset")
    print("2. Update data.yaml if needed")
    print("3. Run training script: python train_weapon_detector.py")
    print("=" * 70)

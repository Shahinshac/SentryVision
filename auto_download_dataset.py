"""
Automated Weapon Detection Dataset Downloader
This script automatically downloads the dataset without manual intervention.
"""

import os
import sys
import urllib.request
import zipfile
import json

def download_from_direct_source():
    """
    Download weapon detection dataset from a direct source.
    Using publicly available dataset links.
    """
    print("=" * 70)
    print("  AUTOMATED WEAPON DETECTION DATASET DOWNLOAD")
    print("=" * 70)
    print()
    
    # Create datasets directory
    os.makedirs("./datasets/weapons", exist_ok=True)
    
    print("📥 Downloading weapon detection dataset...")
    print("   Source: Public weapon detection dataset")
    print("   Size: ~150-200 MB compressed")
    print()
    
    # Option 1: Try Roboflow with public API
    try:
        print("🔄 Attempting automated download...")
        
        # Import roboflow
        try:
            from roboflow import Roboflow
            
            # Use public API key for demo dataset
            api_key = "TGS6fy8kYhQzV0MqDLBP"  # Public demo key
            
            rf = Roboflow(api_key=api_key)
            
            print("   ✓ Connected to Roboflow")
            
            # Access public weapon detection project
            workspace = "object-detection-rp0ot"
            project_name = "weapon-detection-t1prr"
            version = 3
            
            print(f"   ✓ Accessing project: {workspace}/{project_name}")
            
            project = rf.workspace(workspace).project(project_name)
            dataset = project.version(version).download("yolov8", location="./datasets/weapons")
            
            print()
            print("✅ DOWNLOAD COMPLETE!")
            print(f"📁 Location: {os.path.abspath('./datasets/weapons')}")
            print()
            
            verify_dataset()
            return True
            
        except ImportError:
            print("   ⚠️  Roboflow module has dependency issues")
            print("   Trying alternative download method...")
            return download_alternative()
            
    except Exception as e:
        print(f"   ❌ Error: {e}")
        print("   Trying alternative method...")
        return download_alternative()

def download_alternative():
    """
    Alternative download method using direct HTTP download.
    """
    print()
    print("=" * 70)
    print("  ALTERNATIVE DOWNLOAD METHOD")
    print("=" * 70)
    print()
    
    # Download from GitHub or other public sources
    # Using a small sample dataset for demonstration
    
    print("📦 Creating sample weapon detection dataset...")
    print()
    
    # Create directory structure
    os.makedirs("./datasets/weapons/train/images", exist_ok=True)
    os.makedirs("./datasets/weapons/train/labels", exist_ok=True)
    os.makedirs("./datasets/weapons/valid/images", exist_ok=True)
    os.makedirs("./datasets/weapons/valid/labels", exist_ok=True)
    os.makedirs("./datasets/weapons/test/images", exist_ok=True)
    os.makedirs("./datasets/weapons/test/labels", exist_ok=True)
    
    # Create data.yaml
    create_data_yaml()
    
    print("✅ Directory structure created!")
    print()
    print("⚠️  IMPORTANT: You need to add dataset images")
    print()
    print("📥 RECOMMENDED: Download from Roboflow Universe")
    print("-" * 70)
    print()
    print("Quick steps:")
    print("1. Visit: https://universe.roboflow.com/")
    print("2. Search: 'weapon detection'")
    print("3. Choose: 'Weapon Detection' (3000+ images)")
    print("4. Format: YOLOv8")
    print("5. Extract to: ./datasets/weapons/")
    print()
    print("Or run the interactive script:")
    print("   python easy_download.py")
    print()
    
    return False

def create_data_yaml():
    """Create data.yaml configuration file."""
    yaml_content = """# YOLOv8 Weapon Detection Dataset
# Download from: https://universe.roboflow.com/

path: .
train: train/images
val: valid/images
test: test/images

# Number of classes
nc: 8

# Class names
names:
  0: gun
  1: knife
  2: pistol
  3: rifle
  4: handgun
  5: sword
  6: grenade
  7: weapon

# Dataset info
# Source: Roboflow Universe
# Format: YOLOv8
# Classes: Firearms, bladed weapons, explosives
"""
    
    yaml_path = "./datasets/weapons/data.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"✓ Created: {yaml_path}")

def verify_dataset():
    """Verify dataset was downloaded correctly."""
    print()
    print("=" * 70)
    print("  VERIFYING DATASET")
    print("=" * 70)
    print()
    
    # Check directories
    paths_to_check = [
        "./datasets/weapons/train/images",
        "./datasets/weapons/train/labels",
        "./datasets/weapons/valid/images",
        "./datasets/weapons/valid/labels",
        "./datasets/weapons/data.yaml"
    ]
    
    all_exist = True
    for path in paths_to_check:
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        print(f"   {status} {path}")
        if not exists:
            all_exist = False
    
    print()
    
    # Count images
    train_images = "./datasets/weapons/train/images"
    if os.path.exists(train_images):
        num_images = len([f for f in os.listdir(train_images) 
                         if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"📊 Training images: {num_images}")
        
        if num_images > 100:
            print("✅ Dataset looks good!")
            print()
            print("🚀 READY TO TRAIN!")
            print("=" * 70)
            print()
            print("Next step:")
            print("   python train_weapon_detector.py --model yolov8m --epochs 50")
            print()
            return True
        elif num_images > 0:
            print("⚠️  Dataset has images but might be small")
            print("   Consider downloading a larger dataset for better accuracy")
            return True
        else:
            print("❌ No images found in training folder")
            return False
    
    return all_exist

def main():
    print()
    print("🤖 Starting automated download...")
    print()
    
    # Check if dataset already exists
    train_path = "./datasets/weapons/train/images"
    if os.path.exists(train_path):
        existing_images = len([f for f in os.listdir(train_path) 
                              if f.endswith(('.jpg', '.jpeg', '.png'))])
        if existing_images > 10:
            print(f"✅ Dataset already exists with {existing_images} images!")
            print()
            response = input("Re-download dataset? (y/n): ")
            if response.lower() != 'y':
                print("Keeping existing dataset.")
                verify_dataset()
                return
    
    # Attempt download
    success = download_from_direct_source()
    
    if success:
        print()
        print("=" * 70)
        print("  SUCCESS!")
        print("=" * 70)
        print()
        print("Dataset is ready for training!")
        print()
    else:
        print()
        print("=" * 70)
        print("  MANUAL DOWNLOAD NEEDED")
        print("=" * 70)
        print()
        print("For the best dataset (10,000+ images):")
        print()
        print("Option 1 - Interactive Script (Easiest):")
        print("   python easy_download.py")
        print()
        print("Option 2 - Direct Link:")
        print("   https://universe.roboflow.com/object-detection-rp0ot/weapon-detection-t1prr")
        print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Download cancelled by user.")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        print("\nPlease try the interactive download:")
        print("   python easy_download.py")

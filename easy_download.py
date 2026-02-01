"""
Simple Weapon Dataset Downloader
This script helps you download the weapon detection dataset easily.
"""

import os
import sys
import webbrowser

def main():
    print("=" * 70)
    print("  WEAPON DETECTION DATASET - EASY DOWNLOAD GUIDE")
    print("=" * 70)
    print()
    
    # Check if dataset exists
    dataset_path = "./datasets/weapons/train/images"
    if os.path.exists(dataset_path) and len(os.listdir(dataset_path)) > 10:
        print("✅ Dataset already exists!")
        print(f"   Location: {os.path.abspath(dataset_path)}")
        print(f"   Images found: {len(os.listdir(dataset_path))}")
        print()
        response = input("Do you want to re-download? (y/n): ")
        if response.lower() != 'y':
            print("Keeping existing dataset. Ready to train!")
            return
    
    print("📥 DOWNLOAD OPTIONS")
    print("=" * 70)
    print()
    print("Choose your download method:")
    print()
    print("1. Open Roboflow website (Manual - Recommended)")
    print("   - Best quality datasets")
    print("   - 10,000+ images available")
    print("   - Free account required")
    print()
    print("2. Get Roboflow API key and auto-download")
    print("   - Fully automated")
    print("   - Need API key from Roboflow")
    print()
    print("3. Show download instructions")
    print("   - Step-by-step guide")
    print()
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == "1":
        manual_download()
    elif choice == "2":
        api_download()
    elif choice == "3":
        show_instructions()
    else:
        print("Invalid choice. Run script again.")

def manual_download():
    """Open browser and guide manual download."""
    print("\n" + "=" * 70)
    print("  MANUAL DOWNLOAD - OPENING BROWSER")
    print("=" * 70)
    print()
    print("📌 I'll open Roboflow Universe in your browser")
    print()
    input("Press ENTER to open browser...")
    
    # Open Roboflow Universe
    webbrowser.open("https://universe.roboflow.com/search?q=weapon%20detection")
    
    print()
    print("✅ Browser opened!")
    print()
    print("👉 FOLLOW THESE STEPS:")
    print("=" * 70)
    print()
    print("1. Look for datasets with 3,000+ images")
    print("   Recommended: 'Weapon Detection' by object-detection-rp0ot")
    print()
    print("2. Click on the dataset")
    print()
    print("3. Click 'Download Dataset' button (blue button)")
    print()
    print("4. SELECT FORMAT: Choose 'YOLOv8' from dropdown")
    print("   ⚠️  IMPORTANT: Must be YOLOv8, not YOLOv5!")
    print()
    print("5. Click 'Continue' or 'Download'")
    print("   (You may need to create free account - takes 30 seconds)")
    print()
    print("6. After download, EXTRACT the ZIP file to:")
    print(f"   {os.path.abspath('./datasets/weapons/')}")
    print()
    print("7. Your folder should contain:")
    print("   - train/ folder")
    print("   - valid/ folder")
    print("   - test/ folder")
    print("   - data.yaml file")
    print()
    print("=" * 70)
    print()
    print("After extraction, run:")
    print("  python train_weapon_detector.py")
    print()

def api_download():
    """Guide API-based download."""
    print("\n" + "=" * 70)
    print("  API DOWNLOAD - AUTOMATED")
    print("=" * 70)
    print()
    print("Step 1: Get your Roboflow API key")
    print("-" * 70)
    print()
    print("📌 Opening Roboflow settings...")
    input("Press ENTER to open browser...")
    
    webbrowser.open("https://app.roboflow.com/")
    
    print()
    print("✅ Browser opened!")
    print()
    print("👉 TO GET YOUR API KEY:")
    print("1. Sign up or log in (free)")
    print("2. Click your profile picture (top right)")
    print("3. Click 'Account' or 'Settings'")
    print("4. Find 'Roboflow API' section")
    print("5. Copy your API key (looks like: abc123XYZ...)")
    print()
    
    api_key = input("Paste your API key here: ").strip()
    
    if not api_key or len(api_key) < 10:
        print("\n❌ Invalid API key. Please try again.")
        return
    
    print("\n📥 Downloading dataset...")
    print("   This may take 5-10 minutes...")
    print()
    
    try:
        from roboflow import Roboflow
        
        # Initialize Roboflow
        rf = Roboflow(api_key=api_key)
        
        # Download weapon detection dataset
        print("🔗 Connecting to Roboflow...")
        project = rf.workspace("object-detection-rp0ot").project("weapon-detection-t1prr")
        
        print("📦 Downloading dataset...")
        dataset = project.version(3).download("yolov8", location="./datasets/weapons")
        
        print("\n✅ Dataset downloaded successfully!")
        print(f"📁 Location: {os.path.abspath('./datasets/weapons')}")
        print()
        print("🚀 Ready to train! Run:")
        print("   python train_weapon_detector.py")
        
    except ImportError:
        print("\n❌ Roboflow module issue. Please use Manual Download (Option 1)")
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\n💡 Try Manual Download (Option 1) instead")

def show_instructions():
    """Show detailed instructions."""
    print("\n" + "=" * 70)
    print("  DETAILED DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print()
    print("METHOD 1: Roboflow Universe (Recommended)")
    print("-" * 70)
    print()
    print("Step 1: Visit Roboflow")
    print("   URL: https://universe.roboflow.com/")
    print()
    print("Step 2: Search for Dataset")
    print("   Search box: Type 'weapon detection'")
    print("   Look for datasets with 3,000+ images")
    print()
    print("Step 3: Select Dataset")
    print("   Recommended: 'Weapon Detection' dataset")
    print("   Should show classes: gun, knife, pistol, rifle")
    print()
    print("Step 4: Download")
    print("   1. Click 'Download Dataset' button")
    print("   2. Format dropdown: Select 'YOLOv8'")
    print("   3. Click Continue/Download")
    print("   4. Create account if prompted (free)")
    print()
    print("Step 5: Extract")
    print(f"   Extract ZIP to: {os.path.abspath('./datasets/weapons/')}")
    print()
    print("Step 6: Verify")
    print("   Check you have these folders:")
    print("   ✓ datasets/weapons/train/images/")
    print("   ✓ datasets/weapons/train/labels/")
    print("   ✓ datasets/weapons/valid/images/")
    print("   ✓ datasets/weapons/valid/labels/")
    print("   ✓ datasets/weapons/data.yaml")
    print()
    print("=" * 70)
    print()
    print("ALTERNATIVE: Kaggle Dataset")
    print("-" * 70)
    print()
    print("1. Visit: https://www.kaggle.com/datasets")
    print("2. Search: 'weapon detection yolo'")
    print("3. Download and extract to same location")
    print()
    print("=" * 70)
    print()
    
    input("Press ENTER to open Roboflow...")
    webbrowser.open("https://universe.roboflow.com/search?q=weapon%20detection")
    print("\n✅ Browser opened with search results!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Download cancelled.")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        print("\nPlease try Manual Download method.")
